#!/usr/bin/env python3
"""
Root-side helper for the dashboard's GPU passthrough toggle
(host nvidia  <->  libvirt/vfio-pci), no reboot, per-GPU.

The dashboard (gui/app.py, running unprivileged) cannot write PCI sysfs,
so every privileged operation is delegated here:

    sudo -n /usr/bin/python3 /home/matt/base/gui/gpu_toggle.py <op> [bdf] [--force]

with a NOPASSWD sudoers rule for exactly this command
(/etc/sudoers.d/gpu-toggle).  Stdlib only — it runs on the system python3.

Ops
---
  status             JSON snapshot: every NVIDIA PCI device, its driver
                     (nvidia / vfio-pci / none), IOMMU group + members,
                     compute processes, libvirt VM assignment, connected
                     display connectors, nvidia-smi state.
  to-vfio <bdf>      host -> libvirt: move the WHOLE IOMMU group (the GPU
                     plus e.g. its audio function) to vfio-pci.
  to-host <bdf>      libvirt -> host: move the group back to nvidia /
                     snd_hda_intel (the kernel/udev picks the right one).
  sudo-test          trivial probe used by the dashboard to check that
                     the NOPASSWD rule is installed.

Refusal rules (enforced here, not in the UI):
  * compute processes on the GPU            -> code "busy"       (409)
  * running VM with the GPU (or its group)  -> "vm_running" (409,
    retry with --force: the VM is `virsh destroy`-ed)
  * connected display connector on the GPU  -> "display"    (409,
    retry with --force)
  * another toggle in progress is caught by the dashboard (one lock).

The toggle is surgical: it only touches the target IOMMU group's PCI
driver bindings, nvidia-persistenced (stopped while a nvidia-bound GPU is
being detached, restarted afterwards) and persistent-mode state.  All
sysfs writes are timeout-wrapped; a failed half-step is reversed
(rebind to the original driver) before reporting failure.

Output: one JSON object on stdout (machine contract), step notes on
stderr, and every operation appended to /var/log/gpu-toggle.log.
Exit code: 0 ok · 1 refused (409) · 2 failed (500) · 3 usage/setup.
"""

import json
import os
import re
import shlex
import stat
import subprocess
import sys
import time
import traceback
from pathlib import Path

LOG_FILE = Path("/var/log/gpu-toggle.log")
STATE_FILE = Path("/var/lib/gpu-toggle/state.json")
NVIDIA_VENDOR = "0x10de"
DRIVERS_SYS = Path("/sys/bus/pci/drivers")
PCI_DEVICES = Path("/sys/bus/pci/devices")


# ---------------------------------------------------------------------------
# Small plumbing
# ---------------------------------------------------------------------------

def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a") as f:
            f.write(line + "\n")
    except OSError:
        pass
    print(line, file=sys.stderr)


def run(cmd: list, timeout: float = 30):
    """subprocess.run that never raises; returns (rc, stdout, stderr)."""
    try:
        r = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout or "", r.stderr or ""
    except Exception as e:  # includes TimeoutExpired
        return -1, "", f"{type(e).__name__}: {e}"


def sysfs_write(path: str, value: str, timeout: float = 30) -> bool:
    """`echo <value> > <path>` with a timeout (sysfs writes can block
    while a driver tears a device down)."""
    rc, _, err = run(["sh", "-c", f"echo {shlex.quote(value)} > {path}"],
                     timeout=timeout)
    if rc != 0:
        log(f"sysfs write {shlex.quote(value)} -> {path} failed: "
            f"{err.strip()[:120]}")
        return False
    return True


def wait_path(path: str, predicate, timeout: float = 30,
              interval: float = 0.3) -> bool:
    p = Path(path)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate(p):
            return True
        time.sleep(interval)
    return predicate(p)


def bdf_norm(s: str) -> str:
    """Normalize to the /sys form 0000:XX:XX.X (nvidia-smi reports the
    domain as 8 hex digits: 00000000:02:00.0)."""
    s = str(s).strip().lower()
    m = re.match(r"^([0-9a-f]{2,8}):([0-9a-f]{2,4}):([0-9a-f]{2})\.([0-7])$", s)
    if m:
        dom, bus, slot, func = (int(x, 16) for x in m.groups())
        return f"{dom:04x}:{bus:02x}:{slot:02x}.{func}"
    if s.count(":") == 1:            # "86:00.0" -> "0000:86:00.0"
        s = "0000:" + s
    return s


def load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text())
    except (OSError, ValueError):
        return {}


def save_state(d: dict) -> None:
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(d))
        tmp.replace(STATE_FILE)
    except OSError as e:
        log(f"state file write failed: {e}")


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def nvidia_pci_devices() -> list:
    """BDFs of all NVIDIA 3D-controller / VGA devices (class 0x03)."""
    out = []
    for d in sorted(PCI_DEVICES.iterdir()):
        try:
            if (d / "vendor").read_text().strip() != NVIDIA_VENDOR:
                continue
            cls = (d / "class").read_text().strip()
        except OSError:
            continue
        if cls.startswith("0x03"):
            out.append(d.name)
    return out


def driver_of(bdf: str):
    p = PCI_DEVICES / bdf / "driver"
    try:
        return os.path.basename(os.readlink(p))
    except OSError:
        return None


def iommu_group_of(bdf: str):
    p = PCI_DEVICES / bdf / "iommu_group"
    try:
        return os.path.basename(os.readlink(p))
    except OSError:
        return None


def group_members(group: str) -> list:
    d = Path("/sys/kernel/iommu_groups") / group / "devices"
    return sorted(x.name for x in d.iterdir()) if d.is_dir() else []


def device_id_name(bdf: str) -> str:
    try:
        did = (PCI_DEVICES / bdf / "device").read_text().strip().upper()
        return f"NVIDIA device {did}"
    except OSError:
        return "NVIDIA device"


def model_names() -> dict:
    """bdf -> friendly model name from lspci (falls back to PCI id)."""
    names = {}
    rc, out, _ = run(["lspci", "-nn"], timeout=30)
    if rc == 0:
        pat = re.compile(
            r"^([0-9a-f]{2}:[0-9a-f]{2}\.[0-7])\s+"
            r"(?:3D controller|VGA compatible controller)\s*(?:\[\w+\]:)?\s*"
            r"NVIDIA Corporation\s+(.+?)\s*\[10de:[0-9a-f]{4}\]")
        for line in out.splitlines():
            m = pat.match(line)
            if not m:
                continue
            raw = m.group(2)                      # "GV100GL [Tesla V100 SXM2 32GB]"
            inner = re.match(r"^\S+\s*\[([^\]]+)\]$", raw)
            names["0000:" + m.group(1)] = inner.group(1) if inner else raw
    return names


def nvidia_smi():
    """(bdf -> {index, uuid, persistence_mode}, uuid -> apps, ...)
    Two nvidia-smi calls: GPU list + compute apps."""
    by_bdf, apps = {}, {}
    rc, out, _ = run(["nvidia-smi",
                      "--query-gpu=index,pci.bus_id,uuid,persistence_mode",
                      "--format=csv,noheader,nounits"], timeout=30)
    if rc == 0:
        for line in out.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 4:
                continue
            try:
                idx = int(parts[0])
            except ValueError:
                continue
            by_bdf[bdf_norm(parts[1])] = {
                "index": idx, "uuid": parts[2],
                "persistence_mode": parts[3], "name": None}
    rc, out, _ = run(["nvidia-smi",
                      "--query-compute-apps=pid,process_name,gpu_uuid",
                      "--format=csv,noheader"], timeout=30)
    if rc == 0:
        for line in out.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                continue
            apps.setdefault(parts[2], []).append(
                {"pid": pid, "name": parts[1]})
    return by_bdf, apps


def virsh_gpu_map() -> dict:
    """bdf -> [{"vm": name, "state": state}] from `virsh dumpxml`."""
    out = {}
    rc, outp, _ = run(["virsh", "list", "--all", "--name"], timeout=30)
    if rc != 0:
        return out
    vms = [l.strip() for l in outp.splitlines() if l.strip()]
    states = {}
    rc, outp, _ = run(["virsh", "list", "--all"], timeout=30)
    if rc == 0:
        for line in outp.splitlines():
            m = re.match(r"^\s*(\d+|\-)\s+(\S+)\s+(\S+)", line)
            if m and m.group(1) != "-":
                states[m.group(2)] = m.group(3)
    for vm in vms:
        rc, xml, _ = run(["virsh", "dumpxml", vm], timeout=30)
        if rc != 0:
            continue
        for m in re.finditer(r"<address\s+type='pci'([^>]*)/?>", xml):
            attrs = dict(re.findall(r"(\w+)='([^']+)'", m.group(1)))
            try:
                dom = int(attrs.get("domain", "0x0"), 16)
                bus = int(attrs.get("bus", "0x0"), 16)
                slot = int(attrs.get("slot", "0x0"), 16)
                func = int(attrs.get("function", "0x0"), 16)
            except ValueError:
                continue
            bdf = f"{dom:04x}:{bus:02x}:{slot:02x}.{func}"
            out.setdefault(bdf, []).append(
                {"vm": vm, "state": states.get(vm, "?")})
    return out


def display_map() -> dict:
    """bdf -> [connected connector names] (from /sys/class/drm)."""
    out = {}
    drm = Path("/sys/class/drm")
    if not drm.is_dir():
        return out
    card_bdf = {}
    for c in drm.glob("card*"):
        if "-" in c.name or not c.is_dir():
            continue
        try:
            dev = os.path.realpath(str(c / "device"))
        except OSError:
            continue
        m = re.search(r"/(0000:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7])$", dev)
        card_bdf[c.name] = m.group(1) if m else None
    for conn in drm.glob("card*-*"):
        m = re.match(r"^(card\d+)-(.+)$", conn.name)
        if not m:
            continue
        try:
            if conn.joinpath("status").read_text().strip() != "connected":
                continue
        except OSError:
            continue
        bdf = card_bdf.get(m.group(1))
        if bdf:
            out.setdefault(bdf, []).append(m.group(2))
    return out


def persistenced_state() -> str:
    rc, out, _ = run(["systemctl", "is-active", "nvidia-persistenced"],
                     timeout=15)
    return out.strip() or "inactive"


def vfio_group_nodes() -> list:
    """/dev/vfio/<group> nodes (groups with a device usable by a VM)."""
    d = Path("/dev/vfio")
    if not d.is_dir():
        return []
    out = []
    for p in d.iterdir():
        try:
            if p.name.isdigit() and stat.S_ISCHR(os.stat(p).st_mode):
                out.append(p.name)
        except OSError:
            continue
    return sorted(out)


def nvidia_drm_modeset():
    try:
        return Path("/sys/module/nvidia_drm/parameters/modeset") \
               .read_text().strip()
    except OSError:
        return None


# ---------------------------------------------------------------------------
# PCI binding primitives
# ---------------------------------------------------------------------------

def detach_device(bdf: str) -> bool:
    """Unbind bdf from its current driver.  Falls back to the full
    PCI remove + rescan path when a plain unbind cannot release the
    device (e.g. nvidia-drm/KMS still holds it)."""
    d = driver_of(bdf)
    if d is None:
        return True
    if sysfs_write(f"/sys/bus/pci/devices/{bdf}/driver/unbind", bdf,
                   timeout=30) and driver_of(bdf) is None:
        log(f"{bdf}: unbound from {d}")
        return True
    log(f"{bdf}: plain unbind from {d} failed/timed out — "
        f"using PCI remove + rescan")
    if not sysfs_write(f"/sys/bus/pci/devices/{bdf}/remove", "1",
                       timeout=60):
        return False
    wait_path(f"/sys/bus/pci/devices/{bdf}",
              lambda p: not p.exists(), timeout=30)
    if not sysfs_write("/sys/bus/pci/rescan", "1", timeout=60):
        return False
    if not wait_path(f"/sys/bus/pci/devices/{bdf}",
                     lambda p: p.exists(), timeout=30):
        log(f"{bdf}: device did not reappear after rescan")
        return False
    time.sleep(1.0)          # give udev a moment; it may have rebound it
    d2 = driver_of(bdf)
    if d2 is None:
        return True
    if sysfs_write(f"/sys/bus/pci/devices/{bdf}/driver/unbind", bdf,
                   timeout=30) and driver_of(bdf) is None:
        log(f"{bdf}: unbound from {d2} after rescan")
        return True
    log(f"{bdf}: still bound to {driver_of(bdf)} after rescan + unbind")
    return False


def bind_driver(bdf: str, driver: str, timeout: float = 30) -> bool:
    """driver_override + drivers_probe (avoids the udev grab race a
    blind unbind->bind has)."""
    if not sysfs_write(f"/sys/bus/pci/devices/{bdf}/driver_override",
                       driver, timeout=10):
        return False
    if not sysfs_write("/sys/bus/pci/drivers_probe", bdf, timeout=timeout):
        return False
    return driver_of(bdf) == driver


def clear_override(bdf: str) -> bool:
    return sysfs_write(f"/sys/bus/pci/devices/{bdf}/driver_override",
                       "", timeout=10)


def restore_driver(bdf: str, orig) -> bool:
    """Put a device back on the driver it had before the toggle."""
    if driver_of(bdf) == orig:
        return True
    clear_override(bdf)
    if orig and (DRIVERS_SYS / orig / "bind").exists():
        if sysfs_write(f"/sys/bus/pci/drivers/{orig}/bind", bdf,
                       timeout=30) and driver_of(bdf) == orig:
            return True
    return sysfs_write("/sys/bus/pci/drivers_probe", bdf, timeout=30) \
        and driver_of(bdf) is not None


# ---------------------------------------------------------------------------
# Ops
# ---------------------------------------------------------------------------

def status_op() -> dict:
    names = model_names()
    smi_bdf, apps = nvidia_smi()
    for bdf, s in smi_bdf.items():
        s["name"] = names.get(bdf)
    vmap = virsh_gpu_map()
    dmap = display_map()
    pd = persistenced_state()
    st = load_state()
    # keep the persistent-mode memory fresh (restored by to-host)
    for bdf, s in smi_bdf.items():
        st.setdefault("pm", {})[bdf] = s["persistence_mode"]
    save_state(st)
    gpus = []
    for bdf in nvidia_pci_devices():
        g = iommu_group_of(bdf)
        members = group_members(g) if g else [bdf]
        smi = smi_bdf.get(bdf)
        procs = apps.get(smi["uuid"], []) if smi else []
        gpus.append({
            "bdf": bdf,
            "name": names.get(bdf) or device_id_name(bdf),
            "driver": driver_of(bdf),
            "iommu_group": int(g) if g else None,
            "iommu_members": members,
            "processes": procs,
            "vms": vmap.get(bdf, []),
            "display": dmap.get(bdf, []),
            "smi": smi,
        })
    return {"ok": True, "code": "ok", "http": 200,
            "gpus": gpus, "persistenced": pd,
            "modeset": nvidia_drm_modeset(),
            "vfio_groups": vfio_group_nodes()}


def vm_gate(bdf: str, members: list, force: bool, op: str):
    """None -> proceed; dict -> refusal result (409) or the VMs to stop."""
    vmap = virsh_gpu_map()
    hits = []
    for m in members:
        for v in vmap.get(m, []):
            if all(h["vm"] != v["vm"] for h in hits):
                hits.append(v)
    running = [v for v in hits
               if v["state"].lower() not in ("shut off", "shutoff", "inactive")]
    if not running:
        return None
    if not force:
        names = ", ".join(f"'{v['vm']}' ({v['state']})" for v in running)
        return {"ok": False, "code": "vm_running", "http": 409,
                "vms": hits,
                "error": f"{bdf} is assigned to running VM {names} — "
                         f"retry with force=true to destroy the VM and "
                         f"continue"}
    stopped = []
    for v in running:
        log(f"{op}: destroying VM '{v['vm']}' (force)")
        rc, _, err = run(["virsh", "destroy", v["vm"]], timeout=90)
        if rc != 0:
            return {"ok": False, "code": "vm_stop_failed", "http": 500,
                    "vms": hits,
                    "error": f"virsh destroy {v['vm']} failed: "
                             f"{err.strip()[:200]}"}
        stopped.append(v["vm"])
    time.sleep(2.0)          # let libvirt release the vfio devices
    log(f"{op}: destroyed {len(stopped)} VM(s): {', '.join(stopped)}")
    return {"stopped": stopped}


def to_vfio(bdf: str, force: bool) -> dict:
    dev = PCI_DEVICES / bdf
    if not dev.is_dir():
        return {"ok": False, "code": "unknown_bdf", "http": 404,
                "error": f"PCI device {bdf} not present"}
    cur = driver_of(bdf)
    if cur == "vfio-pci":
        return {"ok": True, "code": "noop", "http": 200,
                "note": f"{bdf} already on vfio-pci"}
    g = iommu_group_of(bdf)
    members = group_members(g) if g else [bdf]
    log(f"to-vfio {bdf} (group {members}, force={force}) begin")

    smi_bdf, apps = nvidia_smi()
    smi = smi_bdf.get(bdf)
    procs = apps.get(smi["uuid"], []) if smi else []
    if procs:
        return {"ok": False, "code": "busy", "http": 409,
                "processes": procs,
                "error": f"{bdf} has {len(procs)} active compute process(es) "
                         f"({', '.join(sorted({p['name'] for p in procs}))}) "
                         f"— nothing was killed"}

    gate = vm_gate(bdf, members, force, "to-vfio")
    if isinstance(gate, dict):
        return gate
    dmap = display_map()
    if dmap.get(bdf) and not force:
        return {"ok": False, "code": "display", "http": 409,
                "connectors": dmap[bdf],
                "error": f"{bdf} drives a connected display "
                         f"({', '.join(dmap[bdf])}) — retry with force=true"}

    stopped_pd = False
    try:
        if cur == "nvidia" and persistenced_state() == "active":
            run(["systemctl", "stop", "nvidia-persistenced"], timeout=30)
            stopped_pd = True
            log("stopped nvidia-persistenced (releases its GPU contexts)")
        if smi and smi["persistence_mode"].lower() == "enabled":
            run(["nvidia-smi", "-pm", "0", "-i", str(smi["index"])],
                timeout=30)
            log(f"persistent mode off on {bdf} (was enabled)")
        st = load_state()
        st.setdefault("pm", {})[bdf] = (smi or {}).get(
            "persistence_mode", "Unknown")
        save_state(st)

        orig = {}
        for m in members:
            orig[m] = driver_of(m)
            if not detach_device(m):
                for mm, dd in orig.items():
                    if driver_of(mm) is None:
                        restore_driver(mm, dd)
                return {"ok": False, "code": "unbind_failed", "http": 500,
                        "error": f"could not detach {m} from its driver — "
                                 f"group restored"}
        for m in members:
            if not bind_driver(m, "vfio-pci"):
                log(f"{m}: bind to vfio-pci failed — reverting group")
                for mm, dd in orig.items():
                    restore_driver(mm, dd)
                return {"ok": False, "code": "bind_failed", "http": 500,
                        "error": f"bind of {m} to vfio-pci failed — "
                                 f"group reverted to original drivers"}
        moved = [m for m in members if driver_of(m) == "vfio-pci"]
        if moved != members:
            return {"ok": False, "code": "verify_failed", "http": 500,
                    "error": f"verification failed: {moved} on vfio-pci, "
                             f"expected {members}"}
        log(f"to-vfio {bdf}: group {', '.join(members)} now on vfio-pci "
            f"(OK)")
        return {"ok": True, "code": "ok", "http": 200,
                "moved": moved,
                "note": f"IOMMU group {g} now fully on vfio-pci — "
                        f"assignable to a VM"}
    finally:
        if stopped_pd:
            run(["systemctl", "start", "nvidia-persistenced"], timeout=30)
            log("restarted nvidia-persistenced")


def to_host(bdf: str, force: bool) -> dict:
    dev = PCI_DEVICES / bdf
    if not dev.is_dir():
        return {"ok": False, "code": "unknown_bdf", "http": 404,
                "error": f"PCI device {bdf} not present"}
    cur = driver_of(bdf)
    if cur == "nvidia":
        return {"ok": True, "code": "noop", "http": 200,
                "note": f"{bdf} already on host (nvidia)"}
    g = iommu_group_of(bdf)
    members = group_members(g) if g else [bdf]
    log(f"to-host {bdf} (group {members}, force={force}) begin")

    gate = vm_gate(bdf, members, force, "to-host")
    if isinstance(gate, dict):
        return gate

    was_vfio = [m for m in members if driver_of(m) == "vfio-pci"]
    orig = {m: driver_of(m) for m in members}
    for m in was_vfio:
        if not sysfs_write(f"/sys/bus/pci/drivers/vfio-pci/unbind", m,
                           timeout=30):
            return {"ok": False, "code": "unbind_failed", "http": 500,
                    "error": f"vfio-pci unbind of {m} failed"}
        log(f"{m}: unbound from vfio-pci")

    for m in members:
        if driver_of(m) is not None:
            continue            # e.g. audio still on snd_hda_intel — leave it
        if not clear_override(m):
            for mm in was_vfio:
                bind_driver(mm, "vfio-pci")
            return {"ok": False, "code": "override_failed", "http": 500,
                    "error": f"driver_override clear failed for {m} — "
                             f"group reverted to vfio-pci"}
        if not sysfs_write("/sys/bus/pci/drivers_probe", m, timeout=60):
            for mm in was_vfio:
                bind_driver(mm, "vfio-pci")
            return {"ok": False, "code": "probe_failed", "http": 500,
                    "error": f"drivers_probe of {m} failed — "
                             f"group reverted to vfio-pci"}

    # wait for nvidia to claim the main GPU
    seen, smi_bdf = False, {}
    for _ in range(15):
        smi_bdf, _ = nvidia_smi()
        if bdf in smi_bdf:
            seen = True
            break
        time.sleep(1)
    if not seen:
        for m in was_vfio:
            bind_driver(m, "vfio-pci")
        return {"ok": False, "code": "nvidia_not_seen", "http": 500,
                "error": "nvidia-smi does not list the GPU 15s after "
                         f"rebind — group reverted to vfio-pci"}

    # restore persistent mode if it was on before the toggle
    st = load_state()
    pm = st.get("pm", {})
    want = (pm.get(bdf) or "").lower()
    now = smi_bdf[bdf]["persistence_mode"].lower()
    if want == "enabled" and now != "enabled":
        run(["nvidia-smi", "-pm", "1", "-i", str(smi_bdf[bdf]["index"])],
            timeout=30)
        log(f"persistent mode restored on {bdf}")
    smi_bdf2, _ = nvidia_smi()
    if bdf in smi_bdf2:
        pm[bdf] = smi_bdf2[bdf]["persistence_mode"]
    save_state(st)

    if persistenced_state() == "active":
        run(["systemctl", "restart", "nvidia-persistenced"], timeout=30)
        log("restarted nvidia-persistenced (manages the rebound GPU)")
    log(f"to-host {bdf}: back on nvidia (OK) — "
        f"nvidia-smi index {smi_bdf[bdf]['index']}")
    return {"ok": True, "code": "ok", "http": 200,
            "smi_index": smi_bdf[bdf]["index"],
            "note": f"GPU back on the host — nvidia-smi sees it as "
                    f"GPU {smi_bdf[bdf]['index']}"}


def main() -> int:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print(json.dumps({"ok": False, "code": "usage", "http": 400,
                          "error": "usage: gpu_toggle.py "
                                   "{status|to-vfio|to-host|sudo-test} "
                                   "[bdf] [--force]"}))
        return 3
    op = args[0]
    rest = [a for a in args[1:] if a != "--force"]
    force = "--force" in args[1:]
    try:
        if op == "status":
            res = status_op()
        elif op == "sudo-test":
            res = {"ok": True, "code": "ok", "http": 200,
                   "uid": os.getuid(),
                   "note": "NOPASSWD rule works"}
        elif op in ("to-vfio", "to-host"):
            if len(rest) != 1:
                res = {"ok": False, "code": "usage", "http": 400,
                       "error": f"{op} needs exactly one BDF argument"}
            else:
                bdf = bdf_norm(rest[0])
                res = to_vfio(bdf, force) if op == "to-vfio" \
                    else to_host(bdf, force)
        else:
            res = {"ok": False, "code": "unknown_op", "http": 400,
                   "error": f"unknown op {op!r}"}
    except Exception as e:
        log(f"{op} crashed: {type(e).__name__}: {e}")
        traceback.print_exc()
        res = {"ok": False, "code": "crash", "http": 500,
               "error": f"{type(e).__name__}: {e}"}
    print(json.dumps(res))
    if res.get("ok"):
        return 0
    return 1 if res.get("http") == 409 else 2


if __name__ == "__main__":
    sys.exit(main())
