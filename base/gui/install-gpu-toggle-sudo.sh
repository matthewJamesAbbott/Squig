#!/usr/bin/env bash
# Install (or re-install) the NOPASSWD sudo rule that lets the DDC
# dashboard (gui/app.py) run the GPU passthrough helper as root.
#
# Usage (one command, asks for your sudo password once):
#     bash /home/matt/base/gui/install-gpu-toggle-sudo.sh
#
# Safe to re-run any time: it validates the rule line, atomically
# replaces /etc/sudoers.d/gpu-toggle, then verifies the result with a
# live `sudo -n` probe of the helper.
set -uo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$DIR/gpu-toggle.sudoers"
DST="/etc/sudoers.d/gpu-toggle"
HELPER="$DIR/gpu_toggle.py"

[ -f "$SRC" ] || { echo "missing rule file: $SRC"; exit 1; }

echo "rule to install:"
cat -A "$SRC"

# 1. validate before touching /etc
if ! sudo visudo -cf "$SRC"; then
  echo "rule file failed visudo validation — not installed"
  exit 1
fi

# 2. install
if sudo cp "$SRC" "$DST" && sudo chmod 440 "$DST"; then
  echo "installed: $DST"
else
  echo "install failed (sudo password?)"
  exit 1
fi

# 3. verify — reset the timestamp ticket first so `sudo -n` really tests
# the NOPASSWD rule (a fresh ticket from the cp above would mask a bad rule)
echo "--- installed rule (tabs would show as ^I, line end as \$):"
sudo cat -A "$DST"
echo "--- live probe:"
sudo -k
if sudo -n "$HELPER" sudo-test; then
  echo "OK: passwordless sudo works — the dashboard GPU toggle is enabled"
else
  echo
  echo "STILL FAILING — the rule in the file does not match. Current view:"
  sudo -l 2>&1 | grep -B1 -A2 "gpu_toggle" || true
  echo "Fix: sudo rm -f '$DST' then re-run this script."
  exit 2
fi
