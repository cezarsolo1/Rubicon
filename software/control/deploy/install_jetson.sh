#!/usr/bin/env bash
# One-time setup on the Jetson, so the robot can be started from the phone
# whenever the Jetson is on:
#   1. udev rule: every CAN channel comes up at 1 Mbit/s when it appears
#      (at boot and after a replug), no more "sudo ip link set ...".
#   2. systemd service "rubicon-launcher": the launcher page on port 8080,
#      started at boot, restarted if it crashes. Runs as you, not root.
#
#   software/control/deploy/install_jetson.sh             install (asks for sudo)
#   software/control/deploy/install_jetson.sh --remove    undo both
#
# Afterwards: phone on the same Wi-Fi -> http://<jetson-ip>:8080
# Logs of the service:  journalctl -u rubicon-launcher -f
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
RULE=/etc/udev/rules.d/80-rubicon-can.rules
UNIT=/etc/systemd/system/rubicon-launcher.service
RUN_AS="${SUDO_USER:-$USER}"

if [[ "${1:-}" == "--remove" ]]; then
  sudo systemctl disable --now rubicon-launcher 2>/dev/null || true
  sudo rm -f "$UNIT" "$RULE"
  sudo systemctl daemon-reload
  sudo udevadm control --reload
  echo "removed the launcher service and the CAN udev rule"
  exit 0
fi

if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="$(command -v python3)"
fi
IP="$(command -v ip)"

echo "repo:   $ROOT"
echo "user:   $RUN_AS"
echo "python: $PY"
"$PY" -c "import numpy, onnxruntime" || {
  echo "this Python is missing numpy or onnxruntime (set PYTHON=... to pick another)" >&2
  exit 1
}

echo "== CAN udev rule -> $RULE"
sudo tee "$RULE" >/dev/null <<EOF
# Rubicon: bring every SocketCAN channel up at 1 Mbit/s (RobStride RS00) when it appears.
ACTION=="add", SUBSYSTEM=="net", KERNEL=="can[0-9]*", RUN+="$IP link set %k up type can bitrate 1000000"
EOF
sudo udevadm control --reload
# Channels that are already there: bring them up now.
for dev in /sys/class/net/can*; do
  [[ -e "$dev" ]] || continue
  name="$(basename "$dev")"
  if ! "$IP" link show "$name" | grep -q "<.*,UP"; then
    sudo "$IP" link set "$name" up type can bitrate 1000000 && echo "$name: up"
  else
    echo "$name: already up"
  fi
done

echo "== launcher service -> $UNIT"
sudo tee "$UNIT" >/dev/null <<EOF
[Unit]
Description=Rubicon launcher (phone page to start the robot program, port 8080)
After=network-online.target
Wants=network-online.target

[Service]
User=$RUN_AS
WorkingDirectory=$ROOT
ExecStart=$PY -u $ROOT/software/control/deploy/launcher.py --port 8080 --python $PY
Restart=on-failure
RestartSec=3
# STOP first fades the motors out (up to ~16 s) before the service exits.
TimeoutStopSec=25
KillMode=mixed

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now rubicon-launcher
sudo systemctl restart rubicon-launcher
sleep 1
systemctl --no-pager --lines=3 status rubicon-launcher || true

ADDR="$(hostname -I 2>/dev/null | awk '{print $1}')"
echo
echo "Done. On the phone (same Wi-Fi): http://${ADDR:-<jetson-ip>}:8080"
