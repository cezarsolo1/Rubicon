#!/usr/bin/env bash
# Before running the robot (on the Jetson): bring the CAN channels up, list the
# motors on each channel, then read all 12 joint angles. Read only: no motor
# is enabled, nothing moves.
#
#   control/deploy/robot_check.sh
#
# Python: $PYTHON if set, else the repo's .venv if it has one, else python3.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
else
  PY=python3
fi

echo "== 1/3 CAN channels (1 Mbit/s)"
found=0
for i in 0 1 2 3 4; do
  dev="can$i"
  if ! ip link show "$dev" >/dev/null 2>&1; then
    continue
  fi
  found=$((found + 1))
  if ip link show "$dev" | grep -q "state UP\|<.*,UP"; then
    echo "$dev: already up"
  else
    sudo ip link set "$dev" up type can bitrate 1000000
    echo "$dev: up"
  fi
done
if [[ $found -eq 0 ]]; then
  echo "no CAN channels found: is the USB CAN adapter plugged in?" >&2
  exit 1
fi

echo
echo "== 2/3 motors on each channel (expect IDs 1-12)"
"$PY" "$ROOT/control/motors/rs_can_watch.py" --scan

echo
echo "== 3/3 joint angles (read only)"
"$PY" "$ROOT/control/deploy/deploy_rs_dog_stand.py" --check

echo
echo "All good? Start the walk with the phone remote:"
echo "  $PY control/deploy/deploy_rs_dog_air_walk.py --web \\"
echo "    --policy control/policy/round2c_higher_foot/rs_dog_policy.onnx --log floor_2c.csv"
