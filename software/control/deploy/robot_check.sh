#!/usr/bin/env bash
# Run the robot (on the Jetson): bring the CAN channels up, list the motors on
# each channel, then start the walk program with the phone remote. The phone
# first shows the pre-flight checks; nothing gets torque until you APPROVE
# there and press STAND.
#
#   software/control/deploy/robot_check.sh
#   POLICY=software/control/policy/round1/rs_dog_policy.onnx software/control/deploy/robot_check.sh
#
# Python: $PYTHON if set, else the repo's .venv if it has one, else python3.
# Policy: $POLICY if set, else round 2c. Log: logs/floor_<policy folder>.csv
# (the walk program adds a timestamp rather than overwrite an old log).
# With the launcher installed (install_jetson.sh) you don't need this script:
# CAN comes up by itself and the phone starts the program.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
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
"$PY" "$ROOT/software/control/motors/rs_can_watch.py" --scan

POLICY="${POLICY:-software/control/policy/round2c_higher_foot/rs_dog_policy.onnx}"
mkdir -p "$ROOT/logs"
LOG="$ROOT/logs/floor_$(basename "$(dirname "$POLICY")").csv"

echo
echo "== 3/3 walk program with the phone remote ($POLICY)"
echo "Open the address below on the phone: it shows the pre-flight checks"
echo "(motors, joint angles, battery, temperature, loop time). APPROVE there,"
echo "then STAND / WALK. The motors have no torque until STAND."
echo "Terminal: q quits, Ctrl+C cuts the motors at once."
echo
# Port 8081, the same as the launcher uses (the launcher page itself is on 8080).
exec "$PY" "$ROOT/software/control/deploy/deploy_rs_dog_air_walk.py" --web 8081 \
  --policy "$ROOT/$POLICY" --log "$LOG"
