#!/usr/bin/env bash
# Run the robot (on the Jetson): bring the CAN channels up, list the motors on
# each channel and read all 12 joint angles (read only: nothing moves), then ask
# whether to start the walk with the phone remote.
#
#   control/deploy/robot_check.sh
#   POLICY=control/policy/round1/rs_dog_policy.onnx control/deploy/robot_check.sh
#
# Python: $PYTHON if set, else the repo's .venv if it has one, else python3.
# Policy: $POLICY if set, else round 2c. Log: floor_<policy folder>.csv in the
# repo (the walk program adds a timestamp rather than overwrite an old log).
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

POLICY="${POLICY:-control/policy/round2c_higher_foot/rs_dog_policy.onnx}"
WALK=("$PY" "$ROOT/control/deploy/deploy_rs_dog_air_walk.py" --web
      --policy "$ROOT/$POLICY" --log "$ROOT/floor_$(basename "$(dirname "$POLICY")").csv")

echo
echo "== Next: walk with the phone remote ($POLICY)"
echo "The motors stay passive until you press STAND on the phone."
read -r -p "Checks OK, dog held or clear, power switch in reach? Start the walk? [y/N] " answer
if [[ "$answer" =~ ^[Yy]([Ee][Ss])?$ ]]; then
  # This question replaces the walk program's own safety prompt (--yes).
  exec "${WALK[@]}" --yes
fi
echo "Not started. To start it later:"
echo "  ${WALK[*]}"
