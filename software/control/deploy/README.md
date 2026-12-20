# Deploy

Python prototypes that run an ONNX policy on the real RS00 motors (or on a MuJoCo copy).
Needs `numpy`, `onnxruntime`, `pyserial` (serial adapter only) and `mujoco` (`--sim` only).

- `deploy_single_actuator.py`: one motor, and the shared pieces the dog scripts import:
  `RealMotor` (MIT frames, fresh read every tick, temperature and missed-reply checks),
  `SocketCanBus` and `open_bus` (SocketCAN `canN` or the serial adapter `/dev/ttyUSB0`).
- `deploy_rs_dog_stand.py`: `--check` prints every joint angle (read only); without it,
  ramps all 12 joints into the stance and holds. Also provides `locate_legs()`, which
  finds each leg's CAN channel by motor ID.
- `launcher.py` + `install_jetson.sh`: the phone launcher (port 8080, starts at boot) and its
  one-time Jetson setup (CAN udev rule, systemd service). See `software/app/App.md`.
- `robot_check.sh` (on the Jetson): brings the CAN channels up at 1 Mbit/s, scans for the
  motors, then starts the walk with the phone remote. The phone shows the pre-flight
  checks first (see `software/app/App.md`); nothing gets torque before APPROVE and STAND.
  Policy: `$POLICY`, default round 2c. Python: `$PYTHON`, else `.venv`, else `python3`.
- `deploy_rs_dog_air_walk.py`: runs the walking policy. Rise into stance, then keyboard
  control: `w`/`s` ±0.2 m/s, `a`/`d` turn, `x` stop, `q` fade out and quit, Ctrl+C = limp.
  `--web` replaces the keyboard with the phone remote (`web_remote.py`, page in
  `software/app/web/`, see `software/app/App.md`): passive → STAND → WALK → SIT, joystick, E-STOP.

```sh
python software/control/deploy/deploy_rs_dog_air_walk.py --sim \
  --policy software/control/policy/round1/rs_dog_policy.onnx            # MuJoCo, held in the air
python software/control/deploy/deploy_rs_dog_stand.py --check            # real, read only
python software/control/deploy/deploy_rs_dog_air_walk.py \
  --policy software/control/policy/round1/rs_dog_policy.onnx --log air.csv   # real robot
```

Policies: `software/control/policy/round1/` (shuffles, feet up ~1 cm) and
`software/control/policy/round2c_higher_foot/` (3–5 cm steps, sees the last 3 steps of its inputs).
The input history length comes from the policy's `.json` (`history_length`, 1 if absent);
`ObsHistory` stacks it the way training did and is cleared at the start of every walk.

`--sim` uses the training model in `software/sim/models/rs_dog/`, held in the air. Add `--floor`
to let it loose on a floor (it starts lying down; STAND rises from the ground) with the
simulated IMU fed to the policy and the camera following the dog. On macOS the viewer
needs `mjpython` instead of `python` (`.venv/bin/mjpython`).

## Safety built in

- Each target stays within 10 N·m / kp of the measured angle (torque cap) and inside
  the joint range.
- Everything stops if a joint is more than `--max-error` (35°) from its target for 0.5 s,
  a motor reports a fault, goes above 70 °C, or misses 5 replies in a row.
- Late ticks restart the schedule (no catch-up bursts); the run summary prints how many.
- One worker thread per CAN channel: legs on separate channels are handled in parallel,
  legs sharing a channel (through a hub) take turns.

## Lessons from the hardware

- Use a fresh reading every tick: re-send the last command and use its reply. A 20 ms old
  reading made the single-motor policy oscillate by ±3.5°; with fresh readings, 0.02°.
- Serial timeout matters: a 20 ms read timeout made every exchange take 20 ms. 1 ms fixes it.
- The MIT frame has no torque limit field; the cap is enforced by clamping the target, and
  the same clamp is used in training.
- Home drift: if the start pose is taken as zero, friction makes repeated runs creep.
  Use fixed home angles (the motor map).
- First runs: read-only check → air test with logging → floor with small commands.
