# Rubicon

Quadruped robot ("the dog") with a RoArm-M2-S arm on the front, for landscaping and
construction tasks (see README.md).

## Stack and decisions
- Control: multi-process, iceoryx2 for IPC. **Prototype in Python first (P1, sim only), then
  migrate process by process to Rust (P2), then run on the robot (P3).**
- Sim: MuJoCo. Visualisation/recording: Foxglove (MCAP).
- Development is native (no containers). Fleet management later with balenaCloud (containers).
- Hardware: 12 × RobStride 00 motors over CAN (3 per leg: abduct, hip, knee), Bosch BNO055 IMU,
  Jetson Orin Nano 8 GB onboard (JetPack 6), Luxonis OAK-D Lite stereo camera on the torso servo mount, tilted 20 deg up
  (cameras `oak_rgb`, `oak_left`, `oak_right` in sim), wrist camera on the arm (`arm_wrist_cam`,
  model not chosen yet), RoArm-M2-S arm (ESP32, serial JSON).
- Walking: RL PPO policy, ONNX, 50 Hz, MIT (impedance) mode, trained **without** the arm.
  A policy trained with the arm comes later.
- Full requirements: `control/REQUIREMENTS.md` (draft, written together with the user;
  open questions in its last section).

## Repo layout
- `hardware/ro-arm/`: RoArm-M2 MuJoCo model (`ro-arm.xml`), URDF, meshes, `view.py`.
- `hardware/dog/`: articulated dog model. `build_dog.py` generates `dog.xml`, `meshes/` and
  `../dog_with_arm.xml` from `hardware/Full_dog.stl`. Generated files: edit the script, not the XML.
  `Full_dog.stl` was removed from the tree; restore with
  `git checkout 72e3c33 -- hardware/Full_dog.stl` before rebuilding.
- `hardware/dog_with_arm.xml`: dog + arm on the front plate; `hardware/view_dog_arm.py` opens it.
- `hardware/rs_dog_sim/`: the dog model the walking policy was trained on (mjlab `rs_dog.xml`,
  joint names `{FL,FR,RL,RR}_{hip,thigh,calf}_joint`, built separately from `hardware/dog/`).
- `hardware/stl/`: printable/reference STLs (`body-n.stl` = body frame: two end plates + two
  Ø25 mm tubes; CAN hub snap case base + lid; `torso_servo_mount.stl`).
- `hardware/mount/`: `build_undertray.py` generates `undertray.stl`, a zip-tie cable tray
  under the body tubes for the CAN hub case and cable hub (edit the script, not the STL).
- `hardware/mount/build_oak_mount.py`: generates `oak_mount.stl`, the zip-tie OAK-D Lite
  mount on the torso servo mount's saddle (camera 20 deg up); `oak_mount_A1mini_PLA.3mf` =
  Bambu Studio project.
- `control/camera/`: `oak_depth_stream.py` (live colour + depth + distance web page, port
  8090, runs on the Jetson) and `OAK.md` (setup, udev rule, SSD install).
- `hardware/stand/`: `build_stand.py` generates the parking stand (2 towers cradling the tubes,
  2 floor bars, zip ties); `view_stand.py` / `hardware/mount/view_undertray.py` show them on
  the sim dog.
- `hardware/view_full_build.py`: the full build (torso servo mount, second battery, tray, CAN
  case) parked on the stand with physics at the measured 6.0 kg; `out.png` argument = settle,
  report and render. Its docstring records where the mount and battery sit.
- `control/motors/`: RS00 CAN tools (`rs_at.py`, `rs_can_watch.py`), motor map
  `rs_dog_motors.json` (IDs, signs, home angles), `CAN.md` (setup, timing, troubleshooting).
- `control/policy/round1/`: walking policy ONNX + `rs_dog_policy.json` (observation/action
  contract) + sim and hardware results.
- `control/deploy/`: Python deploy scripts (read-only check, stand, air/floor walk, `--sim`).
- `app/`: phone remote web page (`app/web/index.html`, served by
  `control/deploy/web_remote.py` via the walk script's `--web`); see `app/App.md`.
- `control/imu/imu_watch.py`: live BNO055 readout on the Jetson (I²C, stdlib only), in the
  policy's terms (projected gravity, angular velocity).
- `sim/training/`: the mjlab additions used to train the walking policies (dog model, tasks,
  reward recipes, export/eval scripts), round 19's checkpoint, setup and training commands.
- `docs/notes/`: learning notes (RS00 motor to leg, single-actuator worked example).
- `infra/`: placeholder so far.

## Conventions
- Python: use the project venv `.venv/` (`.venv/bin/python ...`); it has mujoco, scipy and
  manifold3d (mesh booleans for printed parts).
- Model frames: front = +Y, left = −X, up = +Z. Joint names `{FL,FR,BL,BR}_{abduct,hip,knee}`
  and `arm_{base,shoulder,elbow,gripper}`.
- `dog_with_arm.xml` uses `angle="radian"`; angles in generated MJCF must be radians.
- Leg masses, joint limits and motor gains in `build_dog.py` are estimates; arm actuators use
  kp=60 in `ro-arm.xml`.

## Working with the user
- Write requirements and plans **together**: one topic at a time, ask the few decisions that
  matter, fold in the answers, explain the reasoning. Don't hand over a finished draft.

## Current status and next steps
Keep this section up to date at the end of each working session.

As of 2026-12-20:
- Walking: round 19 (`control/policy/round19_go2_recipe/`), Unitree's Go2 reward recipe on
  the 6 kg full build with a 13 N·m cap, is the chosen policy (sim only so far).
- OAK-D Lite: works on the Jetson. Live colour + depth + distance page on port 8090
  (`control/camera/`). Camera mount `hardware/mount/oak_mount.stl` designed and sliced,
  not printed yet; check USB-C up vs down before printing (the mount assumes USB-C up).
- Jetson: install new software on the 1 TB SSD (`/mnt/ssd`), not the SD card.
- Real-robot gap: the deploy script still feeds the policy a fake level IMU; the BNO055
  (`control/imu/imu_watch.py`) has to be wired in before round 19 runs on the robot.
- Next for vision: 3D mapping (RTAB-Map first, Isaac ROS cuVSLAM + nvblox later).

As of 2026-12-11:
- Phone remote: `deploy_rs_dog_air_walk.py --web` serves a page on port 8080 (STAND/WALK/SIT,
  joystick, E-STOP, status, 0.3 s dead man). Tested in sim only; not yet on the real robot.
  `mujoco` was added to `.venv` (it was missing). The page shows battery voltage (P_VBUS
  read from one motor ~1/s, 5 ms timeout) instead of motor temperature.
- Sim: `--sim --floor` puts the dog free on a floor (starts lying down, simulated IMU fed
  to the policy, camera follows). On macOS run it with `.venv/bin/mjpython` for the viewer.
  Round 2c and round 1 both stand up, walk, turn and stop there; `onnxruntime` added to `.venv`.
- Phone app pre-flight: `--web` starts in a `check` phase (motors, joint angles, battery,
  temperature, loop time, policy); APPROVE on the phone replaces the terminal "yes".
  `control/deploy/robot_check.sh` = CAN up + scan + start it. Tested in sim only.
- Phone launcher: `install_jetson.sh` (udev CAN rule + `rubicon-launcher` systemd service,
  port 8080) lets the phone pick a policy and START/STOP the robot program (port 8081).
  Logs go to `logs/` (git-ignored). Tested in sim on the Mac; not yet installed on the Jetson.
- Full build and mass: robot weighed ~6.0 kg with everything on, incl. a second 500 g battery
  (120 x 75 x 65 mm, on top of the tubes, +25..-95 mm from the body centre) and the torso
  servo mount (saddle +30..+70 mm, servo holder front-left; 24 mm clear of the stand's front
  cradle when parked, behind the tray's tube ties at ~+78). The walking policies were trained
  at 5.41 kg: check torque headroom at 6.0 kg (round 2c peaks up to 8 N·m of the 10 N·m cap).

As of 2026-12-07:
- Hardware: all 12 RS00s answer over a 5-channel gs_usb SocketCAN adapter; currently all on
  one channel through a hub (≈ 13 ms per 50 Hz step). Supply: 10S pack, ≈ 40 V.
  Onboard computer: Jetson Orin Nano. BNO055 over I²C (the board has no UART mode pins).
  See `control/motors/CAN.md`.
- Walking: round 1 policy (`control/policy/round1/`) stands and steps on the real robot
  (shuffling gait, feet lift ≈ 1 cm, no IMU yet). Floor torques match the sim closely.
- Round 2c (`control/policy/round2c_higher_foot/`): 3–5 cm steps, trained with the 10 N·m
  cap, 3-step observation history now supported by the deploy code; simulated, not yet run
  on the robot. Its legs swing in under the body, so it cannot walk off the parking stand.
- Next for walking: air test of round 2c, IMU in the loop, motor model re-measured at 40 V.

As of 2026-11-26:
- Done: arm model, articulated dog model, dog + arm scene (all viewable in MuJoCo);
  control requirements draft v0.4.
- Next, in order:
  1. Arm pressure/contact sensing: servo load feedback vs a force sensor at the gripper,
     and what force precision each task needs (plastering = hold a steady force,
     tiling = detect contact). Not yet decided.
  2. Interface spec: iceoryx2 services, message types, rates, mode state machine.
  3. Milestones M1–M6 (plumbing → stand → walk → arm → safety → first Rust process), then tickets.
- Still unknown: wrist camera model, real-time kernel on the Jetson.
- The Jira MCP server needs Docker, which isn't installed; tickets go in a markdown file for now.
