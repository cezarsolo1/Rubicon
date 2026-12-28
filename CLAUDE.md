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
- Full requirements: `software/control/REQUIREMENTS.md` (draft, written together with the user;
  open questions in its last section).

## Repo layout
Top level: `hardware/` (physical build), `software/` (everything that runs or simulates),
`modules/` (add-on modules), `docs/` (notes).

- `hardware/`: see `hardware/README.md`.
  - `parts/`: 3D-printed parts, one folder each (script, STL, slicer .3mf together; edit the
    script, not the STL). `body_frame/` (`body-n.stl`: two end plates + two Ø25 mm tubes),
    `canhub_case/` (snap base + lid), `torso_servo_mount/`, `star_bar_yoke/` (bar on the servo), `undertray/` (zip-tie cable tray
    under the tubes for the CAN hub case; `view_undertray.py` shows it on the sim dog),
    `oak_mount/` (OAK-D Lite on the servo mount saddle, camera 20 deg up; `.3mf` = Bambu
    Studio project), `stand/` (parking stand: 2 towers + 2 floor bars; `view_stand.py`).
  - `electronics/`: wiring diagram link and notes. `BOM.md`: parts list (empty so far).
- `software/`
  - `control/motors/`: RS00 CAN tools (`rs_at.py`, `rs_can_watch.py`), motor map
    `rs_dog_motors.json` (IDs, signs, home angles), `CAN.md` (setup, timing, troubleshooting).
  - `control/policy/`: walking policies (ONNX + `rs_dog_policy.json` observation/action
    contract + sim and hardware results), one folder per round.
  - `control/deploy/`: Python deploy scripts (read-only check, stand, air/floor walk, `--sim`),
    phone launcher and Jetson install scripts.
  - `control/imu/imu_watch.py`: live BNO055 readout on the Jetson (I²C, stdlib only), in the
    policy's terms (projected gravity, angular velocity).
  - `control/camera/`: `oak_depth_stream.py` (live colour + depth + distance web page, port
    8090, runs on the Jetson) and `OAK.md` (setup, udev rule, SSD install).
  - `app/`: phone remote web pages (`web/index.html`, `web/launcher.html`, served by
    `control/deploy/web_remote.py` and `launcher.py`); see `app/App.md`.
  - `sim/models/`: simulation models. `rs_dog/` = the model the walking policy trains on
    (mjlab `rs_dog.xml`, joints `{FL,FR,RL,RR}_{hip,thigh,calf}_joint`). `rs_dog/dog/` =
    **older version** of the dog model (see its README), kept because it is the only one
    with the arm: `build_dog.py` generates `dog.xml`, `dog_with_arm.xml` and `meshes/` from
    `hardware/Full_dog.stl` (edit the script, not the XML; restore the STL with
    `git checkout 72e3c33 -- hardware/Full_dog.stl` before rebuilding); `view_dog_arm.py`
    opens dog + arm. `view_full_build.py` = the full build (servo mount, bar on its yoke, second battery,
    tray, CAN case) parked on the stand with physics at the measured 6.0 kg; `out.png`
    argument = settle, report and render.
  - `sim/training/`: the mjlab additions used to train the walking policies (dog model,
    tasks, reward recipes, export/eval scripts), round 19's checkpoint, setup and training
    commands.
  - `infra/`: placeholder so far.
- `modules/`: add-on modules. `ro-arm/` = RoArm-M2 MuJoCo model, URDF, `view.py`;
  `painting_project/` = paint roller on the servo bar, with drivers and control (see its README);
  `smart-art/` = wall pen plotter with the bar upright on the dog, draws SVGs (see its README);
  `servo_keyboard_control.py` drives a serial servo from the keyboard.
- `docs/notes/`: learning notes (RS00 motor to leg, single-actuator worked example).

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

As of 2026-12-27:
- Smart art (`modules/smart-art/`, simulation only): dog faces the wall, bar points up and tilts +/-45
  deg, piston sets the reach, pen lift at the tip; `control/draw.py file.svg`. For murals:
  `control/spray.py` (spray nozzle at the tip, pot + compressor on the ground, hoses, colours from the SVG). Needs a new servo mount
  (shaft forward, centred), a new place for the camera, and a precise servo.
- Painting project (`modules/painting_project/`, simulation only): paint roller on a linear piston
  (0.5 m travel) on the servo bar. `control/go_to.py`: type a height, the OAK-D Lite depth gives the
  wall distance, a touch sensor finds the wall, the roller rolls and paints at 5 N.
  `drivers/` = servo (ESP32 serial, tested only against a fake ESP32), piston, camera, touch.
- `view_full_build.py` now has the bar on its yoke (`hardware/parts/star_bar_yoke/`). To build it, the
  servo must be turned round or the yoke mirrored, and the axis moved 8 mm forward, 4 mm out.
- Guesses to replace with real values: servo model and torque (6 N*m), piston, bar, roller.
- Next: choose the piston and how to feel the wall (motor current + soft spring, or a load cell),
  try the servo driver on the real servo, check whether the 6 kg dog tips with the arm out.

As of 2026-12-20:
- Walking: round 19 (`software/control/policy/round19_go2_recipe/`), Unitree's Go2 reward recipe on
  the 6 kg full build with a 13 N·m cap, is the chosen policy (sim only so far).
- OAK-D Lite: works on the Jetson. Live colour + depth + distance page on port 8090
  (`software/control/camera/`). Camera mount `hardware/parts/oak_mount/oak_mount.stl` designed and sliced,
  not printed yet; check USB-C up vs down before printing (the mount assumes USB-C up).
- Jetson: install new software on the 1 TB SSD (`/mnt/ssd`), not the SD card.
- Real-robot gap: the deploy script still feeds the policy a fake level IMU; the BNO055
  (`software/control/imu/imu_watch.py`) has to be wired in before round 19 runs on the robot.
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
  `software/control/deploy/robot_check.sh` = CAN up + scan + start it. Tested in sim only.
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
  See `software/control/motors/CAN.md`.
- Walking: round 1 policy (`software/control/policy/round1/`) stands and steps on the real robot
  (shuffling gait, feet lift ≈ 1 cm, no IMU yet). Floor torques match the sim closely.
- Round 2c (`software/control/policy/round2c_higher_foot/`): 3–5 cm steps, trained with the 10 N·m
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
