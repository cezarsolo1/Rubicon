# App

## Phone remote (prototype, 2026-12-11)

A web page served by the robot itself: no app store, no cloud, nothing to install.

- **Where it runs:** the Jetson, on the local Wi-Fi. The phone joins the same network and
  opens `http://<jetson-ip>:8080` (printed at start; currently `192.168.88.199`).
  Tip: "Add to Home Screen" makes it open full screen like an app.
- **What it does:** STAND / WALK / SIT, a joystick (forward/back + turn), a max-speed slider
  (default 0.4 m/s), E-STOP, and live status (phase, applied command, battery voltage,
  max torque, loop time, late ticks, errors).
- **Files:** `app/web/index.html` (the page, plain HTML/JS) and
  `control/deploy/web_remote.py` (server, Python standard library only).
- **Start it:** `--web` on the walk script:
  ```sh
  .venv/bin/python control/deploy/deploy_rs_dog_air_walk.py --sim --no-viewer --web \
    --policy control/policy/round2c_higher_foot/rs_dog_policy.onnx      # sim
  .venv/bin/mjpython control/deploy/deploy_rs_dog_air_walk.py --sim --floor --web \
    --policy control/policy/round2c_higher_foot/rs_dog_policy.onnx      # sim on the floor + viewer (macOS)
  .venv/bin/python control/deploy/deploy_rs_dog_air_walk.py --web \
    --policy control/policy/round2c_higher_foot/rs_dog_policy.onnx --log floor.csv   # real robot
  ```

### Modes
`passive` (start, no torque) → STAND → `rise` → `stand` (holds the stance) → WALK → `walk`
(policy + joystick) → STAND ramps back to `stand` → SIT → `fade` (gains to zero) → `passive`.
E-STOP goes to `passive` at once from any mode; recovery is an explicit STAND.

### Safety rules
- Dead man: the page sends every 100 ms; the robot zeroes the speed after 0.3 s of silence
  from the driving phone (finger lifted, page hidden, Wi-Fi lost). The dog then stands still
  under the policy; it does not sit down on its own (SR-1's damping → passive is not done yet).
- One driver: the first phone to send drives; others only watch, until the driver has been
  silent 1.5 s. E-STOP is accepted from every phone.
- Speeds are clamped on the robot to the keyboard limits (−0.6…0.8 m/s, ±0.9 rad/s).
- No login: anyone on the same Wi-Fi can open the page. Fine on a private network; add a
  token or HTTPS before using shared or public Wi-Fi.
- The phone E-STOP is software. Keep the hardware switch within reach.

### Later
- Becomes the `teleop` process of the iceoryx2 stack (FR-20, SR-1); the message
  (`vx`, `yaw`, `mode`) is shaped for that.
- Camera view (OAK-D Lite), remote access from outside the LAN (relay), arm control.
