# Walking policy, round 1 (flat ground)

PPO policy trained in MuJoCo (mjlab, MuJoCo-Warp) on flat ground, exported to ONNX.
`rs_dog_policy.json` is the contract the deploy code follows: joint order, observation
layout, action scaling, default pose, joint ranges and PD gains.

- Rate: 50 Hz. Output: 12 joint position targets, tracked by the motors' own PD loop
  (RS00 MIT mode, kp 20, kd 1).
- Inputs (45): body angular velocity (3), gravity direction in the body frame (3), joint
  angles relative to the default pose (12), joint velocities (12), previous action (12),
  velocity command vx, vy, yaw rate (3). Observation normalization is inside the ONNX model.
- Action: `target = action * 0.175 + default pose`. Default pose: hip 0, thigh 0.6, knee −1.2 rad.
- No observation history. Trained with the 24 V RS00 motor model (14 N·m stall,
  0 N·m at 33 rad/s). On the robot, each target is kept within 10 N·m / kp of the measured
  angle (torque cap); this policy was trained without that cap.

## Simulation, flat floor

8 robots per command, 8 s each, averages over the last 5 s.

| Command | Actual | Falls | Foot lift | Peak torque hip / thigh / knee | RMS torque |
|---|---|---|---|---|---|
| stand | 0 | 0/8 | 0 cm | 0.5 / 0.7 / 1.3 N·m | 0.56 N·m |
| forward 0.3 m/s | 0.24 m/s | 0/8 | 0.4 cm | 1.4 / 2.7 / 2.8 N·m | 0.84 N·m |
| forward 0.6 m/s | 0.51 m/s | 0/8 | 0.8 cm | 1.6 / 3.8 / 2.9 N·m | 1.02 N·m |
| forward 1.0 m/s | 0.75 m/s | 0/8 | 1.2 cm | 3.5 / 6.4 / 6.3 N·m | 1.44 N·m |
| backward 0.4 m/s | 0.34 m/s | 0/8 | 0.4 cm | 1.5 / 3.3 / 2.4 N·m | 0.88 N·m |
| sideways 0.3 m/s | 0.22 m/s | 0/8 | 0.6 cm | 2.5 / 1.5 / 2.6 N·m | 0.76 N·m |
| turn 0.6 rad/s | 0.58 rad/s | 0/8 | 0.3 cm | 2.0 / 1.5 / 2.5 N·m | 0.76 N·m |
| forward 0.4 + turn 0.4 | 0.34 m/s, 0.37 rad/s | 0/8 | 0.6 cm | 1.9 / 3.5 / 2.9 N·m | 0.90 N·m |

Stable in every direction, reaches 80–85 % of the commanded speed, but shuffles: the feet
lift only 0.4–1.2 cm, so it cannot handle obstacles.

## Real robot

- Held in the air (≈ 31 V): all joint directions correct, joints within 2–11° of their
  targets, under 0.7 N·m.
- On the floor (≈ 31 V): stood and stepped on keyboard commands. Peak torques hip / thigh /
  knee ≈ 1.2–1.9 / 1.7–2.9 / 2.5–2.7 N·m, close to the simulation; RMS within 0.1–0.4 N·m.
- Power at ≈ 31 V: standing ≈ 20 W, walking ≈ 30 W, walking with 3 kg extra ≈ 50 W.
- No IMU yet: the policy is fed "level and still", so it cannot sense tilt. Not safe to
  rely on without supervision.
- First run on the 10S pack (≈ 40 V) done; the voltage dropped by only 0.16 V over the run.
  The higher voltage gives more torque at speed than the 24 V model the policy was trained with.
