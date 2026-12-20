# Walking policy, round 2c: higher foot steps (flat ground)

The successor of round 1 for flat floors. It lifts its feet 3–5 cm instead of round 1's
0.4–1.2 cm shuffle, never hops, and was trained with the same 10 N·m torque cap the robot
enforces. Same robot model, outputs, gains and default pose as round 1; see that README for
the shared parts of `rs_dog_policy.json`.

## What is different from round 1

- **Inputs: 135 = the last 3 steps of the same 45 inputs.** The robot has no speed sensor;
  from how its joints and body moved over the last 3 steps the policy estimates its speed.
  Layout (`history_length: 3` in the json): per input, oldest step first, then the next input:
  `[ang_vel t-2, t-1, t] [gravity ×3] [joint pos ×3] [joint vel ×3] [actions ×3] [command ×3]`.
  On the first step of a walk every slot holds that step's value. `ObsHistory` in
  `software/control/deploy/deploy_rs_dog_air_walk.py` builds exactly this; it was checked against
  the training code over 150 steps × 4 robots: all 135 inputs identical.
- **Trained with the 10 N·m cap** (target within 0.5 rad of the measured angle), so the
  deploy clamp changes nothing it has not seen.
- **Rewards for stepping:** foot height target 8 cm (round 1: 6 cm), clearance penalty −3
  (−2), swing-height penalty −2 (−0.25), air-time reward 0.5 for 0.12–0.5 s swings from
  0.1 m/s (off in round 1), a −2 penalty when all four feet are off the ground (round 2b
  learned to hop without it), joints allowed to fold further while walking.

## Simulation, flat floor

8 robots per command, 8 s each, averages over the last 5 s.

| Command | Actual | Falls | Foot lift | Peak torque hip / thigh / knee | RMS torque |
|---|---|---|---|---|---|
| stand | 0 | 0/8 | 0 cm | 0.9 / 1.4 / 1.6 N·m | 0.62 N·m |
| forward 0.3 m/s | 0.19 m/s | 0/8 | 3.2 cm | 4.1 / 6.3 / 4.2 N·m | 0.88 N·m |
| forward 0.6 m/s | 0.36 m/s | 0/8 | 4.2 cm | 3.8 / 8.3 / 5.8 N·m | 1.08 N·m |
| forward 1.0 m/s | 0.53 m/s | 0/8 | 5.0 cm | 5.2 / 6.0 / 8.1 N·m | 1.31 N·m |
| backward 0.4 m/s | 0.27 m/s | 0/8 | 3.8 cm | 3.3 / 3.4 / 3.5 N·m | 0.93 N·m |
| sideways 0.3 m/s | 0.19 m/s | 0/8 | 3.9 cm | 4.5 / 2.7 / 3.1 N·m | 0.90 N·m |
| turn 0.6 rad/s | 0.56 rad/s | 0/8 | 3.2 cm | 4.3 / 4.8 / 4.2 N·m | 0.90 N·m |
| forward 0.4 + turn 0.4 | 0.26 m/s, 0.36 rad/s | 0/8 | 3.5 cm | 4.0 / 4.0 / 3.3 N·m | 0.91 N·m |

- Steps 3–4× higher than round 1; relative to leg length about what a Unitree Go2 lifts.
- Slower than commanded (~60 %; round 1 ~80 %): command more to go faster.
- Average torque about the same as round 1; short peaks up to 8 N·m, under the 10 N·m cap.
- In the deploy program's simulator (held in the air, 0.4 m/s) the knee swings 34° vs
  round 1's 9°.

## Known limits

- **Legs swing in under the body.** On open floor the rear-right knee comes to the body's
  centreline and the front-left knee to ~14 mm from it (round 1: never closer than ~23 mm).
  Keep that in mind for anything mounted low under the body. It also drifts ~11 cm to one
  side per metre walked.
- **It cannot walk off the parking stand** (`hardware/parts/stand`): in simulation the rear-right
  leg catches a tower after ~10 cm, even with tower tops narrowed to ±30 mm. Stand up from
  the stand, then lift the robot off or slide the stand out before walking. (Round 1 at
  0.4 m/s did walk off a ±30 mm version.)
- No IMU yet: like round 1 it is fed "level and still" on the robot.
- Not yet run on the real robot.

## Running it

```sh
python software/control/deploy/deploy_rs_dog_air_walk.py --sim \
  --policy software/control/policy/round2c_higher_foot/rs_dog_policy.onnx          # simulator
python software/control/deploy/deploy_rs_dog_air_walk.py \
  --policy software/control/policy/round2c_higher_foot/rs_dog_policy.onnx --log air_2c.csv   # robot
```

First on the robot: held in the air (or standing up from the stand), then the floor with
small commands. The deploy program refuses to start if the `.onnx` and `.json` disagree on
the number of inputs.
