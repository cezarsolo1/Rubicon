# Walking policy, round 19: Unitree's Go2 recipe (flat ground, full build)

The best walker so far. Trained on the robot as built, **6.0 kg** with the second battery
and the torso servo mount, with a **13 N·m** torque cap. It follows speed commands far more
closely than round 1 or round 2c and lifts its feet about 3 cm.

## How it was trained

Unitree's Go2 reward set (their `unitree_rl_gym`, built on ETH's legged_gym) instead of the
Go1-style recipe used for rounds 1–2c:

- speed tracking 1.0, turn tracking 0.5 (both `exp(-error² / 0.25)`)
- penalties: vertical bounce −2.0, roll/pitch rate −0.05, torque² −0.0002, joint
  acceleration −2.5e-7, change of action −0.01, joint limits −10, thigh / knee motor / calf
  touching the ground −1.0
- **step reward +1.0 at each landing: (swing time − 0.4 s).** Short shuffling steps cost and
  longer swings pay, which is what lifts the feet. The Go2 uses 0.5 s; 0.4 s is that scaled to
  these 24 cm legs (step times scale with the square root of leg length).
- no "stay near the standing pose" reward and no foot-height target

Not copied from the original recipe: clipping the summed reward at zero. 4096 simulated robots,
3000 iterations from scratch.

## Inputs and outputs

The same 45 inputs as round 1, with **no history** (`history_length: 1`):
`[ang_vel 3] [gravity 3] [joint pos 12] [joint vel 12] [last actions 12] [command 3]`.
Outputs, gains (kp 20, kd 1), default pose and joint order are the same as round 1. The only
change in the json is `effort_limit: 13.0`: the deploy program keeps every target within
13/20 = 0.65 rad of the measured angle (round 1 / 2c: 10 N·m, 0.5 rad).

## Simulation, flat floor (6.0 kg model)

8 robots per command, 8 s each, averages over the last 5 s.

| Command | Actual | Falls | Foot lift | Peak torque hip / thigh / knee | RMS torque |
|---|---|---|---|---|---|
| stand | 0 | 0/8 | 0.3 cm | 0.8 / 1.0 / 2.2 N·m | 0.75 N·m |
| forward 0.3 m/s | 0.28 m/s | 0/8 | 2.9 cm | 3.0 / 4.9 / 4.4 N·m | 0.97 N·m |
| forward 0.6 m/s | 0.56 m/s | 0/8 | 2.9 cm | 3.0 / 4.5 / 4.7 N·m | 1.23 N·m |
| forward 1.0 m/s | 0.84 m/s | 0/8 | 2.8 cm | 5.1 / 12.3 / 6.9 N·m | 1.76 N·m |
| backward 0.4 m/s | 0.39 m/s | 0/8 | 2.0 cm | 2.3 / 3.1 / 3.9 N·m | 1.10 N·m |
| sideways 0.3 m/s | 0.27 m/s | 0/8 | 2.5 cm | 4.3 / 4.1 / 4.8 N·m | 1.13 N·m |
| turn 0.6 rad/s | 0.56 rad/s | 0/8 | 2.7 cm | 2.5 / 2.9 / 3.9 N·m | 0.92 N·m |
| forward 0.4 + turn 0.4 | 0.38 m/s, 0.36 rad/s | 0/8 | 3.0 cm | 3.3 / 4.1 / 5.5 N·m | 1.05 N·m |

Compared on the same 6 kg model: round 2c reaches 0.34 m/s at a 0.6 command (3–5 cm lift);
round 19 reaches 0.56 m/s (about 3 cm lift).

`round19_sim_walk.mp4`: stand, forward 0.3 and 0.6 m/s, turn left, sideways, backward,
stand.

## Known limits

- **At 1 m/s the thigh peaks at 12.3 N·m**, close to the 13 N·m cap. Keep commands at or
  below 0.6 m/s at first (5 N·m peaks).
- When standing still it fidgets: one foot hovers just off the ground now and then. The
  recipe has no reward for standing calmly.
- No IMU yet: like the earlier rounds it is fed "level and still" on the robot.
- Not checked yet: walking off the parking stand, how far the legs swing under the body.
- Not yet run on the real robot.

## Running it

```sh
python software/control/deploy/deploy_rs_dog_air_walk.py --sim \
  --policy software/control/policy/round19_go2_recipe/rs_dog_policy.onnx          # simulator
python software/control/deploy/deploy_rs_dog_air_walk.py \
  --policy software/control/policy/round19_go2_recipe/rs_dog_policy.onnx --log air_19.csv   # robot
```

First on the robot: held in the air, then the floor with small commands (≤0.3 m/s). The
deploy program refuses to start if the `.onnx` and `.json` disagree on the number of inputs.
