# Single actuator: one control step by hand

One tick of the 50 Hz control loop for `Mjlab-SingleActuator-TrackAngle`,
worked through with the real numbers from this setup.

Files involved:

- `src/mjlab/asset_zoo/robots/single_actuator/xmls/single_actuator.xml`:
  the physical model.
- `src/mjlab/asset_zoo/robots/single_actuator/single_actuator_constants.py`:
  the motor (kp, kd, effort limit, armature, friction).
- `src/mjlab/tasks/single_actuator/single_actuator_env_cfg.py`:
  observations, action, rewards, events, termination.

## The situation

| | value |
|---|---|
| target (command) | 0.50 rad |
| arm angle | 0.20 rad |
| arm speed | 0.30 rad/s |
| previous action | 0.10 |

## Step 1: Observations (what the policy sees)

| term | calculation | value |
|---|---|---|
| `joint_pos` | angle − default (0) = 0.20 − 0 | **0.20** |
| `joint_vel` | speed − default (0) | **0.30** |
| `angle_error` | target − angle = 0.50 − 0.20 | **0.30** |
| `last_action` | copied | **0.10** |

The policy receives `[0.20, 0.30, 0.30, 0.10]`.

During training the actor sees the first two with noise added (±0.01 on the
angle, ±0.1 on the speed) to mimic imperfect sensors. The critic sees clean
values. Noise is left out here.

## Step 2: Action (what the policy outputs)

The network's output can't be computed by hand: it's the result of thousands
of trained weights. Assume it outputs **0.35**.

The action term turns that into a motor target:

```
motor target = action × scale + offset
             = 0.35 × (π/2) + 0
             = 0.35 × 1.5708
             = 0.5498 rad
```

It aims slightly past the real target (0.50). That's a learned trick for
getting the arm moving faster.

## Step 3: The motor (PD controller in the constants file)

```
torque = kp × (motor target − angle) − kd × speed
       = 20 × (0.5498 − 0.20)       − 1 × 0.30
       = 20 × 0.3498                − 0.30
       = 6.996 − 0.30
       = 6.70 N·m
```

The effort limit is 5 N·m, so it is clipped to **5.0 N·m**.

## Step 4: Physics (what MuJoCo does)

The joint itself loses a bit to bearing damping (0.05 × 0.30 = 0.015 N·m) and
dry friction (up to 0.01 N·m):

```
net torque ≈ 5.0 − 0.015 − 0.01 = 4.975 N·m
```

The total rotational inertia is the arm (about 0.0028) plus the rotor's
armature (0.01). Measured from the compiled model, it's **0.0128 kg·m²**:

```
angular acceleration = torque / inertia = 4.975 / 0.0128 ≈ 389 rad/s²
```

MuJoCo moves forward in physics steps of 0.005 s. After the first one:

```
new speed = 0.30 + 389 × 0.005 = 2.24 rad/s
new angle = 0.20 + 2.24 × 0.005 = 0.211 rad
```

It does 4 of these physics steps per policy step (decimation = 4), so the
policy acts every 0.02 s. The PD controller recomputes the torque on every
physics step as the arm moves.

## Step 5: Reward (the score)

To keep the arithmetic simple, the starting state is used here. The real
environment scores the state after the 4 physics steps.

| term | raw value | × weight | = |
|---|---|---|---|
| `track_angle` | exp(−(0.30 / 0.25)²) = exp(−1.44) = 0.237 | × 1.0 | **+0.2369** |
| `joint_vel` | 0.30² = 0.09 | × −0.005 | −0.00045 |
| `torque` | 5.0² = 25 | × −0.001 | **−0.0250** |
| `action_rate` | (0.35 − 0.10)² = 0.0625 | × −0.01 | −0.000625 |
| **sum** | | | **0.2108** |

mjlab then multiplies by the step time (0.02 s):

```
reward for this step = 0.2108 × 0.02 = 0.0042
```

## What this tells you

- **Still far from the target:** being 0.30 rad (17°) off only earns 0.237 of
  the possible 1.0 tracking points. The Gaussian is strict, so the policy is
  pushed to get close.
- **The torque penalty matters here:** the motor is at its 5 N·m limit, so it
  costs 0.025, about 10% of what the tracking earns. That's what discourages
  slamming the motor at full torque all the time.
- **The other penalties are tiny:** they just nudge the motion toward being
  smooth.
- **The best possible score:** perfectly on target, with no motion, no torque
  and no change in action, scores 1.0 × 0.02 = 0.02 per step. Over a 10 s
  episode (500 steps) that's 10. The trained policy got about **9.5** ("Mean
  reward" in the training log), so it is near perfect for about 95% of the
  time. Most of the rest is time spent travelling to new targets.

## Termination and events

- **Termination:** the episode has been running for 0.02 s, which is less than
  10 s, so it continues. A 10 s timeout is the only end condition.
- **Events:** nothing happens mid-episode. At each reset the arm is placed at
  a random angle between −1.57 and 1.57 rad (default 0 + a random offset),
  with a random speed between −0.5 and 0.5 rad/s, and a new target is drawn.
  The arm never starts at the same place twice during training.
