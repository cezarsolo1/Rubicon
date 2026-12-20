# From One Motor to a Walking Dog

RL sim-to-real with mjlab and RobStride RS00 motors. Written 2026-10-22, updated
2026-10-24.

This is the record of how we went from a single bare motor in simulation to a
two-joint leg that steps forward and backward on keyboard command on real
hardware (the real foot within 2 mm of the simulated one), and from there to a
12-motor quadruped built from the CAD, wired up, walking under keyboard control
in simulation, and taking its first keyboard-driven steps on the real floor,
with motor torques matching the sim. Each step lists what we did, what we
measured, and what we learned.

---

## 0. Goal and setup

**The ladder.** Learn sim-to-real one rung at a time, so that each new problem
appears on its own:

1. One actuator tracking a target angle.
2. One leg (hip + knee).
3. A full quadruped (ElectroPup geometry, 12 RS00 motors).

**Hardware**

| Part | Details |
|---|---|
| Motors | RobStride RS00: 14 N·m peak, 5 N·m rated, 10:1 gearbox, ~33 rad/s, ±4π rad encoder range |
| Motor IDs | Bench motor = 1; leg hip = 2, leg knee = 3 |
| Supply | ~24 V |
| CAN adapter (first) | RobStride USB-CAN module: CH340 serial, AT framing, 921600 baud, `/dev/ttyUSB0` |
| CAN adapter (now) | 5-channel USB-C gs_usb / candleLight SocketCAN adapter, `can0`–`can4`, motors on `can4` |
| Leg | Hip motor clamped to a table edge; upper link 40 g PLA, lower link 30 g, both 11.5 cm; the upper link bolts to the knee motor's *output*, so the knee motor body swings with the lower link |

**Software.** mjlab (MuJoCo Warp + rsl_rl PPO) for training, ONNX Runtime for
running policies on the hardware, your own `rs_at.py` for the RobStride
protocol (never modified; everything else wraps it).

---

## 1. Single actuator in simulation

**What we built.** A one-joint MuJoCo model (`single_actuator.xml`) and an mjlab
task, `Mjlab-SingleActuator-TrackAngle`: every 3–6 s a random target angle in
±90° appears and the policy must move the joint there.

The pieces of an RL task, as we used them:

| Piece | What it is here |
|---|---|
| Observation | joint angle, joint velocity, target − angle, last action (4 numbers) |
| Action | one number, scaled to a position target for the motor's PD controller |
| Reward | +1 when on target (gaussian of the error), small penalties on speed, torque and jerky actions |
| Termination | only a 10 s time-out |
| Events | random start angle and velocity at each reset |
| Control rate | 50 Hz policy, 200 Hz physics |

**Training ladder.** We trained weak → strong on purpose (smaller nets, fewer
iterations, then more) to see what each change buys. Short runs learn to
"stand still"; more iterations learn real tracking; the shaping penalties make
the motion smooth.

**Learned**

- An RL task is mostly bookkeeping: what the policy sees, what it controls,
  what it is paid for. Getting those three right matters more than the network.
- Always look at the policy in the viewer, not just the reward curve.

---

## 2. Measuring the real motor (system identification)

The first sim used datasheet guesses. Before trusting any policy on hardware we
measured the bare RS00 with five tests in MIT mode (still, breakaway, speed,
ringing, steps), using `rs_sysid_collect.py`.

| Quantity | Datasheet guess | Measured |
|---|---|---|
| Armature (rotor inertia through gearbox) | 0.0025 kg·m² | **0.018 kg·m²** (7× higher) |
| Dry friction | 0.02 N·m | **0.15 N·m** (0.11 moving, ~0.19 to start) |
| Viscous damping | – | 0.0014 N·m·s/rad (almost none) |
| Torque–speed | – | 14 N·m at rest falling linearly to 0 at 33 rad/s |
| Velocity noise | – | std 0.039 rad/s |

With these numbers the sim matched held-out real steps within **0.46° RMS**
(0.52° through the full mjlab environment).

**Learned**

- Datasheet-based guesses can be badly wrong. The armature was off by 7×, which
  changes how fast and how bouncy everything is.
- Measure, then fit, then check against data you did *not* fit on.
- The encoder is absolute (reads e.g. 5.4 rad at rest), so every deploy has to
  subtract a "home" angle.

---

## 3. One motor on real hardware

**Export.** `export_single_actuator.py` writes the policy as ONNX plus a JSON
"contract": observation order and units, action scale, control rate, PD gains.
The hardware loop must reproduce training exactly, and the contract is how it
knows what "exactly" means. ONNX vs PyTorch outputs agree to ~1e-6.

**Deploy loop** (`deploy_single_actuator.py`): read the motor, build the 4
observations, run the network, send an MIT frame (target, kp 20, kd 1), at
50 Hz, logging every step to CSV.

**Problem 1: a ±3.5° oscillation.** The policy wobbled around every target. It
was using the reply to the *previous* command as its observation, so it saw the
joint ~20 ms in the past. A sim with a 20 ms observation delay reproduced the
wobble within 0.3°. Fix: each tick, send a fresh request first and use that
reply. Result: 0.02° peak-to-peak.

**Problem 2: the loop fell behind.** `rs_at` waits 20 ms for serial replies.
Setting the serial timeout to 1 ms (in the deploy loop, not in `rs_at.py`) cut
each exchange to ~3.2 ms.

**Problem 3: no torque limit in MIT mode.** The MIT frame has no torque field.
We cap torque by keeping the sent target within `cap / kp` of the measured angle
(10 N·m / 20 = 0.5 rad), and the *same* clamp runs in training
(`ClampedJointPositionAction`) so the policy learns with what the hardware does.
We ramped the cap 5 → 10 N·m after the 5 N·m version ran cleanly.

**Results (10 N·m policy with randomized 0–20 ms delay in training):** small
steps match the sim within 0.20°, big steps within 1.0° RMS, top speed
7.8 rad/s.

**Learned**

- Latency is the first thing to suspect when a policy oscillates on hardware
  but not in sim. Reproduce it in sim to be sure.
- Whatever the hardware does to the command (clamps, limits, delays), do the
  same thing in training.
- The motor's 50 Hz torque readings miss short spikes. It used more than the
  5 N·m we thought it did.
- Raise limits in steps, after the previous step ran cleanly.

---

## 4. Two motors at once

The same policy on motors 1 and 2 (not connected to each other), ±90° and back,
repeated 4 times: 50.0 Hz, no late ticks, settling 0.24–0.46 s, final errors
≤ 0.92°, run-to-run differences ≤ 0.2°.

**Timing budget.** Each motor needs 2 exchanges per tick (fresh read +
command). At 3.2 ms each on the serial adapter, 2 motors use 13 of the 20 ms;
12 motors would need ~77 ms, which is far too slow. This is why the quadruped needs
a faster CAN adapter (see step 8).

**Home drift.** The loop took "wherever the shaft is at start-up" as zero.
Friction leaves each run ~0.2° short, so repeated runs crept. Fix (added for the
leg): a fixed `--home` angle.

**Learned**

- Do the timing arithmetic before scaling up. The bus, not the network, is the
  bottleneck.
- Two programs cannot share one serial adapter. Read and move in the same
  program.

---

## 5. The real leg

**Model from measurements.** You gave the link lengths (11.5 cm each), masses
(40 g, 30 g), the hinge layout (pendulum, both joints pitch the same way), the
power-on pose (hanging straight down), knee direction (backward) and stops
(±90°). Later correction: the knee motor's *body* rides on the lower link, since
the upper link bolts to its output. The new `single_leg.xml` uses the
measured RS00 numbers for both joints and the same 10 N·m clamp and delay.

Sanity numbers from the model: 380 g moving mass; worst-case hip gravity torque
0.42 N·m (4% of the cap); knee gravity torque 0.017 N·m (less than the
motor's own friction, so the knee does not droop by itself).

**Training.** `Mjlab-SingleLeg-TrackJoints`: random hip and knee targets within
±69°. 1024 parallel legs, 800 iterations, about 5 minutes. In sim the joints
reach targets in 0.1–0.25 s with ≤ 3% overshoot and hold within 0.4°.

**Sign check (motors off).** You bent the hip, then the knee, backward by hand
while `rs_watch.py` recorded. Both motors counted positive, the same as the sim,
so no sign flip was needed (`--signs 1 1`).

**Home.** After you let go, the knee stayed 6° off straight down (friction is
stronger than the knee's gravity load). So we fixed the zero to the power-on
encoder angles: `--home 5.455 4.530`.

**First powered run** (0.2 rad steps): matched the sim within **0.36° RMS (hip)
and 0.33° (knee)**, same settling time (0.1 s), same overshoot (~1.5–2°).

**Learned**

- Ask for the few numbers that matter (lengths, masses, axes, stops, zero pose)
  and check them with simple physics before training.
- Always verify motor direction with the motors *off*, by hand, before any
  powered run.
- Joints with more friction than gravity load stay wherever they are left. Don't
  trust the start-up pose as zero.

---

## 6. Slower moves, bigger moves, a foot oval

**Slower.** `--speed` (deg/s) moves the *target* gradually toward each goal
instead of jumping. The policy follows a slowly moving target. No retraining is
needed. At 30°/s: top joint speed 40°/s (vs 270°/s for jumps), the leg trails
the target by about 1.5° while moving, holds within 0.2°.

**Bigger.** ±0.6 rad on each joint and ±1.0 rad on the hip at 45°/s: holds
within 0.4° everywhere, 26 °C.

**Foot oval.** `--circle` converts foot positions into joint angles with
inverse kinematics (two-link geometry from the 11.5 cm links) and the tracking
policy follows them. A 3 cm circle was rejected by a safety check: it would
have needed 92° of knee bend, beyond the trained ±69°. An 8 × 3 cm oval
(the shape of a step) fits. Result: the real foot was within **2.6 mm RMS of the
plan, and within 0.6 mm of the simulated foot**.

**Learned**

- Smoothing the command (a target ramp) is the cheapest way to change behaviour
  on hardware without retraining.
- Check every planned trajectory against the trained range *before* it reaches
  the motors.
- The remaining sim-vs-real gap is dry-friction stick-slip where a joint
  reverses direction.

---

## 7. A gait policy driven by the keyboard

**Idea.** Instead of being given target angles, the policy gets only a
**direction command** (+1 forward, −1 back, 0 stop) and a **phase clock**
(cos and sin of where on the oval the foot should be). It must produce the
stepping motion itself. That is how walking policies work.

"Forward" means walking direction: the foot moves backward along the bottom of
the oval (stance, pushing the ground) and forward along the top (swing).

**Task** `Mjlab-SingleLeg-Oval`:

| Piece | What it is |
|---|---|
| Actor observation (9) | joint angles, joint velocities, direction, cos phase, sin phase, last action |
| Critic extra | joint error to the IK target (privileged information that helps learning, not needed when running) |
| Command | direction resampled every 2–5 s (40% back, 20% stop, 40% forward); phase advances 2π per 2 s in the commanded direction, freezes on stop |
| Rewards | coarse joint tracking (σ 0.25 rad) + fine foot tracking (σ 1 cm), small penalties |

Trained 1500 iterations in 6½ minutes; the average foot error fell from 82 mm to
0.6 mm.

**Keyboard program** (`deploy_single_leg_oval.py`): `w` forward, `s` back, `x`
stop, `q` home and off. A `--sim` mode runs a MuJoCo copy of the leg in a viewer
with the oval and a green target dot. The tested tracking policy brings the leg
onto the oval at the start and home at the end, so the gait policy never has to
handle "hanging straight down".

**Results (scripted: forward 6 s, stop 2 s, back 6 s)**

| | Sim | Real leg |
|---|---|---|
| Forward, foot error RMS | 1.7 mm | 1.8 mm |
| Back, foot error RMS | 1.7 mm | 1.7 mm |
| Stopped | 0.6 mm | 0.9 mm |
| Foot speed along the bottom (forward / back) | −8.1 / +8.0 cm/s | −7.9 / +8.0 cm/s |

**Learned**

- A phase clock + command turns "track this angle" into "make this rhythm",
  which is the core idea behind gait policies.
- Giving the critic privileged information is free and helps training; the actor
  must only see what the hardware can measure.
- Hand-over between policies (approach, then gait, then return) keeps each
  policy inside what it was trained on.

---

## 8. The new SocketCAN adapter

The 5-channel USB-C adapter appears as Linux network interfaces (`can0`–`can4`),
not a serial port. After bringing the channels up, a read-only scan found both
leg motors on `can4`. The other channels reported ERROR-PASSIVE (nothing was
acknowledging frames), and their small send queues filled up.

One read exchange now takes **0.59 ms instead of 3.2 ms**. A small SocketCAN
bus class gives your `rs_at.py` functions the four methods they need (`send`,
`wait`, `flush`, `close`), so every motor command is reused unchanged. Any deploy
script takes `--port can4`. Re-running the leg checks and the oval gait over CAN
gave the same results as on the serial adapter.

**What it means for the quadruped:** ~1.2 ms per motor per tick, and with 3
motors on each of 4 channels that is far inside the 20 ms budget.

**Learned**

- A CAN channel with nothing on it fails loudly (ERROR-PASSIVE, full queue).
  Scan per channel before assuming wiring is broken.
- Keep the protocol code separate from the transport, so swapping adapters is a
  small change.

---

## 9. The full dog: from CAD to a MuJoCo model

The CAD export was one STL with every part of the robot in it: 1.5 million
triangles in 320 separate pieces, in millimetres, long axis along +y.
`build_rs_dog_from_stl.py` turns it into a model:

1. Split the mesh into pieces and recognise parts by their size: RS00 motors
   (52×57×57 mm), hip brackets, upper-leg plates (170 mm), lower-leg plates
   (158 mm), body rods, cross plates, motor output discs.
2. Sort the 12 motors by orientation and height: axis along the body = hip roll,
   sideways at hip height = hip pitch, sideways lower down = knee.
3. Read the joint axes from the motor centre lines. The hip roll and hip pitch
   axes meet exactly at each corner.
4. Give every piece to the body it moves with (screws and text go with the
   nearest part), simplify each body's mesh for display (to ~250k triangles in
   total), and write the XML.

| Measurement | Value |
|---|---|
| Hips, front to back / side to side | 405 mm / 150 mm apart |
| Hip axis to knee axis | 113 mm |
| Knee axis to foot tip | 130 mm (rounded foot, radius 16.5 mm) |
| Mass | 5.41 kg: 12 motors 3.72 kg, battery and electronics 1.0 kg, frame and plates the rest |
| Joint limits | Go1's: hip roll ±0.863, hip pitch −0.686 to 4.501, knee −2.818 to −0.888 rad |
| Stance | hip roll 0, hip pitch 0.6, knee −1.2 rad, trunk at 0.20 m |

Joint names follow Go1 (`FL_hip_joint`, `FL_thigh_joint`, `FL_calf_joint`, …)
so mjlab's quadruped tasks work unchanged. Meshes are for looks only; physics
uses simple shapes with known masses (motors 310 g, plates from the bench leg's
measured weights).

**Learned**

- Recognising parts by size makes a one-piece CAD export usable, and the script
  can simply be re-run after a design change.
- Shapes that only exist for contact must be given zero density: MuJoCo
  otherwise fills them as if solid water, and the first build weighed 9 kg
  instead of 5.

---

## 10. First walking policy (round 1, simulation)

Task `Mjlab-Velocity-Flat-RsDog`: mjlab's standard quadruped walking recipe
(rewards for following a speed command, staying upright, posture, foot lift,
no slipping, smooth actions; randomized friction, pushes, centre of mass and
encoder offsets), with the small-dog values from ElectroPup (speeds ±0.6 m/s at
first, 6 cm foot lift). One deliberate change for the real robot: **the policy
does not see the body's velocity**, which onboard sensors can't measure; only
the critic gets it during training.

Training: 4096 dogs in parallel, 3000 iterations, 55 minutes. It stopped falling
after about 100 iterations and never fell in the last 1500, even with pushes.

Steady-command test (8 dogs per command, 8 s, no pushes):

| Command | Actual | Falls | Foot lift | Peak torque hip / thigh / knee [N·m] |
|---|---|---|---|---|
| stand still | still | 0/8 | – | 0.5 / 0.7 / 1.2 |
| forward 0.3 m/s | 0.23 m/s | 0/8 | 0.4 cm | 1.4 / 2.4 / 2.7 |
| forward 0.6 m/s | 0.50 m/s | 0/8 | 0.8 cm | 1.7 / 3.6 / 3.3 |
| forward 1.0 m/s (beyond training) | 0.75 m/s | 0/8 | 1.2 cm | 3.0 / 5.0 / 5.6 |
| backward 0.4 m/s | 0.34 m/s | 0/8 | 0.4 cm | 1.6 / 3.3 / 2.4 |
| sideways 0.3 m/s | 0.22 m/s | 0/8 | 0.6 cm | 1.9 / 1.5 / 2.5 |
| turn 0.6 rad/s | 0.57 rad/s | 0/8 | 0.4 cm | 2.0 / 2.1 / 3.0 |

**Good:** stable in every direction, steers correctly, easy on the motors.
**Not yet good:** it shuffles, lifting its feet only 0.4–1.2 cm instead of 6 cm,
and walks at 75–95% of the commanded speed. Round 2 will reward foot lift more,
give the policy a short memory of past observations (so it can judge its own
speed), and train longer.

---

## 11. Wiring up the real dog: 12 motors on 4 channels

All 12 motors answered a read-only scan, three per CAN channel, one channel per
leg (supply now ~31 V):

| Leg | Channel | Hip roll | Hip pitch | Knee |
|---|---|---|---|---|
| Front left | can3 | 4 | 5 | 6 |
| Front right | can4 | 1 | 2 | 3 |
| Rear left | can2 | 7 | 8 | 9 |
| Rear right | can1 | 10 | 11 | 12 |

**Hand test (motors off).** With the legs straight down (the sim's zero pose),
all 12 encoders were recorded while each joint was moved by hand in a known
direction. Every joint moved alone, which confirmed the ID map, and gave each
motor's direction and home angle (`~/Rubicon/rs_dog_motors.json`, rule:
sim angle = direction × (encoder − home)):

| Leg | Hip roll | Hip pitch | Knee |
|---|---|---|---|
| FL | −1 | −1 | −1 |
| FR | −1 | +1 | +1 |
| RL | +1 | −1 | −1 |
| RR | +1 | +1 | +1 |

The pattern matches the mechanics: hip pitch and knee flip between left and
right (mirrored mounts), hip roll flips between front and rear (the hip roll
motors face opposite ends of the body). That is a good check that every move was
done correctly.

**Stand and hold** (`deploy_rs_dog_stand.py`, no policy, no IMU needed): all 12
motors ramp at 20°/s from straight down into the stance and hold it with the
bench gains (kp 20, kd 1, 10 N·m cap), then fade out gently on `q`. A read-only
check showed every joint within 0–7° of straight down at rest.

**Challenges on the hardware side**

- **Connector orientation on the motors.** Each RS00's power and CAN ports point
  in a fixed direction relative to its mounting face. With 12 motors in three
  orientations (hip roll along the body, hip pitch and knee sideways, mirrored
  left and right, front and rear facing opposite ends), the ports end up facing
  different ways on every joint. Some point into the frame or towards a moving
  link, so the cable has to leave in an awkward direction and can be pinched or
  pulled when the joint moves. Plan the motor rotation about its own axis in CAD
  with the connector exit in mind, not only the bolt pattern.
- **A lot of cable management.** 12 motors means 12 power and 12 CAN
  connections, chained per leg, crossing three moving joints per leg. Every
  cable needs slack for the full joint range (hip pitch up to 258° in the Go1
  limits) without catching on links, the frame or the floor. For now the cables
  keep the dog off the floor, which is why standing was tested in the air.

---

## 12. Driving the simulated dog with the keyboard, and motor torques

`drive_rs_dog_sim.py` runs the walking policy in the MuJoCo viewer and reads
keys from the terminal (the viewer window uses most letters for its own display
toggles): `w`/`s` +/−0.2 m/s, `a`/`d` turn, `x` or space stop, `q` quit. Every
step it records the command, the actual speed and all 12 motor torques, then
writes a CSV, a per-motor summary and a plot
(`logs/rsl_rl/rs_dog_velocity/2026-10-23_02-44-57_flat_round1/drive_demo.*`).

Holding position needs no new policy: a zero speed command is "stand still".

Scripted 31 s drive: forward 0.2 → 0.4 → 0.6 m/s, stop, back 0.2 → 0.4 m/s,
stop, turn left, stop, turn right, stop. Results (the first 0.5 s, when the dog
lands from its spawn height and briefly saturates the motors, left out):

| Motor | Peak [N·m] | RMS [N·m] |
|---|---|---|
| FL hip / thigh / knee | 1.75 / 2.83 / 2.57 | 0.61 / 0.67 / 0.91 |
| FR hip / thigh / knee | 1.63 / 3.25 / 2.05 | 0.56 / 0.93 / 0.70 |
| RL hip / thigh / knee | 1.88 / 2.36 / 2.64 | 0.54 / 0.75 / 1.12 |
| RR hip / thigh / knee | 1.67 / 4.17 / 2.90 | 0.53 / 1.05 / 1.37 |

- **No motor ever exceeded the RS00's 5 N·m rated torque**; the highest peak
  was 4.2 N·m (right-rear thigh, stopping after walking backward). Averages are
  about 1 N·m, so heat should not be a problem.
- Speed follows the command at about 70–90%, with visible stride ripple, and
  the thighs and knees do most of the work when walking; the hips work most
  when turning.

**Learned**

- Torque logs show what the hardware will feel before it feels it; check them
  against the rated torque, not just the peak limit.
- Ignore the spawn transient when judging a policy's torques.

---

## 13. First runs on the real dog

**Exporting the policy.** `export_rs_dog.py` writes the walking policy as ONNX
plus a contract file: 45 inputs (body turn rate 3, gravity direction 3, joint
angles minus the stance 12, joint speeds 12, last action 12, command 3), joint
order FL, FR, RL, RR × (hip roll, hip pitch, knee), and target = 0.175 × output
+ stance angle. The input normalization is inside the ONNX file; ONNX and
PyTorch agree to within 7e-7.

**Air-walk program** (`deploy_rs_dog_air_walk.py`): the legs rise slowly into
the stance, then the policy drives all 12 joints at 50 Hz while you steer with
the keyboard (or a fixed `--script`). There is no IMU yet, so the policy is told
the body is level and still. The four legs talk to their CAN channels in
parallel threads, so a tick takes a few ms. Same safety as before: 10 N·m
clamp, joint ranges, a stop if a joint is more than 35° from its target for
0.5 s, fault and temperature stops, `q` fades out, Ctrl+C goes limp. A `--sim`
mode runs the identical program on a MuJoCo dog held in the air; there the legs
paddle 10–17° in the air instead of striding, because the policy learned to
walk with ground contact.

**Run 1, scripted, held in the air** (`~/Rubicon/dog_air1.csv`): rise, then
forward 4 s, stop, backward 4 s, stop, fade-out. Every joint followed its
target within 2–11°, no motor went above 0.7 N·m, so all 12 directions and
home angles were right.

**Run 2, keyboard, in the air and then on the floor** (`~/Rubicon/dog_air2.csv`):
about 2 minutes of driving. For the first 34 s it was held in the air; then it
was placed on the floor, where it stood and stepped on command, with no IMU.

![Real dog, keyboard driven: commands, hip pitch angles and torques](img/dog_air2.png)

| What was pressed | What the legs did |
|---|---|
| w, forward 0.2 m/s | stepping at about 2 steps/s, hip pitch swinging 4–11° |
| s, backward 0.2 m/s | about 2 steps/s, swinging 6–17° |
| a / d, turn ±0.3 rad/s | stepping, with a different pattern for each side |
| x, stop | quiet within about 0.2 s, holding the stance |

Every command produced a response within a fraction of a second, every joint
stayed within 2–14° of its target, and no safety stop triggered.

**Real floor torques vs the sim at the same commands** (peak hip / thigh / knee,
N·m):

| Situation | Real dog | Sim |
|---|---|---|
| In the air | 0.3 / 0.7 / 0.3 | – |
| Standing on the floor | 1.7 / 2.1 / 2.5 | 1.9 / 4.2* / 2.6 |
| Forward 0.2 m/s | 1.2 / 2.9 / 2.5 | 1.4 / 2.3 / 2.6 |
| Backward 0.2 m/s | 1.4 / 2.3 / 2.6 | 1.2 / 2.5 / 2.1 |
| Turning 0.3 rad/s | 1.9 / 1.7 / 2.7 | 1.8 / 2.8 / 2.9 |

\* while stopping after walking backward, not while standing still.

Average (RMS) torques agree within about 0.1–0.4 N·m per joint group: the sim's
masses, leg geometry and motor model are close to the real dog. On the floor
the knees carry the most load (about 2.5 N·m peaks), and every motor stayed
below the 5 N·m rated torque.

For comparison, the same kind of keyboard drive in the sim:

![Sim dog, keyboard driven: command, speed and motor torques](img/dog_sim_drive.png)

**Caution.** It stood and stepped without an IMU only because the floor was flat
and nothing pushed it. The policy was told "level and still" throughout; if the
dog starts to tip it cannot feel it. Until the IMU is fitted, floor tests stay
short and slow, with a hand near the body and the cables clear.

**Practical issue found:** when the USB-C CAN adapter is unplugged and plugged
back in, Linux registers the five channels again but leaves them switched off,
so the first run failed with "Network is down". The deploy scripts now check
each channel first and print the command that brings them up (or a one-time
udev rule can bring them up automatically).

**Learned**

- Test the full chain in the air before the floor: it shows wrong directions or
  homes without any risk of a fall.
- Logging torque, angle and target for every motor on every tick turns each run
  into a sim-vs-real check.
- The sim matched the real dog's floor torques closely on the first try,
  because the motor model and masses were measured, not guessed.

---

## 14. Key learnings in one place

**Modelling**
1. Measure the actuator. Datasheet-based guesses were off by up to 7×.
2. Validate on data you didn't fit to; aim for sub-degree agreement before
   training anything serious.
3. Sanity-check a new model with hand physics (masses, gravity torque vs
   friction vs cap).
4. Build the robot model from CAD with a script, so design changes are cheap.

**Training**
5. Train with whatever the hardware does to commands: the same clamp, the same
   delay range, the same noise.
6. Short training learns to stand still; real behaviour needs more iterations;
   shaping penalties buy smoothness.
7. Phase clock + command is how a policy learns a rhythm.
8. Only give the policy inputs the real robot can measure; the critic can have
   more.

**Deploying**
9. Check signs with the motors off, by hand. On a mirrored robot, expect half of
   them to be reversed.
10. Use a fixed home angle, not "wherever it started".
11. Observations must be fresh. Stale readings cause oscillation.
12. Ramp up in steps: read-only → gentle → small targets → big → faster.
13. Keep safety checks outside the policy: torque clamp, soft angle stop, fault
    and temperature stops, trajectory range checks.
14. Compare every real run with a sim replay of the same commands. That is how
    you know whether the sim is still telling the truth.

**Hardware and timing**
15. The bus is the bottleneck, not the network. Do the per-tick arithmetic
    before adding motors (one channel per leg fixes it).
16. A policy pushes with its full torque cap against anything in its way. It
    never "gives up". At the foot, 10 N·m on the knee is ~9 kg of force.
17. Motor connector orientation and cable routing are design problems, not
    afterthoughts: plan them in CAD with the full joint ranges in mind.
18. Test a new robot in the air first, with the real policy and the real
    motors: it checks every direction and home safely.
19. A policy that never sees its tilt (no IMU) can stand on flat ground by
    luck, but it cannot catch itself: fit the IMU before trusting it.

---

## 15. Commands and files

**Bring up the CAN adapter** (after every boot or replug; motors need their own
supply on to answer):
```bash
for i in 0 1 2 3 4; do sudo ip link set can$i up type can bitrate 1000000; done
python3 ~/Rubicon/rs_can_watch.py --scan                 # find motors (read-only)
python3 ~/Rubicon/rs_can_watch.py --bus can4 --ids 2 3   # live view (read-only)
```

**Train / evaluate / export the leg policies**
```bash
uv run train Mjlab-SingleLeg-TrackJoints --env.scene.num-envs 1024
uv run train Mjlab-SingleLeg-Oval --env.scene.num-envs 1024 --agent.logger tensorboard
uv run python scripts/tools/eval_single_leg.py --checkpoint <run>/model_799.pt
uv run python scripts/tools/export_single_leg.py --checkpoint <run>/model_799.pt
uv run python scripts/tools/export_single_leg.py --task Mjlab-SingleLeg-Oval \
  --checkpoint <run>/model_1499.pt
```

**Run on the real leg** (W/S keyboard gait):
```bash
uv run python scripts/tools/deploy_single_leg_oval.py --port can4 \
  --policy logs/rsl_rl/single_leg_oval/2026-10-22_22-19-16_oval_gait/single_leg_oval_policy.onnx \
  --track-policy logs/rsl_rl/single_leg/2026-10-22_21-43-07_rs00_leg_10nm/single_leg_policy.onnx \
  --ids 2 3 --home 5.455 4.530
```
Add `--sim` for the MuJoCo viewer instead of the motors.

**The dog**
```bash
# Rebuild the model from the CAD STL
uv run --with trimesh --with fast-simplification --with scipy --with networkx \
  python scripts/tools/build_rs_dog_from_stl.py "~/Downloads/New_legs-final_dog(1).stl"
# Look at it, sliders per joint
uv run python scripts/tools/robot_joint_viewer.py rs_dog --fixed-base
# Train / evaluate walking
uv run train Mjlab-Velocity-Flat-RsDog --env.scene.num-envs 4096 --agent.logger tensorboard
uv run python scripts/tools/eval_rs_dog.py --checkpoint <run>/model_2999.pt
# Drive it in sim with the keyboard, record torques
uv run python scripts/tools/drive_rs_dog_sim.py --checkpoint <run>/model_2999.pt
# Real dog: read-only check, then stand and hold (held in the air)
uv run python scripts/tools/deploy_rs_dog_stand.py --check
uv run python scripts/tools/deploy_rs_dog_stand.py --hold-seconds 10
# Export the walking policy, then air-walk it (sim first, then real)
uv run python scripts/tools/export_rs_dog.py --checkpoint <run>/model_2999.pt
uv run python scripts/tools/deploy_rs_dog_air_walk.py --sim --policy <run>/rs_dog_policy.onnx
uv run python scripts/tools/deploy_rs_dog_air_walk.py --policy <run>/rs_dog_policy.onnx \
  --log ~/Rubicon/dog_air2.csv            # keys: w/s/a/d, x stop, q quit
```

**File map**

| What | Where |
|---|---|
| Motor model | `src/mjlab/asset_zoo/robots/single_actuator/` |
| Leg model | `src/mjlab/asset_zoo/robots/single_leg/` |
| Dog model | `src/mjlab/asset_zoo/robots/rs_dog/` (built by `scripts/tools/build_rs_dog_from_stl.py`) |
| Tasks | `src/mjlab/tasks/single_actuator/`, `src/mjlab/tasks/single_leg/`, `src/mjlab/tasks/velocity/config/rs_dog/` |
| Eval / export / deploy | `scripts/tools/*single_actuator*.py`, `*single_leg*.py`, `*rs_dog*.py` |
| Policies | `logs/rsl_rl/single_actuator/`, `single_leg/`, `single_leg_oval/`, `rs_dog_velocity/` |
| Motor tools and data | `~/Rubicon/` (`rs_at.py` yours; `rs_watch.py`, `rs_can_watch.py`, `rs_dog_record.py`, `rs_sysid_collect.py`; `rs_dog_motors.json`; `sysid_run1/`, `deploy_run1-3/`, `leg_run1/`, `leg_run2_can/`, `dog_hand_test.csv`, `dog_stand1.csv`, `dog_air1.csv`, `dog_air2.csv`) |
| Worked example of one control step | `notes/single_actuator_worked_example.md` |

---

## 16. Next steps

- **Walking round 2 (sim):** more reward for lifting the feet, a short memory of
  past observations, longer training.
- **Walking round 3 (sim):** the real motor limits: 10 N·m clamp, 0–20 ms
  command delay, noise matched to the motors.
- **IMU (most important for safety):** BNO055 on the body, so the policy gets
  its real tilt and turn rate instead of "level and still".
- **Cables:** route and secure all 12 motor cables with slack for the full joint
  ranges, so the dog can stand and walk on the floor.
- **Real dog, step by step:** done so far: stand in the air, policy in the air,
  short standing and stepping on the floor without an IMU. Next: the same with
  the IMU, then slow walking on a tether.
- **Onboard computer:** a Raspberry Pi 5 is the sweet spot for blind walking (a
  Pi Zero 2 W probably works but is tight on CAN timing; a Jetson Orin Nano only
  pays off with cameras).
- **Supply voltage:** the motor model was measured at 24 V; check one motor's
  speed at the dog's ~31 V.
