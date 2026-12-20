"""Run the exported single leg policy on the real hip + knee RS00s.

Same loop as deploy_single_actuator.py (it reuses its RealMotor and bus code),
but one policy drives both joints: 8 observations in, 2 targets out.

Angles follow the sim: 0 = leg hanging straight down at start-up, positive =
swinging backward. If a motor counts the other way, pass its sign with --signs
(e.g. --signs 1 -1 when the knee reads negative while bending backward).

Safety: targets are clipped to the trained range, each sent target stays within
effort_limit / kp of the measured angle (the torque cap), and the motors are
stopped if either joint passes --stop-deg, a reply is lost, a fault is reported
or a motor gets hot.

Usage:
  uv run python scripts/tools/deploy_single_leg.py --dry-run \
    --policy logs/rsl_rl/single_leg/<run>/single_leg_policy.onnx
  uv run --with pyserial python scripts/tools/deploy_single_leg.py \
    --policy .../single_leg_policy.onnx --ids 2 3 --signs 1 1 \
    --targets 0.2:0,0:0.2,0:0 --log real.csv
  # Foot traces an 8 cm x 3 cm oval (hip -0.4 / knee 0.8 centre), 4 s a lap:
  uv run --with pyserial python scripts/tools/deploy_single_leg.py \
    --policy .../single_leg_policy.onnx --circle -0.4:0.8 4:1.5 4 2 --speed 30
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from deploy_single_actuator import FakeMotor, RealMotor, open_bus

# Real leg geometry [m], same as single_leg.xml.
THIGH = 0.115  # hip axis to knee axis
CALF = 0.115  # knee axis to foot tip


def foot_pos(hip: float, knee: float) -> tuple[float, float]:
  """Foot (x forward, z up) relative to the hip axis. 0, 0 = straight down."""
  x = -THIGH * math.sin(hip) - CALF * math.sin(hip + knee)
  z = -THIGH * math.cos(hip) - CALF * math.cos(hip + knee)
  return x, z


def leg_ik(x: float, z: float) -> tuple[float, float]:
  """Hip and knee angles that put the foot at (x, z), knee bent backward (> 0)."""
  d2 = x * x + z * z
  c = (d2 - THIGH**2 - CALF**2) / (2 * THIGH * CALF)
  assert -1.0 <= c <= 1.0, f"foot ({x:.3f}, {z:.3f}) out of reach"
  knee = math.acos(c)
  # Direction from hip to foot, measured from straight down, minus the extra
  # angle the bent knee adds.
  hip = math.atan2(-x, -z) - math.atan2(
    CALF * math.sin(knee), THIGH + CALF * math.cos(knee)
  )
  return hip, knee


def circle_plan(
  center: tuple[float, float],
  radius_cm: tuple[float, float],
  period: float,
  loops: float,
  hold: float,
  dt: float,
) -> np.ndarray:
  """Goals per tick: go to the loop start, loop the foot, return home.

  radius_cm is (forward/back, up/down); unequal radii make an oval, the shape
  of a foot stepping.
  """
  cx, cz = foot_pos(*center)
  rx, rz = radius_cm[0] / 100.0, radius_cm[1] / 100.0
  # Start at the front of the loop and go round: front, up, back, down.
  start = leg_ik(cx + rx, cz)
  t = np.arange(int(loops * period / dt)) * dt
  w = 2 * math.pi * t / period
  ring = [leg_ik(cx + rx * math.cos(a), cz + rz * math.sin(a)) for a in w]
  n_hold = int(hold / dt)
  return np.array([start] * n_hold + ring + [start] * 10 + [(0.0, 0.0)] * n_hold)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--policy", required=True, help="path to the .onnx file")
  parser.add_argument("--dry-run", action="store_true")
  parser.add_argument(
    "--targets",
    default="0.3:0,0:0.3,0.3:0.3,0:0",
    help="comma-separated hip:knee target pairs [rad], each held --hold s",
  )
  parser.add_argument(
    "--circle",
    nargs=4,
    metavar=("HIP:KNEE", "RADIUS_CM", "PERIOD_S", "LOOPS"),
    help="instead of --targets: trace a foot circle around the foot position of "
    "this pose; RADIUS_CM can be RX:RZ for an oval (forward:up)",
  )
  parser.add_argument(
    "--port", default="/dev/ttyUSB0", help="can4 (SocketCAN) or a serial device"
  )
  parser.add_argument("--ids", type=int, nargs=2, default=[2, 3], help="hip knee")
  parser.add_argument(
    "--signs", type=float, nargs=2, default=[1.0, 1.0], help="motor = sign * sim"
  )
  parser.add_argument("--hold", type=float, default=3.0, help="seconds per target")
  parser.add_argument(
    "--home",
    type=float,
    nargs=2,
    help="absolute encoder angles [rad] of hip and knee hanging straight down; "
    "default: wherever the leg is at start-up (friction can leave it a few "
    "degrees off, and repeated runs then drift)",
  )
  parser.add_argument(
    "--speed",
    type=float,
    help="move the target towards each goal at this many deg/s instead of "
    "jumping; the policy follows it, so the leg moves at about this speed",
  )
  parser.add_argument(
    "--stop-deg", type=float, default=83.0, help="stop if a joint passes this"
  )
  parser.add_argument("--rs-at-dir", default=str(Path.home() / "Rubicon"))
  parser.add_argument("--log", help="CSV file for every control step")
  parser.add_argument("--yes", action="store_true", help="skip the safety prompt")
  args = parser.parse_args()

  contract = json.loads(Path(args.policy).with_suffix(".json").read_text())
  dt = 1.0 / contract["control_rate_hz"]
  scale = contract["action"]["action_scale"]
  default = contract["default_joint_pos"]
  gains = contract["pd_gains"]
  lo, hi = contract["trained_target_range_rad"]
  # Torque cap: the MIT frame has no torque limit, so keep each target within
  # effort_limit / kp of the measured angle (same clamp as in training).
  max_offset = gains["effort_limit"] / gains["kp"]
  stop = math.radians(args.stop_deg)
  if args.circle:
    center = tuple(float(v) for v in args.circle[0].split(":"))
    assert len(center) == 2, "circle centre must be hip:knee"
    radii = [float(v) for v in args.circle[1].split(":")]
    rx, rz = (radii[0], radii[-1])
    period, loops = float(args.circle[2]), float(args.circle[3])
    plan = circle_plan((center[0], center[1]), (rx, rz), period, loops, args.hold, dt)
    n_hold = int(args.hold / dt)
    ring = plan[n_hold : n_hold + int(loops * period / dt)]
    fastest = math.degrees(np.abs(np.diff(ring, axis=0)).max() / dt)
    print(f"circle: joints move at up to {fastest:.0f} deg/s")
    if args.speed and fastest > args.speed:
      print(f"[WARN] --speed {args.speed} is slower than that: the circle will flatten")
  else:
    targets = [tuple(float(v) for v in p.split(":")) for p in args.targets.split(",")]
    for pair in targets:
      assert len(pair) == 2, f"target {pair} must be hip:knee"
    plan = np.repeat(np.array(targets), int(args.hold / dt), axis=0)
  out = (plan < lo - 1e-3) | (plan > hi + 1e-3)
  assert not out.any(), f"targets outside trained [{lo}, {hi}]: {plan[out.any(1)][0]}"
  signs = args.signs
  names = contract["joints"]

  sess = ort.InferenceSession(args.policy)
  in_name = sess.get_inputs()[0].name
  bus = None
  motors: list = []
  if args.dry_run:
    motors = [
      FakeMotor(inertia=0.018, effort_limit=gains["effort_limit"]) for _ in args.ids
    ]
    for m in motors:
      m.angle = 0.0
  else:
    if not args.yes:
      print(f"The policy will drive hip {args.ids[0]} / knee {args.ids[1]}")
      print(f"through {len(plan) * dt:.0f} s of targets (signs {signs}).")
      if input("Leg clear, power switch in reach? Type yes: ").strip() != "yes":
        sys.exit("cancelled")
    rs_at, bus = open_bus(args.port, args.rs_at_dir)

  log = open(args.log, "w") if args.log else None
  if log:
    log.write("t,wall,joint,id,target,angle,vel,action,motor_target,sent,torque,temp\n")
  last_action = np.zeros(2, np.float32)
  steps = len(plan)
  print(
    f"torque cap {gains['effort_limit']} N*m -> target at most {max_offset:.3f} rad "
    f"from the measured angle; stop beyond +-{args.stop_deg:.0f} deg"
  )
  head = "".join(
    f" | {n[:4]} {'target':>7} {'angle':>7} {'sent':>7} {'tq':>5} {'C':>4}"
    for n in names
  )
  print(f"{'t[s]':>6}{head}")
  try:
    if bus is not None:
      motors = [RealMotor(rs_at, bus, m) for m in args.ids]
      if args.home:
        for m, home in zip(motors, args.home, strict=True):
          off = math.degrees(m.home - home)
          print(f"motor {m.id}: home set to {home:+.3f} rad (now {off:+.1f} deg)")
          m.home = home
          m.last_cmd = (m.last_cmd[0], 0.0, 0.0)
    ref = None  # Ramped target, with --speed.
    next_tick = t_start = time.perf_counter()
    for i in range(steps):
      goal = plan[i]
      # Fresh readings from both motors first, converted to sim angles.
      raw = [m.read_state() for m in motors]
      angle = np.array([s * a for s, (a, _) in zip(signs, raw, strict=True)])
      vel = np.array([s * v for s, (_, v) in zip(signs, raw, strict=True)])
      if np.abs(angle).max() > stop:
        raise RuntimeError(f"joint angle {np.degrees(angle).round(1)} deg past stop")
      if args.speed:
        # Each tick the target moves at most speed * dt towards the goal, so the
        # policy only ever sees a small error and the leg moves smoothly.
        if ref is None:
          ref = np.clip(angle, lo, hi)
        step = math.radians(args.speed) * dt
        ref = ref + np.clip(goal - ref, -step, step)
        target = ref
      else:
        target = goal
      # Same 8 numbers, same order and units as in training.
      obs = np.concatenate([angle - default, vel, target - angle, last_action])
      action = np.asarray(sess.run(None, {in_name: obs[None].astype(np.float32)})[0])
      action = action[0].astype(np.float32)
      last_action = action
      motor_target = np.clip(action * scale + default, lo, hi)
      sent = angle + np.clip(motor_target - angle, -max_offset, max_offset)
      for s, m, t in zip(signs, motors, sent, strict=True):
        m.command(s * float(t), gains["kp"], gains["kd"])

      wall = time.perf_counter() - t_start
      if log:
        for j, m in enumerate(motors):
          log.write(
            f"{i * dt:.4f},{wall:.4f},{names[j]},{args.ids[j]},{target[j]},"
            f"{angle[j]:.5f},{vel[j]:.5f},{action[j]:.5f},{motor_target[j]:.5f},"
            f"{sent[j]:.5f},{signs[j] * m.torque:.4f},{m.temperature}\n"
          )
      if i % 10 == 0:
        cols = "".join(
          f" | {names[j][:4]} {target[j]:+7.3f} {angle[j]:+7.3f} {sent[j]:+7.3f}"
          f" {signs[j] * m.torque:+5.2f} {m.temperature:4.0f}"
          for j, m in enumerate(motors)
        )
        print(f"{i * dt:6.2f}{cols}")
      if bus is None:
        for m in motors:
          m.advance(dt)
      else:
        # Hold a steady 50 Hz; a late tick restarts the schedule.
        next_tick += dt
        sleep = next_tick - time.perf_counter()
        if sleep > 0:
          time.sleep(sleep)
        else:
          if sleep < -0.5 * dt:
            print(f"[WARN] tick {-sleep * 1000:.1f} ms late")
          next_tick = time.perf_counter()
  except RuntimeError as exc:
    print("error:", exc)
  finally:
    for m in motors:
      m.stop()
    if bus is not None:
      # Also stop any motor that was enabled before an error cut the list short.
      rs_at.shutdown(bus, args.ids)
      bus.close()
    if log:
      log.close()
    print("motors stopped")


if __name__ == "__main__":
  main()
