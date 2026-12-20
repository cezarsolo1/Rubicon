"""Stand the real RS00 dog up and hold the crouched stance (no policy, no IMU).

Each of the 12 RS00s holds a joint angle with its own PD loop (MIT mode, the
kp / kd used on the bench). The targets ramp slowly from wherever the legs are
to the stance from the sim (hip roll 0, hip pitch 0.6, knee -1.2 rad), then
hold. Keys (in this terminal, no Enter needed):
  q   gentle stop: the gains fade to zero over --fade s (on the floor the dog
      sits down slowly), then all motors are disabled
  Ctrl+C  disable all motors immediately (the legs go limp)

Motor ids, CAN channels, directions and home angles come from the hand test
(software/control/motors/rs_dog_motors.json): sim angle = sign * (encoder - home).

Safety: each target stays within effort_limit / kp of the measured angle
(torque cap), and everything stops if a joint is more than --max-error from its
target for 0.5 s, a motor faults, gets hot or stops replying.

Usage (start with the dog held in the air, legs hanging straight down):
  python software/control/deploy/deploy_rs_dog_stand.py --check   # read only
  python software/control/deploy/deploy_rs_dog_stand.py
"""

from __future__ import annotations

import argparse
import json
import math
import select
import sys
import termios
import time
import tty
from pathlib import Path

import numpy as np
from deploy_single_actuator import RealMotor, open_bus

# Crouched stance, same as INIT_STATE in rs_dog_constants.py (sim angles, rad).
STANCE = {"hip": 0.0, "thigh": 0.6, "calf": -1.2}
LEGS = ("FL", "FR", "RL", "RR")
JOINTS = ("hip", "thigh", "calf")
KP, KD = 20.0, 1.0  # Same gains as the bench motor and the sim.
TORQUE_CAP = 10.0  # [N*m], kept by limiting target - angle to TORQUE_CAP / KP.


def wrap(a: float) -> float:
  return math.atan2(math.sin(a), math.cos(a))


class Joint:
  """One RS00, in sim angles. The motor's own frame is never wrapped: targets
  are sent relative to the encoder reading at start-up."""

  def __init__(self, rs_at, bus, leg, joint, motor_id, sign, home):
    self.name = f"{leg}_{joint}"
    self.motor = RealMotor(rs_at, bus, motor_id)  # Enables it, zero gains.
    self.sign = sign
    # Start-up encoder reading minus the straight-down reading.
    self.offset = wrap(self.motor.home - home)

  def angle(self) -> float:
    rel = self.motor.fb["pos"] - self.motor.home
    return self.sign * (rel + self.offset)

  def command(self, target: float, kp: float, kd: float) -> None:
    self.motor.command(self.sign * target - self.offset, kp, kd)


def locate_legs(cfg: dict, rs_at_dir: str):
  """Open the CAN channels and find which one each leg is on, by motor ID.

  Linux numbers a multi-channel USB adapter's channels in the order they show
  up, which can change after a replug, so the bus names in the map are only a
  first guess. Updates cfg["legs"][leg]["bus"] in place; returns (rs_at, buses).
  """
  names = sorted(
    p.name
    for p in Path("/sys/class/net").iterdir()
    if p.name.startswith("can") and int((p / "flags").read_text(), 16) & 1
  )
  if not names:
    raise RuntimeError(
      "no CAN channel is up. Bring them up:\n"
      "  for i in 0 1 2 3 4; do sudo ip link set can$i up type can "
      "bitrate 1000000; done"
    )
  rs_at = None
  opened = {}
  for name in names:
    rs_at, opened[name] = open_bus(name, rs_at_dir)
  assert rs_at is not None
  for leg in LEGS:
    m = cfg["legs"][leg]
    order = [m["bus"]] + [n for n in names if n != m["bus"]]
    found = None
    for name in order:
      if name not in opened:
        continue
      try:
        pos = rs_at.read_param(opened[name], m["hip"], rs_at.P_MECH_POS)
      except RuntimeError:
        continue  # Nothing on this channel acknowledges frames.
      if pos is not None:
        found = name
        break
    if found is None:
      raise RuntimeError(f"{leg} leg (motor {m['hip']}) not found on {names}")
    if found != m["bus"]:
      print(f"{leg} leg is on {found} now (map said {m['bus']})")
      m["bus"] = found
  used = {cfg["legs"][leg]["bus"] for leg in LEGS}
  for name in list(opened):
    if name not in used:
      opened.pop(name).close()
  return rs_at, opened


def read_only_check(rs_at, buses, cfg) -> None:
  print(f"{'joint':>9} {'id':>3} {'encoder':>8} {'sim angle':>10}")
  for leg in LEGS:
    m = cfg["legs"][leg]
    for joint in JOINTS:
      pos = rs_at.read_param(buses[m["bus"]], m[joint], rs_at.P_MECH_POS)
      if pos is None:
        print(f"{leg}_{joint:>5} {m[joint]:3d}   no reply")
        continue
      sim = cfg["signs"][leg][joint] * wrap(pos - cfg["home_rad"][leg][joint])
      print(f"{leg}_{joint:>5} {m[joint]:3d} {pos:+8.3f} {math.degrees(sim):+9.1f} deg")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
    "--map", default=str(Path(__file__).resolve().parents[1] / "motors" / "rs_dog_motors.json")
  )
  parser.add_argument("--rs-at-dir", default=str(Path(__file__).resolve().parents[1] / "motors"))
  parser.add_argument("--check", action="store_true", help="read only, then exit")
  parser.add_argument("--speed", type=float, default=20.0, help="ramp deg/s")
  parser.add_argument("--fade", type=float, default=3.0, help="gain fade-out s")
  parser.add_argument("--max-error", type=float, default=35.0, help="deg")
  parser.add_argument(
    "--hold-seconds", type=float, help="fade out by itself after holding this long"
  )
  parser.add_argument("--log", help="CSV file for every control step")
  parser.add_argument("--yes", action="store_true", help="skip the safety prompt")
  args = parser.parse_args()

  cfg = json.loads(Path(args.map).read_text())
  assert cfg.get("signs") and cfg.get("home_rad"), "run the hand test first"
  rs_at, buses = locate_legs(cfg, args.rs_at_dir)
  if args.check:
    read_only_check(rs_at, buses, cfg)
    return
  if not args.yes:
    print("All 12 motors will enable and move the legs into the stance.")
    if input("Dog held in the air, power switch in reach? Type yes: ") != "yes":
      sys.exit("cancelled")

  dt = 1.0 / 50.0
  step = math.radians(args.speed) * dt
  max_off = TORQUE_CAP / KP
  max_err = math.radians(args.max_error)
  ids = [cfg["legs"][leg][j] for leg in LEGS for j in JOINTS]
  joints: list[Joint] = []
  log = open(args.log, "w") if args.log else None
  if log:
    names = [f"{leg}_{j}" for leg in LEGS for j in JOINTS]
    log.write(
      "t,phase,kp,"
      + ",".join(f"{n}_angle,{n}_target,{n}_tq,{n}_temp" for n in names)
      + "\n"
    )
  fd = sys.stdin.fileno()
  old_tty = termios.tcgetattr(fd) if sys.stdin.isatty() else None
  try:
    for leg in LEGS:
      m = cfg["legs"][leg]
      for j in JOINTS:
        joints.append(
          Joint(
            rs_at,
            buses[m["bus"]],
            leg,
            j,
            m[j],
            cfg["signs"][leg][j],
            cfg["home_rad"][leg][j],
          )
        )
    goal = np.array([STANCE[j] for _ in LEGS for j in JOINTS])
    ref = np.array([jt.angle() for jt in joints])  # Ramp starts where legs are.
    print("start (deg):", np.degrees(ref).round(1).tolist())
    if old_tty is not None:
      tty.setcbreak(fd)
    phase, kp, kd, fade_t, bad_t, hold_t = "rise", KP, KD, 0.0, 0.0, 0.0
    t0 = next_tick = time.perf_counter()
    i = 0
    while True:
      if old_tty is not None and select.select([sys.stdin], [], [], 0)[0]:
        if sys.stdin.read(1).lower() == "q" and phase != "fade":
          print("\n-> fading out")
          phase = "fade"
      angle = np.array([jt.angle() for jt in joints])
      if phase == "rise":
        ref = ref + np.clip(goal - ref, -step, step)
        if np.allclose(ref, goal):
          phase = "hold"
          print("\nin stance: holding (q = gentle stop)")
      elif phase == "hold":
        hold_t += dt
        if args.hold_seconds is not None and hold_t >= args.hold_seconds:
          print("\n-> hold time over, fading out")
          phase = "fade"
      elif phase == "fade":
        fade_t += dt
        scale = max(0.0, 1.0 - fade_t / args.fade)
        kp, kd = KP * scale, KD * scale
        if scale == 0.0:
          break
      # Snag / wrong direction check.
      err = np.abs(ref - angle)
      bad_t = bad_t + dt if err.max() > max_err and phase != "fade" else 0.0
      if bad_t > 0.5:
        worst = joints[int(err.argmax())].name
        raise RuntimeError(
          f"{worst} is {math.degrees(err.max()):.0f} deg from its target"
        )
      sent = angle + np.clip(ref - angle, -max_off, max_off)
      for jt, t in zip(joints, sent, strict=True):
        jt.command(float(t), kp, kd)
      tq = [jt.sign * jt.motor.torque for jt in joints]
      temps = [jt.motor.temperature for jt in joints]
      if log:
        cols = ",".join(
          f"{a:.4f},{r:.4f},{q:.3f},{c}"
          for a, r, q, c in zip(angle, ref, tq, temps, strict=True)
        )
        log.write(f"{i * dt:.3f},{phase},{kp:.2f},{cols}\n")
      if i % 25 == 0:
        legs = " | ".join(
          f"{leg} "
          + " ".join(f"{math.degrees(a):+5.0f}" for a in angle[k * 3 : k * 3 + 3])
          for k, leg in enumerate(LEGS)
        )
        print(
          f"\r{i * dt:5.1f}s {phase:5s} {legs} | max tq {max(map(abs, tq)):4.1f} "
          f"N*m | max {max(temps):.0f} C   ",
          end="",
          flush=True,
        )
      next_tick += dt
      sleep = next_tick - time.perf_counter()
      if sleep > 0:
        time.sleep(sleep)
      else:
        next_tick = time.perf_counter()
      i += 1
    print(f"\nfaded out after {time.perf_counter() - t0:.1f} s")
  except RuntimeError as exc:
    print("\nerror:", exc)
  finally:
    if old_tty is not None:
      termios.tcsetattr(fd, termios.TCSADRAIN, old_tty)
    for jt in joints:
      jt.motor.stop()
    for name, bus in buses.items():
      legs_here = [leg for leg in LEGS if cfg["legs"][leg]["bus"] == name]
      rs_at.shutdown(bus, [cfg["legs"][leg][j] for leg in legs_here for j in JOINTS])
      bus.close()
    if log:
      log.close()
    print(f"motors {ids} stopped")


if __name__ == "__main__":
  main()
