"""Run the dog's walking policy with the robot held in the air ("air walking").

Tests the whole real chain (policy in, 12 motor commands out at 50 Hz, every
joint's direction) without any risk of falling. There is no IMU yet, so the
policy is told the body is level and still (true while it is held still).

  1. rise: the legs ramp slowly from wherever they are into the stance
  2. walk: the policy drives all 12 joints; you steer with the keyboard
  3. q:    the gains fade out over --fade s and the motors are disabled

Keys (in this terminal, no Enter needed):
  w / s   +/- 0.2 m/s forward      a / d   turn left / right (0.3 rad/s steps)
  x or space   stop (stand still)  q       fade out and quit
  Ctrl+C       disable all motors immediately (the legs go limp)

--sim runs the same program on a MuJoCo copy of the dog, held in the air, in a
viewer window: the same policy, observations, clamp and keys.

Safety (real robot): each target stays within effort_limit / kp of the
measured angle (10 N*m torque cap) and inside the joint range; everything
stops if a joint is more than --max-error from its target for 0.5 s, a motor
faults, gets hot or stops replying. One worker per CAN channel: legs on separate
channels run in parallel (a few ms per tick), legs behind a hub take turns (~13 ms).

Usage:
  python control/deploy/deploy_rs_dog_air_walk.py --sim \
    --policy control/policy/round1/rs_dog_policy.onnx
  python control/deploy/deploy_rs_dog_air_walk.py \
    --policy control/policy/round1/rs_dog_policy.onnx --log air1.csv
  add --script w4,w4,x3,s4,a4,x3 to drive without the keyboard
"""

from __future__ import annotations

import argparse
import json
import math
import select
import sys
import termios
import threading
import time
import tty
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
from deploy_rs_dog_stand import JOINTS, LEGS, Joint, locate_legs

DOG_XML = (
  Path(__file__).resolve().parents[2] / "hardware/rs_dog_sim/rs_dog.xml"
)


class Keyboard:
  """The speed command, changed by keys from the terminal or a script."""

  def __init__(self):
    self.cmd = np.zeros(3)
    self.quit = False

  def press(self, key: str) -> None:
    if key == "w":
      self.cmd[0] = min(self.cmd[0] + 0.2, 0.8)
    elif key == "s":
      self.cmd[0] = max(self.cmd[0] - 0.2, -0.6)
    elif key == "a":
      self.cmd[2] = min(self.cmd[2] + 0.3, 0.9)
    elif key == "d":
      self.cmd[2] = max(self.cmd[2] - 0.3, -0.9)
    elif key in ("x", " "):
      self.cmd[:] = 0.0
    elif key == "q":
      self.quit = True
      return
    else:
      return
    print(f"\n-> forward {self.cmd[0]:+.1f} m/s, turn {self.cmd[2]:+.1f} rad/s")

  def poll_terminal(self) -> None:
    if select.select([sys.stdin], [], [], 0)[0]:
      self.press(sys.stdin.read(1).lower())

  def run_script(self, script: str, start: threading.Event) -> None:
    start.wait()
    for item in script.split(","):
      self.press(item[0])
      time.sleep(float(item[1:]))
    self.quit = True


class SimDog:
  """MuJoCo copy of the dog with the trunk fixed in the air. RS00 PD law with
  its torque-speed limit, 5 ms physics steps."""

  def __init__(self, joints: list[str], viewer: bool):
    import mujoco  # noqa: PLC0415  (only the sim needs it)

    self.mujoco = mujoco
    spec = mujoco.MjSpec.from_file(str(DOG_XML))
    for j in list(spec.joints):
      if j.type == mujoco.mjtJoint.mjJNT_FREE:
        spec.delete(j)
    spec.body("trunk").pos = np.array([0.0, 0.0, 0.5])
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1])
    spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1])
    self.m = spec.compile()
    self.m.opt.timestep = 0.005
    # Same values as the RS00 model in training (armature, friction).
    self.m.dof_armature[:] = 0.018
    self.m.dof_frictionloss[:] = 0.15
    self.d = mujoco.MjData(self.m)
    self.qadr = [self.m.joint(n).qposadr[0] for n in joints]
    self.dadr = [self.m.joint(n).dofadr[0] for n in joints]
    self.target = np.zeros(len(joints))
    self.kp = self.kd = 0.0
    self.torque = np.zeros(len(joints))
    self.viewer = None
    if viewer:
      import mujoco.viewer  # noqa: PLC0415

      self.viewer = mujoco.viewer.launch_passive(self.m, self.d)

  def read(self) -> tuple[np.ndarray, np.ndarray]:
    return self.d.qpos[self.qadr].copy(), self.d.qvel[self.dadr].copy()

  def command(self, sent: np.ndarray, kp: float, kd: float) -> None:
    self.target, self.kp, self.kd = sent.copy(), kp, kd

  def advance(self, dt: float) -> None:
    for _ in range(round(dt / self.m.opt.timestep)):
      q, qd = self.d.qpos[self.qadr], self.d.qvel[self.dadr]
      tau = self.kp * (self.target - q) - self.kd * qd
      hi = np.clip(14.0 * (1.0 - qd / 33.0), 0.0, 14.0)
      lo = np.clip(14.0 * (-1.0 - qd / 33.0), -14.0, 0.0)
      self.torque = np.clip(tau, lo, hi)
      self.d.qfrc_applied[:] = 0.0
      self.d.qfrc_applied[self.dadr] = self.torque
      self.mujoco.mj_step(self.m, self.d)
    if self.viewer is not None:
      self.viewer.sync()

  def running(self) -> bool:
    return self.viewer is None or self.viewer.is_running()

  def temperatures(self) -> list[float]:
    return [float("nan")] * len(self.qadr)

  def stop(self) -> None:
    self.kp = self.kd = 0.0
    if self.viewer is not None:
      self.viewer.close()


class RealDog:
  """The 12 RS00s, one CAN channel per leg, legs handled in parallel."""

  def __init__(self, joints: list[str], cfg: dict, rs_at_dir: str):
    self.cfg = cfg
    # Finds each leg's channel by motor ID (the order can change on replug).
    self.rs_at, self.buses = locate_legs(cfg, rs_at_dir)
    rs_at = self.rs_at
    by_name: dict[str, Joint] = {}
    self.legs: list[list[Joint]] = []
    for leg in LEGS:
      m = cfg["legs"][leg]
      group = []
      for j in JOINTS:
        jt = Joint(
          rs_at,
          self.buses[m["bus"]],
          leg,
          j,
          m[j],
          cfg["signs"][leg][j],
          cfg["home_rad"][leg][j],
        )
        by_name[f"{leg}_{'calf' if j == 'calf' else j}_joint"] = jt
        group.append(jt)
      self.legs.append(group)
    # Policy joint order (from the contract) -> Joint objects.
    self.order = [by_name[n] for n in joints]
    # One worker per CAN channel, not per leg: legs that share a channel (e.g.
    # behind a hub) must take turns, or one thread's wait() would discard the
    # replies another thread is waiting for.
    by_bus: dict[str, list[Joint]] = {}
    for leg, group in zip(LEGS, self.legs, strict=True):
      by_bus.setdefault(cfg["legs"][leg]["bus"], []).extend(group)
    self.legs = list(by_bus.values())
    self.pool = ThreadPoolExecutor(max_workers=len(self.legs))
    self.kp = self.kd = 0.0
    self.sent = np.array([jt.angle() for jt in self.order])

  def _read_leg(self, group: list[Joint]) -> None:
    for jt in group:
      jt.motor.read_state()  # Re-sends the last command: a fresh reply.

  def read(self) -> tuple[np.ndarray, np.ndarray]:
    list(self.pool.map(self._read_leg, self.legs))
    angle = np.array([jt.angle() for jt in self.order])
    vel = np.array([jt.sign * jt.motor.fb["vel"] for jt in self.order])
    return angle, vel

  def _command_leg(self, items: list[tuple[Joint, float]]) -> None:
    for jt, t in items:
      jt.command(t, self.kp, self.kd)

  def command(self, sent: np.ndarray, kp: float, kd: float) -> None:
    self.kp, self.kd = kp, kd
    target = dict(zip(map(id, self.order), sent, strict=True))
    work = [[(jt, float(target[id(jt)])) for jt in g] for g in self.legs]
    list(self.pool.map(self._command_leg, work))

  @property
  def torque(self) -> np.ndarray:
    return np.array([jt.sign * jt.motor.torque for jt in self.order])

  def temperatures(self) -> list[float]:
    return [jt.motor.temperature for jt in self.order]

  def advance(self, dt: float) -> None:
    pass

  def running(self) -> bool:
    return True

  def stop(self) -> None:
    for g in self.legs:
      for jt in g:
        jt.motor.stop()
    for name, bus in self.buses.items():
      legs_here = [leg for leg in LEGS if self.cfg["legs"][leg]["bus"] == name]
      self.rs_at.shutdown(
        bus, [self.cfg["legs"][leg][j] for leg in legs_here for j in JOINTS]
      )
      bus.close()
    self.pool.shutdown()


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--policy", required=True, help="rs_dog_policy.onnx")
  parser.add_argument("--sim", action="store_true", help="MuJoCo copy, held up")
  parser.add_argument("--no-viewer", action="store_true")
  parser.add_argument(
    "--map", default=str(Path(__file__).resolve().parents[1] / "motors" / "rs_dog_motors.json")
  )
  parser.add_argument("--rs-at-dir", default=str(Path(__file__).resolve().parents[1] / "motors"))
  parser.add_argument("--speed", type=float, default=20.0, help="rise deg/s")
  parser.add_argument("--fade", type=float, default=3.0, help="fade-out s")
  parser.add_argument("--max-error", type=float, default=35.0, help="deg")
  parser.add_argument("--script", help="e.g. w4,w4,x3,s4,a4,x3")
  parser.add_argument("--log", help="CSV file for every control step")
  parser.add_argument("--yes", action="store_true", help="skip the safety prompt")
  args = parser.parse_args()

  contract = json.loads(Path(args.policy).with_suffix(".json").read_text())
  joints = contract["joints"]
  n = len(joints)
  dt = 1.0 / contract["control_rate_hz"]
  scale = np.array(contract["action"]["action_scale"])
  offset = np.array(contract["action"]["action_offset"])
  default = np.array(contract["default_joint_pos"])
  ranges = np.array(contract["joint_range_rad"])
  kp, kd = contract["pd_gains"]["kp"], contract["pd_gains"]["kd"]
  max_off = contract["pd_gains"]["effort_limit"] / kp
  names = [o["name"] for o in contract["observation"]]
  assert names == [
    "base_ang_vel",
    "projected_gravity",
    "joint_pos",
    "joint_vel",
    "actions",
    "command",
  ], names
  sess = ort.InferenceSession(args.policy)
  in_name = sess.get_inputs()[0].name

  if not args.sim and not args.yes:
    print("All 12 motors will enable; the policy will move the legs.")
    if input("Dog held in the air, feet free, switch in reach? Type yes: ") != "yes":
      sys.exit("cancelled")

  keys = Keyboard()
  start = threading.Event()
  if args.script:
    threading.Thread(
      target=keys.run_script, args=(args.script, start), daemon=True
    ).start()
  fd = sys.stdin.fileno()
  old_tty = termios.tcgetattr(fd) if sys.stdin.isatty() and not args.script else None
  if args.log and Path(args.log).exists():
    # Never overwrite an earlier run: add the time to the new file's name.
    stem = Path(args.log).with_suffix("")
    args.log = f"{stem}_{time.strftime('%Y%m%d-%H%M%S')}.csv"
    print(f"{Path(args.log).name}: earlier log kept, writing to a new file")
  log = open(args.log, "w") if args.log else None
  if log:
    log.write(
      "t,phase,kp,cmd_vx,cmd_vy,cmd_yaw,"
      + ",".join(f"{j}_angle,{j}_target,{j}_tq,{j}_temp" for j in joints)
      + "\n"
    )
  dog: SimDog | RealDog | None = None
  try:
    if args.sim:
      dog = SimDog(joints, viewer=not args.no_viewer)
    else:
      cfg = json.loads(Path(args.map).read_text())
      dog = RealDog(joints, cfg, args.rs_at_dir)
    if old_tty is not None:
      tty.setcbreak(fd)
    angle, _ = dog.read()
    ref = angle.copy()  # The rise ramps from where the legs are.
    step = math.radians(args.speed) * dt
    max_err = math.radians(args.max_error)
    last_action = np.zeros(n, np.float32)
    phase, gain, fade_t, bad_t = "rise", 1.0, 0.0, 0.0
    late, worst_tick = 0, 0.0
    print("rising into the stance... keys: w/s speed, a/d turn, x stop, q quit")
    t0 = next_tick = time.perf_counter()
    i = 0
    while dog.running():
      tick_start = time.perf_counter()
      if old_tty is not None:
        keys.poll_terminal()
      if keys.quit and phase != "fade":
        print("\n-> fading out")
        phase = "fade"
      angle, vel = dog.read()
      if phase == "rise":
        ref = ref + np.clip(default - ref, -step, step)
        target = ref
        if np.allclose(ref, default) and np.abs(angle - default).max() < 0.05:
          phase = "walk"
          start.set()
          print("\nin stance: policy in control (stopped). Steer with w/s/a/d.")
      elif phase == "walk":
        obs = np.concatenate(
          [
            np.zeros(3),  # No IMU: body still...
            [0.0, 0.0, -1.0],  # ...and level.
            angle - default,
            vel,
            last_action,
            keys.cmd,
          ]
        ).astype(np.float32)
        action = np.asarray(sess.run(None, {in_name: obs[None]})[0])[0]
        last_action = action.astype(np.float32)
        target = action * scale + offset
      else:  # fade: hold the last target while the gains go to zero
        fade_t += dt
        gain = max(0.0, 1.0 - fade_t / args.fade)
        if gain == 0.0:
          break
      target = (
        np.clip(target, ranges[:, 0], ranges[:, 1]) if phase == "walk" else target
      )
      err = np.abs(target - angle)
      bad_t = bad_t + dt if err.max() > max_err and phase != "fade" else 0.0
      if bad_t > 0.5:
        raise RuntimeError(
          f"{joints[int(err.argmax())]} is {math.degrees(err.max()):.0f} deg "
          "from its target"
        )
      sent = angle + np.clip(target - angle, -max_off, max_off)
      dog.command(sent, kp * gain, kd * gain)
      tq = dog.torque
      if log:
        cols = ",".join(
          f"{a:.4f},{t:.4f},{q:.3f},{c:.0f}"
          for a, t, q, c in zip(angle, target, tq, dog.temperatures(), strict=True)
        )
        c = keys.cmd
        log.write(f"{i * dt:.3f},{phase},{kp * gain:.2f},{c[0]},{c[1]},{c[2]},{cols}\n")
      if i % 25 == 0:
        g = np.abs(tq).reshape(4, 3).max(0)
        temps = dog.temperatures()
        print(
          f"\r{i * dt:6.1f}s {phase:4s} cmd {keys.cmd[0]:+.1f} m/s {keys.cmd[2]:+.1f}"
          f" rad/s | max tq hip {g[0]:4.1f} thigh {g[1]:4.1f} knee {g[2]:4.1f} N*m"
          f" | {max(temps):.0f} C | tick {worst_tick * 1000:4.1f} ms   ",
          end="",
          flush=True,
        )
        worst_tick = 0.0
      dog.advance(dt)
      worst_tick = max(worst_tick, time.perf_counter() - tick_start)
      next_tick += dt
      sleep = next_tick - time.perf_counter()
      if sleep > 0:
        time.sleep(sleep)
      else:
        late += 1
        next_tick = time.perf_counter()
      i += 1
    elapsed = time.perf_counter() - t0
    print(f"\ndone: {i} ticks in {elapsed:.1f} s ({i / elapsed:.1f} Hz), {late} late")
  except RuntimeError as exc:
    print("\nerror:", exc)
  finally:
    if old_tty is not None:
      termios.tcsetattr(fd, termios.TCSADRAIN, old_tty)
    if dog is not None:
      dog.stop()
    if log:
      log.close()
    print("motors stopped" if not args.sim else "sim closed")


if __name__ == "__main__":
  main()
