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
  python software/control/deploy/deploy_rs_dog_air_walk.py --sim \
    --policy software/control/policy/round1/rs_dog_policy.onnx
  python software/control/deploy/deploy_rs_dog_air_walk.py \
    --policy software/control/policy/round1/rs_dog_policy.onnx --log air1.csv
  add --script w4,w4,x3,s4,a4,x3 to drive without the keyboard
  add --intro w3,x2 to walk a scripted bit first, then hand over the keyboard
  (any key pressed during the intro takes over at once)
  add --web to drive from a phone instead (see "Phone remote" below)

Phone remote (--web [PORT], default 8080): the phone opens http://<jetson-ip>:8080
on the same Wi-Fi (the address is printed at start). The motors start passive
(no torque); the phone's STAND rises into the stance and holds it, WALK hands
over to the policy and the joystick steers, STAND again ramps back to the
stance, SIT fades the gains out and returns to passive, E-STOP goes passive at
once from any state. The speed drops to 0 if the driving phone is silent for
0.3 s. In the terminal, q still fades out and quits, Ctrl+C still goes limp.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import select
import signal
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
from web_remote import Remote, local_ips, start_server

DOG_XML = (
  Path(__file__).resolve().parents[2] / "software/sim/models/rs_dog/rs_dog.xml"
)


class ObsHistory:
  """Builds the policy input from the current observation terms.

  With history h (from the contract), each term's last h values are stacked
  oldest first, then the next term: the layout mjlab trains with. On the first
  step every slot holds that step's value (mjlab backfills the same way).
  h = 1 is a plain concatenation (round 1).
  """

  def __init__(self, history: int):
    self.history = history
    self.slots: list[list[np.ndarray]] | None = None

  def reset(self) -> None:
    self.slots = None

  def push(self, terms: list[np.ndarray]) -> np.ndarray:
    # Always copy: a caller may update its array in place next step (the
    # keyboard command does), which would rewrite the stored history.
    terms = [np.array(t, np.float32) for t in terms]
    if self.slots is None:
      self.slots = [[t] * self.history for t in terms]
    else:
      self.slots = [s[1:] + [t] for s, t in zip(self.slots, terms, strict=True)]
    return np.concatenate([np.concatenate(s) for s in self.slots])


class Keyboard:
  """The speed command, changed by keys from the terminal or a script."""

  def __init__(self):
    self.cmd = np.zeros(3)
    self.quit = False
    self.user_took_over = False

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

  def poll_terminal(self, walking: bool = True) -> None:
    if select.select([sys.stdin], [], [], 0)[0]:
      key = sys.stdin.read(1).lower()
      if not walking:
        # Before the policy runs, only q counts: a speed set now would make
        # the dog start walking the moment it takes over.
        if key == "q":
          self.press(key)
        else:
          print("\n(still rising: steering starts once the policy is in control)")
        return
      self.user_took_over = True
      self.press(key)

  def run_script(self, script: str, start: threading.Event, then_quit: bool = True) -> None:
    start.wait()
    for item in script.split(","):
      if self.user_took_over:
        return
      self.press(item[0])
      time.sleep(float(item[1:]))
    if then_quit:
      self.quit = True
    elif not self.user_took_over:
      self.cmd[:] = 0.0
      print("\nintro done: you have control (w/s/a/d, x stop, q quit)")


class SimDog:
  """MuJoCo copy of the dog. RS00 PD law with its torque-speed limit, 5 ms
  physics steps. Held in the air (trunk fixed), or with floor=True free on a
  floor, where the simulated IMU feeds the policy."""

  def __init__(self, joints: list[str], viewer: bool, floor: bool = False):
    import mujoco  # noqa: PLC0415  (only the sim needs it)

    self.mujoco = mujoco
    self.floor = floor
    spec = mujoco.MjSpec.from_file(str(DOG_XML))
    if not floor:
      for j in list(spec.joints):
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
          spec.delete(j)
      spec.body("trunk").pos = np.array([0.0, 0.0, 0.5])
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.1])
    spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1])
    self.m = spec.compile()
    self.m.opt.timestep = 0.005
    # Same values as the RS00 model in training (armature, friction).
    self.m.dof_armature[:] = 0.018
    self.m.dof_frictionloss[:] = 0.15
    self.d = mujoco.MjData(self.m)
    self.qadr = [self.m.joint(n).qposadr[0] for n in joints]
    self.dadr = [self.m.joint(n).dofadr[0] for n in joints]
    self.trunk = self.m.body("trunk").id
    if floor:
      # Start lying on the floor, legs folded, as after a SIT.
      fold = {"hip": 0.0, "thigh": 1.4, "calf": -2.6}
      for n, a in zip(joints, self.qadr, strict=True):
        self.d.qpos[a] = next(v for k, v in fold.items() if f"_{k}_" in n)
      mujoco.mj_forward(self.m, self.d)
      feet = [self.d.site(f).xpos[2] for f in ("FL", "FR", "RL", "RR")]
      lowest = min(min(feet) - 0.0165, self.d.xpos[self.trunk][2] - 0.03)
      self.d.qpos[2] -= lowest - 0.002
      mujoco.mj_forward(self.m, self.d)
    self.target = np.zeros(len(joints))
    self.kp = self.kd = 0.0
    self.torque = np.zeros(len(joints))
    self.viewer = None
    if (
      viewer
      and sys.platform.startswith("linux")
      and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    ):
      print("no screen (DISPLAY not set, e.g. over SSH): running without the viewer")
      viewer = False
    if viewer:
      import mujoco.viewer  # noqa: PLC0415

      self.viewer = mujoco.viewer.launch_passive(self.m, self.d)
      if floor:
        with self.viewer.lock():
          self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
          self.viewer.cam.trackbodyid = self.trunk
          self.viewer.cam.distance = 1.5
          self.viewer.cam.elevation = -20
          self.viewer.cam.azimuth = 135

  def imu(self) -> tuple[np.ndarray, np.ndarray]:
    """Body-frame angular velocity and gravity direction (level = 0,0,-1)."""
    if not self.floor:
      return np.zeros(3), np.array([0.0, 0.0, -1.0])
    rot = self.d.xmat[self.trunk].reshape(3, 3)
    return self.d.qvel[3:6].copy(), rot.T @ np.array([0.0, 0.0, -1.0])

  def body(self) -> tuple[float, float, float]:
    """Trunk x, y, height (floor mode status line)."""
    x, y, z = self.d.xpos[self.trunk]
    return float(x), float(y), float(z)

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

  def battery(self) -> float | None:
    return None  # No battery in the sim.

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
    # Battery: every motor reports the supply voltage; one is asked about once
    # a second, in its channel's worker, with a short timeout (a lost reply
    # must not stall the 50 Hz loop).
    self.vbus_joint = self.order[0]
    self.vbus: float | None = None
    self.vbus_due = 0
    self.vbus_every = 50

  def _read_vbus(self) -> None:
    rs_at, m = self.rs_at, self.vbus_joint.motor
    key = rs_at.struct.pack("<H", rs_at.P_VBUS)
    m.bus.send(rs_at.ext(rs_at.T_READ, rs_at.HOST_ID, m.id), key + bytes(6))
    r = m.bus.wait(
      lambda e, d: ((e >> 24) & 0x1F) == rs_at.T_READ and d[:2] == key
      and m.id in ((e >> 8) & 0xFF, e & 0xFF),
      0.005,
    )
    if r is not None and len(r[1]) >= 8:
      self.vbus = float(rs_at.struct.unpack_from("<f", r[1], 4)[0])

  def _read_leg(self, group: list[Joint], vbus: bool = False) -> None:
    for jt in group:
      jt.motor.read_state()  # Re-sends the last command: a fresh reply.
    if vbus and self.vbus_joint in group:
      self._read_vbus()

  def read(self) -> tuple[np.ndarray, np.ndarray]:
    self.vbus_due -= 1
    want = self.vbus_due <= 0
    if want:
      self.vbus_due = self.vbus_every
    list(self.pool.map(lambda g: self._read_leg(g, want), self.legs))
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

  def battery(self) -> float | None:
    return self.vbus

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


# Pre-flight limits (phone mode). 10S Li-ion: 42 V full, ~36 V nominal.
BATT_FAIL_V, BATT_WARN_V = 33.0, 36.0
TEMP_FAIL_C, TEMP_WARN_C = 60.0, 45.0
TICK_FAIL_MS, TICK_WARN_MS = 18.0, 15.0  # of the 20 ms step
RANGE_FAIL = math.radians(60.0)  # past the walking range


def preflight(dog, sim: bool, joints: list[str], angle: np.ndarray,
              ranges: np.ndarray, tick_ms: float, ticks: int, policy: str) -> list[dict]:
  # tick_ms: 90th percentile of the last second's steps (one slow step is not
  # a slow bus).
  """The checks shown on the phone before APPROVE. state: ok / warn / fail / wait."""
  out = []

  def add(name: str, state: str, detail: str) -> None:
    out.append({"name": name, "state": state, "detail": detail})

  if sim:
    add("Motors", "ok", "simulation: 12 joints")
  else:
    chans = sorted(dog.buses)
    add("Motors", "ok", f"12/12 replying, no faults ({', '.join(chans)})")

  # Outside the walking range is normal before STAND (legs hanging straight in
  # the air, or folded when lying down): the rise ramps them in. Far outside
  # means a wrong home angle or sign in the motor map. Only gross errors show.
  below = ranges[:, 0] - angle
  above = angle - ranges[:, 1]
  over = np.maximum(below, above)
  i = int(over.argmax())
  where = (f"{joints[i]} at {math.degrees(angle[i]):+.0f} deg, walking range "
           f"{math.degrees(ranges[i, 0]):+.0f}..{math.degrees(ranges[i, 1]):+.0f}")
  if over[i] > RANGE_FAIL:
    add("Joint angles", "fail", where + ": check the motor map (home angle, sign)")
  elif over[i] > 0.0:
    add("Joint angles", "warn", where + ": outside it, STAND ramps it in")
  else:
    add("Joint angles", "ok", "all 12 inside the walking range")

  v = dog.battery()
  if sim:
    add("Battery", "ok", "simulation")
  elif v is None:
    add("Battery", "wait", "no reading yet")
  elif v < BATT_FAIL_V:
    add("Battery", "fail", f"{v:.1f} V: too low (< {BATT_FAIL_V:.0f} V), charge the pack")
  elif v < BATT_WARN_V:
    add("Battery", "warn", f"{v:.1f} V: low (< {BATT_WARN_V:.0f} V)")
  else:
    add("Battery", "ok", f"{v:.1f} V")

  temps = [t for t in dog.temperatures() if t == t]
  if not temps:
    add("Motor temperature", "ok", "simulation")
  else:
    t = max(temps)
    state = "fail" if t >= TEMP_FAIL_C else "warn" if t >= TEMP_WARN_C else "ok"
    add("Motor temperature", state, f"hottest {t:.0f} C")

  if ticks < 50:
    add("Control loop", "wait", "measuring...")
  else:
    state = ("fail" if tick_ms > TICK_FAIL_MS
             else "warn" if tick_ms > TICK_WARN_MS else "ok")
    add("Control loop", state, f"{tick_ms:.1f} ms per step, 9 in 10 steps (limit 20 ms)")

  add("Policy", "ok", policy)
  return out


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--policy", required=True, help="rs_dog_policy.onnx")
  parser.add_argument("--sim", action="store_true", help="MuJoCo copy, held up")
  parser.add_argument("--no-viewer", action="store_true")
  parser.add_argument(
    "--floor", action="store_true",
    help="with --sim: free on a floor (starts lying down), simulated IMU fed to the policy",
  )
  parser.add_argument(
    "--map", default=str(Path(__file__).resolve().parents[1] / "motors" / "rs_dog_motors.json")
  )
  parser.add_argument("--rs-at-dir", default=str(Path(__file__).resolve().parents[1] / "motors"))
  parser.add_argument("--speed", type=float, default=20.0, help="rise deg/s")
  parser.add_argument("--fade", type=float, default=3.0, help="fade-out s")
  parser.add_argument("--max-error", type=float, default=35.0, help="deg")
  parser.add_argument(
    "--stance-tol", type=float, default=8.0,
    help="deg: every joint this close to the stance before the policy takes over",
  )
  parser.add_argument("--settle", type=float, default=1.0, help="s in stance first")
  parser.add_argument("--script", help="e.g. w4,w4,x3,s4,a4,x3")
  parser.add_argument(
    "--intro", help="scripted start, then keyboard control, e.g. w3,x2"
  )
  parser.add_argument("--log", help="CSV file for every control step")
  parser.add_argument("--yes", action="store_true", help="skip the safety prompt")
  parser.add_argument(
    "--web", type=int, nargs="?", const=8080, metavar="PORT",
    help="phone remote on this port (default 8080) instead of the keyboard",
  )
  args = parser.parse_args()
  if args.floor and not args.sim:
    sys.exit("--floor needs --sim")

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
  # Round 1's contract has no history entry (one step only).
  history = ObsHistory(int(contract.get("history_length", 1)))
  n_in = sum(o["size"] for o in contract["observation"]) * history.history
  assert sess.get_inputs()[0].shape[-1] == n_in, (
    f"policy takes {sess.get_inputs()[0].shape[-1]} inputs, the contract "
    f"describes {n_in}: wrong .json for this .onnx?"
  )

  if not args.sim and not args.yes and not args.web:
    # With --web the phone's pre-flight page asks this before APPROVE.
    print("All 12 motors will enable; the policy will move the legs.")
    if input("Dog held in the air, feet free, switch in reach? Type yes: ") != "yes":
      sys.exit("cancelled")

  keys = Keyboard()
  # SIGTERM (the launcher's STOP, systemd) = q: fade the motors out, then exit.
  signal.signal(signal.SIGTERM, lambda *_: setattr(keys, "quit", True))
  launcher_port = os.environ.get("RUBICON_LAUNCHER_PORT")
  start = threading.Event()
  if args.script and args.intro:
    sys.exit("--script and --intro cannot be combined")
  if args.web and (args.script or args.intro):
    sys.exit("--web cannot be combined with --script or --intro")
  remote: Remote | None = None
  server = None
  if args.web:
    remote = Remote()
    server = start_server(remote, args.web)
    for ip in local_ips():
      print(f"phone remote: open http://{ip}:{args.web} on the same Wi-Fi")
  if args.script or args.intro:
    threading.Thread(
      target=keys.run_script,
      args=(args.script or args.intro, start, bool(args.script)),
      daemon=True,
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
  checks: list[dict] = []
  recent_ticks: collections.deque[float] = collections.deque(maxlen=50)
  approved = False
  policy_name = f"{Path(args.policy).parent.name} ({sess.get_inputs()[0].shape[-1]} inputs)"
  if remote is not None:
    remote.publish({"phase": "starting", "sim": bool(args.sim), "checks": [
      {"name": "Motors", "state": "wait", "detail": "opening the CAN channels..."}],
      "approved": False})
  try:
    if args.sim:
      dog = SimDog(joints, viewer=not args.no_viewer, floor=args.floor)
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
    settle_t, warned = 0.0, False
    late, worst_tick, shown_tick = 0, 0.0, 0.0
    target = angle.copy()
    error = ""
    if remote is not None:
      phase = "check"
      print("pre-flight checks on the phone: APPROVE to continue. "
            "Terminal: q quits, Ctrl+C limp")
    else:
      print("rising into the stance... keys: w/s speed, a/d turn, x stop, q quit")
    t0 = next_tick = time.perf_counter()
    i = 0
    while dog.running():
      tick_start = time.perf_counter()
      if old_tty is not None:
        keys.poll_terminal(walking=phase == "walk")
      if keys.quit and phase in ("check", "passive"):
        break  # No torque yet: nothing to fade.
      if keys.quit and phase != "fade":
        print("\n-> fading out")
        phase, fade_t = "fade", 0.0
      angle, vel = dog.read()
      if remote is not None:
        req = remote.take_mode()
        if phase == "check":
          if req == "approve" and checks and all(
            c["state"] in ("ok", "warn") for c in checks
          ):
            approved = True
            phase = "passive"
            print("\n-> checks approved on the phone: press STAND")
          req = None  # Nothing else counts before the approval.
        if req == "estop":
          if phase != "passive":
            print("\n-> E-STOP from the phone: motors passive")
          phase, gain = "passive", 1.0
        elif req == "stand" and phase in ("passive", "walk"):
          # From passive the rise starts where the legs are; from walking it
          # starts at the last policy target, so there is no jump.
          ref = angle.copy() if phase == "passive" else target.copy()
          phase, settle_t, warned = "rise", 0.0, False
          print("\n-> rising into the stance")
        elif req == "walk" and phase == "stand":
          phase = "walk"
          last_action = np.zeros(n, np.float32)
          history.reset()  # A new walk starts with a fresh history.
          print("\n-> walking: the policy is in control, steer with the joystick")
        elif req == "sit" and phase in ("rise", "stand", "walk"):
          phase, fade_t = "fade", 0.0
          print("\n-> sitting: fading out")
        vx, yaw, _ = remote.command()
        keys.cmd[:] = (vx, 0.0, yaw) if phase == "walk" else (0.0, 0.0, 0.0)
      if phase in ("passive", "check"):
        target = angle.copy()  # No torque: kp = kd = 0 below.
      elif phase == "rise":
        ref = ref + np.clip(default - ref, -step, step)
        target = ref
        if np.allclose(ref, default):
          # Under the body's weight the joints sag a few degrees below the
          # stance (kp 20: ~0.075 rad at 1.5 N*m); the policy was trained with
          # that sag. Hand over once the legs have settled near the stance.
          settle_t += dt
          off = np.abs(angle - default)
          if settle_t >= args.settle and off.max() < math.radians(args.stance_tol):
            keys.cmd[:] = 0.0
            if remote is not None:
              phase = "stand"
              print("\nin stance, holding: press WALK on the phone")
            else:
              phase = "walk"
              history.reset()
              start.set()
              print("\nin stance: policy in control (stopped). Steer with w/s/a/d.")
          elif settle_t >= args.settle + 3.0 and not warned:
            warned = True
            print(
              f"\nnot handing over: {joints[int(off.argmax())]} is "
              f"{math.degrees(off.max()):.1f} deg from the stance "
              f"(--stance-tol {args.stance_tol:g}). q to quit."
            )
      elif phase == "stand":
        target = default  # Hold the stance (phone mode, before WALK).
      elif phase == "walk":
        # No IMU on the robot yet: "still and level". The floor sim has one.
        ang_vel, gravity = (
          dog.imu() if isinstance(dog, SimDog)
          else (np.zeros(3), np.array([0.0, 0.0, -1.0]))
        )
        obs = history.push(
          [
            ang_vel,
            gravity,
            angle - default,
            vel,
            last_action,
            np.asarray(keys.cmd),
          ]
        )
        action = np.asarray(sess.run(None, {in_name: obs[None]})[0])[0]
        last_action = action.astype(np.float32)
        target = action * scale + offset
      else:  # fade: hold the last target while the gains go to zero
        fade_t += dt
        gain = max(0.0, 1.0 - fade_t / args.fade)
        if gain == 0.0:
          if remote is None or keys.quit:
            break
          phase, gain = "passive", 1.0  # Phone mode: sit, then wait.
          target = angle.copy()
          print("\nsitting: motors passive. STAND to rise again.")
      target = (
        np.clip(target, ranges[:, 0], ranges[:, 1]) if phase == "walk" else target
      )
      err = np.abs(target - angle)
      bad_t = bad_t + dt if err.max() > max_err and phase not in ("fade", "passive", "check") else 0.0
      if bad_t > 0.5:
        raise RuntimeError(
          f"{joints[int(err.argmax())]} is {math.degrees(err.max()):.0f} deg "
          "from its target"
        )
      sent = angle + np.clip(target - angle, -max_off, max_off)
      g = 0.0 if phase in ("passive", "check") else gain
      dog.command(sent, kp * g, kd * g)
      tq = dog.torque
      if log:
        cols = ",".join(
          f"{a:.4f},{t:.4f},{q:.3f},{c:.0f}"
          for a, t, q, c in zip(angle, target, tq, dog.temperatures(), strict=True)
        )
        c = keys.cmd
        log.write(f"{i * dt:.3f},{phase},{kp * gain:.2f},{c[0]},{c[1]},{c[2]},{cols}\n")
      if phase == "check" and i % 25 == 0:
        p90 = float(np.percentile(recent_ticks, 90)) * 1000 if recent_ticks else 0.0
        checks = preflight(dog, args.sim, joints, angle, ranges, p90, i, policy_name)
      if remote is not None and i % 5 == 0:
        temps = [t for t in dog.temperatures() if t == t]  # NaN in the sim
        remote.publish({
          "phase": phase,
          "sim": bool(args.sim),
          "cmd": [round(float(c), 2) for c in keys.cmd],
          "temp_max": max(temps) if temps else None,
          "battery_v": None if (v := dog.battery()) is None else round(v, 1),
          "torque_max": round(float(np.abs(tq).max()), 2),
          "tick_ms": round(max(shown_tick, worst_tick) * 1000, 1),
          "late": late,
          "error": error,
          "hint": warned and phase == "rise"
          and "Not handing over: a joint is too far from the stance. SIT or E-STOP.",
          "checks": checks,
          "approved": approved,
          "launcher_port": launcher_port,
        })
      if i % 25 == 0:
        shown_tick = worst_tick
        g = np.abs(tq).reshape(4, 3).max(0)
        temps = dog.temperatures()
        print(
          f"\r{i * dt:6.1f}s {phase:4s} cmd {keys.cmd[0]:+.1f} m/s {keys.cmd[2]:+.1f}"
          f" rad/s | max tq hip {g[0]:4.1f} thigh {g[1]:4.1f} knee {g[2]:4.1f} N*m"
          f" | {max(temps):.0f} C | tick {worst_tick * 1000:4.1f} ms"
          + (" | body x %+.2f y %+.2f h %.2f m" % dog.body() if args.floor else "")
          + "   ",
          end="",
          flush=True,
        )
        worst_tick = 0.0
      dog.advance(dt)
      worst_tick = max(worst_tick, time.perf_counter() - tick_start)
      recent_ticks.append(time.perf_counter() - tick_start)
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
  except (RuntimeError, OSError) as exc:
    print("\nerror:", exc)
    error = str(exc)
    if not approved:
      # Show it on the pre-flight page too (e.g. a leg not found on CAN).
      checks = [c for c in checks if c["name"] != "Motors"]
      checks.insert(0, {"name": "Motors", "state": "fail", "detail": error})
  finally:
    if old_tty is not None:
      termios.tcsetattr(fd, termios.TCSADRAIN, old_tty)
    if dog is not None:
      dog.stop()
    if remote is not None:
      # Let the phone show why the robot stopped before the server goes away.
      remote.publish({"phase": "stopped", "sim": bool(args.sim),
                      "error": error or "robot program ended",
                      "checks": checks, "approved": approved,
                      "launcher_port": launcher_port})
      time.sleep(2.0)
      server.shutdown()
    if log:
      log.close()
    print("motors stopped" if not args.sim else "sim closed")


if __name__ == "__main__":
  main()
