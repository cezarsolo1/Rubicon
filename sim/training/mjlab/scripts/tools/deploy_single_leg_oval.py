"""Drive the leg's foot around the oval with the keyboard: W forward, S back.

Runs the oval gait policy (Mjlab-SingleLeg-Oval) either on a MuJoCo copy of the
leg in a viewer (--sim) or on the real hip + knee RS00s. Keys:
  w (or Up)     step forward: foot goes back along the bottom, forward on top
  s (or Down)   step backward
  x             stop (the foot holds its place on the oval)
  q             go home and quit (in the sim, closing the viewer also quits)
In the sim press the keys in the viewer window; on the real leg, in the terminal.

The gait policy only knows the oval, so the tested tracking policy is used to
move the leg slowly from hanging straight down onto the oval at the start, and
back home at the end. Same safety as deploy_single_leg.py: torque clamp, soft
stop at --stop-deg, and the motors stop on faults, lost replies or heat.

Usage:
  uv run python scripts/tools/deploy_single_leg_oval.py --sim \
    --policy logs/rsl_rl/single_leg_oval/<run>/single_leg_oval_policy.onnx \
    --track-policy logs/rsl_rl/single_leg/<run>/single_leg_policy.onnx
  uv run --with pyserial python scripts/tools/deploy_single_leg_oval.py \
    --policy ... --track-policy ... --ids 2 3 --home 5.455 4.530
Add --script f6,x2,b6 to drive it without the keyboard (forward 6 s, stop 2 s,
back 6 s).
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
import onnxruntime as ort
from deploy_single_actuator import RealMotor, open_bus
from deploy_single_leg import foot_pos, leg_ik

LEG_XML = (
  Path(__file__).resolve().parents[2]
  / "src/mjlab/asset_zoo/robots/single_leg/xmls/single_leg.xml"
)
KEYS = {"w": 1.0, "s": -1.0, "x": 0.0}
# GLFW key codes in the viewer: W, S, X, Up, Down, Q.
VIEWER_KEYS = {87: "w", 83: "s", 88: "x", 265: "w", 264: "s", 81: "q"}


class Policy:
  """An exported leg policy plus its contract."""

  def __init__(self, path: str):
    self.contract = json.loads(Path(path).with_suffix(".json").read_text())
    self.sess = ort.InferenceSession(path)
    self.input = self.sess.get_inputs()[0].name
    self.scale = self.contract["action"]["action_scale"]

  def __call__(self, obs: np.ndarray) -> np.ndarray:
    out = self.sess.run(None, {self.input: obs[None].astype(np.float32)})[0]
    return np.asarray(out)[0].astype(np.float32)


class SimLeg:
  """MuJoCo copy of the leg, driven like the real motors.

  Same XML as training (measured RS00 armature, friction and damping), the RS00
  PD law with its torque-speed limit (14 N*m at rest, 0 at 33 rad/s), 5 ms
  physics steps.
  """

  def __init__(self, kp: float, kd: float):
    import mujoco  # noqa: PLC0415  (only the sim needs it; keeps the Pi install small)

    self.mujoco = mujoco
    self.m = mujoco.MjModel.from_xml_path(str(LEG_XML))
    self.m.opt.timestep = 0.005
    self.d = mujoco.MjData(self.m)
    self.kp, self.kd = kp, kd
    self.target = np.zeros(2)
    self.torque = np.zeros(2)
    self.temperature = [float("nan")] * 2

  def read(self) -> tuple[np.ndarray, np.ndarray]:
    return self.d.qpos.copy(), self.d.qvel.copy()

  def command(self, sent: np.ndarray) -> None:
    self.target = sent.copy()

  def advance(self, dt: float) -> None:
    for _ in range(round(dt / self.m.opt.timestep)):
      q, qd = self.d.qpos, self.d.qvel
      tau = self.kp * (self.target - q) - self.kd * qd
      hi = np.clip(14.0 * (1.0 - qd / 33.0), 0.0, 14.0)
      lo = np.clip(14.0 * (-1.0 - qd / 33.0), -14.0, 0.0)
      self.torque = np.clip(tau, lo, hi)
      self.d.qfrc_applied[:] = self.torque
      self.mujoco.mj_step(self.m, self.d)

  def stop(self) -> None:
    self.kp = self.kd = 0.0


class RealLeg:
  """The two RS00s, in sim angles (0 = straight down, + = backward)."""

  def __init__(self, rs_at, bus, ids, signs, home, kp: float, kd: float):
    self.motors = [RealMotor(rs_at, bus, m) for m in ids]
    if home:
      for m, h in zip(self.motors, home, strict=True):
        print(f"motor {m.id}: home {h:+.3f} rad (now {math.degrees(m.home - h):+.1f})")
        m.home = h
        m.last_cmd = (m.last_cmd[0], 0.0, 0.0)
    self.signs = np.array(signs)
    self.kp, self.kd = kp, kd

  @property
  def torque(self) -> np.ndarray:
    return self.signs * np.array([m.torque for m in self.motors])

  @property
  def temperature(self) -> list[float]:
    return [m.temperature for m in self.motors]

  def read(self) -> tuple[np.ndarray, np.ndarray]:
    raw = [m.read_state() for m in self.motors]
    return self.signs * np.array([a for a, _ in raw]), self.signs * np.array(
      [v for _, v in raw]
    )

  def command(self, sent: np.ndarray) -> None:
    for s, m, t in zip(self.signs, self.motors, sent, strict=True):
      m.command(float(s * t), self.kp, self.kd)

  def stop(self) -> None:
    for m in self.motors:
      m.stop()


class Terminal:
  """Single key presses from the terminal, without Enter."""

  def __enter__(self):
    self.fd = sys.stdin.fileno()
    self.old = termios.tcgetattr(self.fd)
    tty.setcbreak(self.fd)
    return self

  def __exit__(self, *exc):
    termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

  def key(self) -> str | None:
    if select.select([sys.stdin], [], [], 0)[0]:
      return sys.stdin.read(1).lower()
    return None


def parse_script(text: str) -> list[tuple[str, float]]:
  """'f6,x2,b6' -> [('w', 6), ('x', 2), ('s', 6)]."""
  letter = {"f": "w", "b": "s", "x": "x"}
  return [(letter[p[0]], float(p[1:])) for p in text.split(",")]


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--policy", required=True, help="oval gait .onnx")
  parser.add_argument("--track-policy", required=True, help="tracking .onnx")
  parser.add_argument("--sim", action="store_true", help="MuJoCo leg + viewer")
  parser.add_argument("--no-viewer", action="store_true", help="sim without window")
  parser.add_argument("--script", help="e.g. f6,x2,b6 instead of the keyboard")
  parser.add_argument(
    "--port", default="/dev/ttyUSB0", help="can4 (SocketCAN) or a serial device"
  )
  parser.add_argument("--ids", type=int, nargs=2, default=[2, 3], help="hip knee")
  parser.add_argument("--signs", type=float, nargs=2, default=[1.0, 1.0])
  parser.add_argument("--home", type=float, nargs=2, help="encoder angles, hanging")
  parser.add_argument("--speed", type=float, default=30.0, help="approach deg/s")
  parser.add_argument("--stop-deg", type=float, default=83.0)
  parser.add_argument("--rs-at-dir", default=str(Path.home() / "Rubicon"))
  parser.add_argument("--log", help="CSV file for every control step")
  parser.add_argument("--yes", action="store_true", help="skip the safety prompt")
  args = parser.parse_args()

  gait_pol, track_pol = Policy(args.policy), Policy(args.track_policy)
  c = gait_pol.contract
  gait = c["gait"]
  dt = 1.0 / c["control_rate_hz"]
  gains = c["pd_gains"]
  lo, hi = c["trained_target_range_rad"]
  max_offset = gains["effort_limit"] / gains["kp"]
  stop = math.radians(args.stop_deg)
  centre = np.array(foot_pos(*gait["centre_pose"]))
  radii = np.array(gait["radii_m"])
  rate = 2 * math.pi / gait["period_s"]
  script = parse_script(args.script) if args.script else None

  def oval_point(phase: float) -> np.ndarray:
    return centre + radii * np.array([math.cos(phase), math.sin(phase)])

  bus = None
  leg: SimLeg | RealLeg | None = None
  if args.sim:
    leg = SimLeg(gains["kp"], gains["kd"])
  else:
    if not args.yes:
      print(f"Real leg: hip {args.ids[0]}, knee {args.ids[1]}, signs {args.signs}.")
      if input("Leg clear, power switch in reach? Type yes: ").strip() != "yes":
        sys.exit("cancelled")
    rs_at, bus = open_bus(args.port, args.rs_at_dir)

  viewer = None
  keys: list[str] = []
  if args.sim and not args.no_viewer:
    import mujoco.viewer  # noqa: PLC0415

    assert isinstance(leg, SimLeg)
    viewer = mujoco.viewer.launch_passive(
      leg.m, leg.d, key_callback=lambda k: keys.append(VIEWER_KEYS.get(k, ""))
    )
    # Draw the oval (grey dots) in the plane of the foot.
    foot_y = float(leg.m.site("foot").pos[1])
    hip_z = float(leg.m.body("base").pos[2])
    with viewer.lock():
      for a in np.linspace(0, 2 * math.pi, 40, endpoint=False):
        x, z = oval_point(float(a))
        g = viewer.user_scn.geoms[viewer.user_scn.ngeom]
        mujoco.mjv_initGeom(
          g,
          mujoco.mjtGeom.mjGEOM_SPHERE,
          np.array([0.003, 0, 0]),
          np.array([x, foot_y, hip_z + z]),
          np.eye(3).flatten(),
          np.array([0.6, 0.6, 0.6, 1.0], np.float32),
        )
        viewer.user_scn.ngeom += 1
      target_geom = viewer.user_scn.ngeom
      viewer.user_scn.ngeom += 1

  log = open(args.log, "w") if args.log else None
  if log:
    log.write(
      "t,wall,mode,direction,phase,hip,knee,hip_ref,knee_ref,hip_sent,knee_sent,"
      "foot_x,foot_z,ref_x,ref_z,hip_tq,knee_tq\n"
    )

  mode, direction, phase = "approach", 0.0, 0.0
  start_pose = np.array(leg_ik(*oval_point(phase)))
  ref = None  # Ramped target for the tracking policy.
  mode_time = 0.0
  last_action = np.zeros(2, np.float32)
  script_t, script_i = 0.0, 0
  names = {1.0: "FORWARD", -1.0: "BACK", 0.0: "stop"}
  print("keys: w forward, s back, x stop, q home + quit")
  term = Terminal() if not args.sim and sys.stdin.isatty() and not script else None
  try:
    if term:
      term.__enter__()
    if bus is not None:
      leg = RealLeg(
        rs_at, bus, args.ids, args.signs, args.home, gains["kp"], gains["kd"]
      )
    assert leg is not None
    next_tick = t_start = time.perf_counter()
    i = 0
    while mode != "done":
      # Keys.
      key = term.key() if term else (keys.pop(0) if keys else None)
      if script and mode == "gait":
        script_t += dt
        if script_i < len(script) and script_t >= sum(d for _, d in script[:script_i]):
          key = script[script_i][0]
          script_i += 1
        elif script_t >= sum(d for _, d in script):
          key = "q"
      if viewer is not None and not viewer.is_running():
        key = "q"
      if key in KEYS and mode == "gait":
        direction = KEYS[key]
        print(f"\n-> {names[direction]}")
      elif key == "q" and mode in ("approach", "gait"):
        print("\n-> going home")
        # Ramp home from wherever the leg is now.
        mode, mode_time, ref = "return", 0.0, None

      angle, vel = leg.read()
      if np.abs(angle).max() > stop:
        raise RuntimeError(f"joint angle {np.degrees(angle).round(1)} deg past stop")

      if mode == "gait":
        phase = (phase - direction * rate * dt) % (2 * math.pi)
        g = [direction, math.cos(phase), math.sin(phase)]
        obs = np.concatenate([angle, vel, g, last_action])
        action = gait_pol(obs)
        joint_ref = np.array(leg_ik(*oval_point(phase)))
      else:
        # Tracking policy, target ramped at --speed deg/s.
        goal = start_pose if mode == "approach" else np.zeros(2)
        if ref is None:
          ref = np.clip(angle, lo, hi)
        step = math.radians(args.speed) * dt
        ref = ref + np.clip(goal - ref, -step, step)
        obs = np.concatenate([angle, vel, ref - angle, last_action])
        action = track_pol(obs)
        joint_ref = ref
        settled = np.abs(goal - angle).max() < math.radians(2.0)
        if mode == "approach" and mode_time > 1.0 and settled:
          print("on the oval: gait policy in control (stopped)")
          mode, mode_time = "gait", 0.0
        elif mode == "return" and mode_time > 1.0 and settled:
          mode = "done"
      last_action = action
      motor_target = np.clip(action * gait_pol.scale, lo, hi)
      sent = angle + np.clip(motor_target - angle, -max_offset, max_offset)
      leg.command(sent)

      foot = np.array(foot_pos(*angle))
      foot_ref = np.array(foot_pos(*joint_ref))
      wall = time.perf_counter() - t_start
      if log:
        tq = leg.torque
        log.write(
          f"{i * dt:.4f},{wall:.4f},{mode},{direction},{phase:.4f},"
          f"{angle[0]:.5f},{angle[1]:.5f},{joint_ref[0]:.5f},{joint_ref[1]:.5f},"
          f"{sent[0]:.5f},{sent[1]:.5f},{foot[0]:.5f},{foot[1]:.5f},"
          f"{foot_ref[0]:.5f},{foot_ref[1]:.5f},{tq[0]:.4f},{tq[1]:.4f}\n"
        )
      if i % 10 == 0:
        err_mm = 1000 * float(np.linalg.norm(foot - foot_ref))
        temps = " ".join(f"{t:.0f}" for t in leg.temperature)
        print(
          f"\r{i * dt:6.1f}s {mode:8s} {names[direction]:7s} "
          f"hip {math.degrees(angle[0]):+6.1f} knee {math.degrees(angle[1]):+6.1f} "
          f"deg | foot off target {err_mm:4.1f} mm | C {temps}   ",
          end="",
          flush=True,
        )

      if isinstance(leg, SimLeg):
        leg.advance(dt)
      if viewer is not None:
        with viewer.lock():
          x, z = foot_ref
          viewer.user_scn.ngeom = max(viewer.user_scn.ngeom, target_geom + 1)
          mujoco.mjv_initGeom(
            viewer.user_scn.geoms[target_geom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([0.006, 0, 0]),
            np.array([x, foot_y, hip_z + z]),
            np.eye(3).flatten(),
            np.array([0.1, 0.8, 0.2, 1.0], np.float32),
          )
        viewer.sync()
      if bus is not None or viewer is not None:
        # Hold a steady 50 Hz; a late tick restarts the schedule.
        next_tick += dt
        sleep = next_tick - time.perf_counter()
        if sleep > 0:
          time.sleep(sleep)
        else:
          if sleep < -0.5 * dt and bus is not None:
            print(f"\n[WARN] tick {-sleep * 1000:.1f} ms late")
          next_tick = time.perf_counter()
      i += 1
      mode_time += dt
  except RuntimeError as exc:
    print("\nerror:", exc)
  finally:
    if term:
      term.__exit__()
    if leg is not None:
      leg.stop()
    if bus is not None:
      rs_at.shutdown(bus, args.ids)
      bus.close()
    if log:
      log.close()
    if viewer is not None:
      viewer.close()
    print("\nmotors stopped")


if __name__ == "__main__":
  main()
