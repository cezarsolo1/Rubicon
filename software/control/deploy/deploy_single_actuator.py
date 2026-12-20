"""Run the exported single actuator policy on a real motor (template).

Needs only numpy and onnxruntime, so it can run on a laptop or a Raspberry Pi.
Fill in the two methods of `RealMotor` for your CAN setup; everything else
(observation building, inference, timing, safety) is done here and matches
training exactly as described in single_actuator_policy.json.

  --dry-run   replaces the real motor with a tiny software model, so you can
              check the loop end to end before touching hardware.
  --log       writes every control step to a CSV for comparing with sim.
  --ids 1 2   drives several motors over the one USB-CAN module, each running
              its own copy of the policy (add --mirror to flip every second
              motor's targets).

Run on hardware (needs numpy, onnxruntime and pyserial):
  python software/control/deploy/deploy_single_actuator.py \
    --policy .../single_actuator_policy.onnx --targets 0.2,-0.2,0 --log real.csv

Usage:
  python software/control/deploy/deploy_single_actuator.py --dry-run \
    --policy <run>/single_actuator_policy.onnx
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


class RealMotor:
  """RobStride RS00 over RobStride's USB-CAN module (serial, AT framing).

  Uses the frame code in software/control/motors/rs_at.py: MIT operation-control frames, one
  per control step, each answered with position, velocity, torque and
  temperature. Angles are reported relative to where the shaft was at start-up,
  which becomes the policy's zero (the encoder is absolute).
  """

  MAX_TEMP = 70.0  # [C] abort above this

  def __init__(self, rs_at, bus, motor_id: int):
    self.rs_at = rs_at
    self.bus = bus
    self.id = motor_id
    home = rs_at.read_param(bus, motor_id, rs_at.P_MECH_POS)
    if home is None:
      raise RuntimeError(f"no reply from motor {motor_id} (power, ID, wiring?)")
    self.home = home
    self.fb = rs_at.prepare(bus, motor_id, rs_at.MODE_MIT, [])
    self.misses = 0
    # Last command sent; re-sent to get a fresh reading. Zero gains = no torque.
    self.last_cmd = (home, 0.0, 0.0)
    print(f"motor {motor_id} enabled, home (policy zero) = {home:+.3f} rad")

  @property
  def torque(self) -> float:
    return self.fb["tq"]

  @property
  def temperature(self) -> float:
    return self.fb["temp"]

  def read_state(self) -> tuple[float, float]:
    """Fresh reading, relative to home: (angle [rad], velocity [rad/s]).

    Re-sends the last command (no change for the motor) so the reply is a few
    ms old. Using the previous command's reply instead meant the policy saw
    the shaft 20 ms in the past, which made it oscillate +-3.5 deg.
    """
    self._send(*self.last_cmd)
    return self.fb["pos"] - self.home, self.fb["vel"]

  def command(self, target: float, kp: float, kd: float) -> None:
    self.last_cmd = (target + self.home, kp, kd)
    self._send(*self.last_cmd)

  def _send(self, abs_target: float, kp: float, kd: float) -> None:
    reply = self.rs_at.mit_frame(self.bus, self.id, abs_target, 0.0, kp, kd, 0.0)
    fb = self.rs_at.get_fb(reply)
    if fb is None:
      self.misses += 1
      if self.misses >= self.rs_at.MAX_MISSES:
        raise RuntimeError(f"motor {self.id}: no reply for {self.misses} frames")
      return
    self.misses = 0
    if fb["fault"]:
      raise RuntimeError(f"motor {self.id} fault 0x{fb['fault']:02x}")
    if fb["temp"] > self.MAX_TEMP:
      raise RuntimeError(
        f"motor {self.id} at {fb['temp']:.0f} C (> {self.MAX_TEMP:.0f})"
      )
    self.fb = fb

  def stop(self) -> None:
    """Disable torque (sent twice for good measure)."""
    self.rs_at.shutdown(self.bus, [self.id])


class SocketCanBus:
  """A SocketCAN interface (e.g. can4 on a gs_usb adapter) as an rs_at bus.

  Offers the four methods rs_at's motor functions use (send, wait, flush,
  close), so the same enable / MIT / stop frames work unchanged. The interface
  must be up: sudo ip link set can4 up type can bitrate 1000000
  """

  EFF_FLAG = 0x80000000  # extended (29-bit) id
  EFF_MASK = 0x1FFFFFFF
  FRAME = struct.Struct("=IB3x8s")  # struct can_frame

  def __init__(self, name: str):
    flags = Path(f"/sys/class/net/{name}/flags")
    if not flags.exists():
      raise RuntimeError(f"{name} not found: is the CAN adapter plugged in?")
    if not int(flags.read_text(), 16) & 1:  # IFF_UP
      raise RuntimeError(
        f"{name} is down (after a replug or reboot). Bring the channels up:\n"
        "  for i in 0 1 2 3 4; do sudo ip link set can$i up type can "
        "bitrate 1000000; done"
      )
    self.sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    self.sock.bind((name,))
    self.sock.settimeout(0.001)
    self.name = name

  def send(self, ext_id: int, data: bytes = bytes(8)) -> None:
    data = bytes(data)
    frame = self.FRAME.pack(ext_id | self.EFF_FLAG, len(data), data.ljust(8, b"\0"))
    try:
      self.sock.send(frame)
    except OSError as exc:
      # Frames nobody acknowledges pile up until the queue is full.
      msg = f"{self.name}: send failed ({exc}); motors connected?"
      raise RuntimeError(msg) from exc

  def _recv(self) -> tuple[int, bytes] | None:
    try:
      raw = self.sock.recv(16)
    except (TimeoutError, BlockingIOError):
      return None
    can_id, dlc, data = self.FRAME.unpack(raw)
    if not can_id & self.EFF_FLAG:
      return None
    return can_id & self.EFF_MASK, data[:dlc]

  def wait(self, match, timeout: float = 0.5):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
      frame = self._recv()
      if frame is not None and match(*frame):
        return frame
    return None

  def flush(self) -> None:
    """Drop anything already received."""
    self.sock.setblocking(False)
    try:
      while self._recv() is not None:
        pass
    finally:
      self.sock.settimeout(0.001)

  def close(self) -> None:
    self.sock.close()


def open_bus(port: str, rs_at_dir: str):
  """Open the CAN connection once; all motors share it.

  port is a SocketCAN interface (can0, can4, ...) or the serial device of
  RobStride's own USB-CAN module (/dev/ttyUSB0).
  """
  # rs_at.py lives outside the repo and is only needed on real hardware.
  sys.path.insert(0, rs_at_dir)
  import rs_at  # noqa: PLC0415  # ty: ignore[unresolved-import]

  if port.startswith("can"):
    return rs_at, SocketCanBus(port)
  bus = rs_at.AtBus(port)
  # rs_at reads with a 20 ms timeout, so every reply took ~20 ms to collect.
  # A 1 ms timeout returns as soon as the reply is in (~3 ms per exchange).
  bus.ser.timeout = 0.001
  return rs_at, bus


class FakeMotor:
  """Software stand-in: PD torque, clipped, on the measured bare-RS00 dynamics."""

  torque = float("nan")
  temperature = float("nan")

  def __init__(
    self,
    inertia: float,
    effort_limit: float,
    damping: float = 0.0014,
    friction: float = 0.15,
  ):
    self.angle, self.vel = 0.3, 0.0
    self.inertia, self.limit, self.damping = inertia, effort_limit, damping
    self.friction = friction
    self.target, self.kp, self.kd = 0.0, 0.0, 0.0

  def read_state(self) -> tuple[float, float]:
    return self.angle, self.vel

  def command(self, target: float, kp: float, kd: float) -> None:
    self.target, self.kp, self.kd = target, kp, kd

  def advance(self, dt: float, substeps: int = 4) -> None:
    h = dt / substeps
    for _ in range(substeps):
      tau = self.kp * (self.target - self.angle) - self.kd * self.vel
      tau = max(-self.limit, min(self.limit, tau)) - self.damping * self.vel
      if self.vel == 0.0 and abs(tau) <= self.friction:
        continue  # stuck: dry friction holds it
      tau -= math.copysign(self.friction, self.vel if self.vel != 0.0 else tau)
      new_vel = self.vel + tau / self.inertia * h
      # Friction can stop the shaft but never push it backwards.
      self.vel = 0.0 if self.vel * new_vel < 0 else new_vel
      self.angle += self.vel * h

  def stop(self) -> None:
    self.kp = self.kd = 0.0


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--policy", required=True, help="path to the .onnx file")
  parser.add_argument("--dry-run", action="store_true")
  parser.add_argument(
    "--targets",
    default="0.5,-0.8,1.2,0.0",
    help="comma-separated target angles [rad] relative to start, each held 3 s",
  )
  parser.add_argument(
    "--port", default="/dev/ttyUSB0", help="can4 (SocketCAN) or a serial device"
  )
  parser.add_argument("--ids", type=int, nargs="+", default=[1])
  parser.add_argument(
    "--mirror", action="store_true", help="every second motor gets negated targets"
  )
  parser.add_argument("--hold", type=float, default=3.0, help="seconds per target")
  parser.add_argument("--rs-at-dir", default=str(Path(__file__).resolve().parents[1] / "motors"))
  parser.add_argument("--log", help="CSV file for every control step")
  parser.add_argument("--yes", action="store_true", help="skip the safety prompt")
  args = parser.parse_args()

  contract = json.loads(Path(args.policy).with_suffix(".json").read_text())
  dt = 1.0 / contract["control_rate_hz"]
  scale = contract["action"]["action_scale"]
  default = contract["default_joint_pos"]
  gains = contract["pd_gains"]
  lo, hi = contract["trained_target_range_rad"]
  # Torque cap. The MIT frame has no torque limit: the motor computes
  # kp * (target - angle) - kd * vel itself. Keeping the target within
  # effort_limit / kp of the measured angle keeps the spring torque under the
  # cap the policy was trained with.
  max_offset = gains["effort_limit"] / gains["kp"]
  targets = [float(t) for t in args.targets.split(",")]
  for t in targets:
    assert lo - 1e-3 <= t <= hi + 1e-3, f"target {t} outside trained [{lo}, {hi}]"
  sign = [(-1.0 if args.mirror and k % 2 else 1.0) for k in range(len(args.ids))]

  sess = ort.InferenceSession(args.policy)
  in_name = sess.get_inputs()[0].name
  bus = None
  motors: list = []
  if args.dry_run:
    motors = [
      FakeMotor(inertia=0.018, effort_limit=gains["effort_limit"]) for _ in args.ids
    ]
  else:
    if not args.yes:
      print(f"The policy will drive motors {args.ids} through {targets} rad.")
      if input("Shafts clear, power switch in reach? Type yes: ").strip() != "yes":
        sys.exit("cancelled")
    rs_at, bus = open_bus(args.port, args.rs_at_dir)

  log = open(args.log, "w") if args.log else None
  if log:
    log.write("t,wall,id,target,angle,vel,action,motor_target,sent,torque,temp\n")
  last_action = [0.0] * len(args.ids)
  steps = int(args.hold * len(targets) / dt)
  print(
    f"torque cap {gains['effort_limit']} N*m -> target at most {max_offset:.3f} rad "
    "from the measured angle"
  )
  head = "".join(
    f" | id{m} {'target':>7} {'angle':>7} {'sent':>7} {'tq':>5} {'C':>4}"
    for m in args.ids
  )
  print(f"{'t[s]':>6}{head}")
  try:
    if bus is not None:
      motors = [RealMotor(rs_at, bus, m) for m in args.ids]
    next_tick = t_start = time.perf_counter()
    for i in range(steps):
      base = targets[min(int(i * dt / args.hold), len(targets) - 1)]
      # Fresh readings from every motor first, then all the actions.
      states = [m.read_state() for m in motors]
      rows = []
      for k, (motor, (angle, vel)) in enumerate(zip(motors, states, strict=True)):
        target = sign[k] * base
        # Same 4 numbers, same order and units as in training.
        err = math.atan2(math.sin(target - angle), math.cos(target - angle))
        obs = np.array([[angle - default, vel, err, last_action[k]]], np.float32)
        action = float(np.asarray(sess.run(None, {in_name: obs})[0])[0, 0])
        last_action[k] = action
        motor_target = action * scale + default
        sent = angle + max(-max_offset, min(max_offset, motor_target - angle))
        motor.command(sent, gains["kp"], gains["kd"])
        rows.append((target, angle, vel, action, motor_target, sent))

      wall = time.perf_counter() - t_start
      for k, (motor, r) in enumerate(zip(motors, rows, strict=True)):
        target, angle, vel, action, motor_target, sent = r
        if log:
          log.write(
            f"{i * dt:.4f},{wall:.4f},{args.ids[k]},{target},{angle:.5f},"
            f"{vel:.5f},{action:.5f},{motor_target:.5f},{sent:.5f},"
            f"{motor.torque:.4f},{motor.temperature}\n"
          )
      if i % 10 == 0:
        cols = "".join(
          f" | id{m} {r[0]:+7.3f} {r[1]:+7.3f} {r[5]:+7.3f} {mo.torque:+5.2f}"
          f" {mo.temperature:4.0f}"
          for m, r, mo in zip(args.ids, rows, motors, strict=True)
        )
        print(f"{i * dt:6.2f}{cols}")
      if bus is None:
        for motor in motors:
          motor.advance(dt)
      else:
        # Hold a steady 50 Hz. A late tick restarts the schedule rather than
        # rushing to catch up; only a badly late tick is reported.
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
    for motor in motors:
      motor.stop()
    if bus is not None:
      # Also stop any motor that was enabled before an error cut the list short.
      rs_at.shutdown(bus, args.ids)
      bus.close()
    if log:
      log.close()
    print("motors stopped")


if __name__ == "__main__":
  main()
