"""Live BNO055 readout on the robot's computer (I2C), in the simulator's terms.

Puts the BNO055 in IMU mode (accelerometer + gyroscope fused, no magnetometer:
the motors disturb it) and prints, about 10 times a second:
  gravity  = which way is down in the IMU's frame, like the policy's
             projected_gravity: (0, 0, -1) when level with z up
  gyro     = rotation rate [rad/s] about x, y, z, like base_ang_vel
  roll / pitch / heading [deg] and the calibration status (0-3 each)

Python standard library only (talks to /dev/i2c-N directly).

Usage (on the Jetson):  python3 imu_watch.py [--bus 7] [--addr 0x29] [--axes x,y,z]
  --axes maps IMU axes onto the robot's (x forward, y left, z up); roll /
  pitch / heading stay in the IMU's own frame.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import struct
import time

I2C_SLAVE = 0x0703
CHIP_ID, OPR_MODE, UNIT_SEL, CALIB_STAT = 0x00, 0x3D, 0x3B, 0x35
GYR_DATA, EUL_DATA, GRV_DATA = 0x14, 0x1A, 0x2E
MODE_CONFIG, MODE_IMU = 0x00, 0x08


class Bno055:
  def __init__(self, bus: int, addr: int):
    self.fd = os.open(f"/dev/i2c-{bus}", os.O_RDWR)
    fcntl.ioctl(self.fd, I2C_SLAVE, addr)

  def read(self, reg: int, n: int) -> bytes:
    os.write(self.fd, bytes([reg]))
    return os.read(self.fd, n)

  def write(self, reg: int, value: int) -> None:
    os.write(self.fd, bytes([reg, value]))

  def start(self) -> None:
    chip = self.read(CHIP_ID, 1)[0]
    if chip != 0xA0:
      raise RuntimeError(f"not a BNO055 (chip id {chip:#x}, expected 0xa0)")
    self.write(OPR_MODE, MODE_CONFIG)
    time.sleep(0.03)
    self.write(UNIT_SEL, 0x02)  # m/s^2, rad/s, degrees, Celsius.
    self.write(OPR_MODE, MODE_IMU)
    time.sleep(0.03)

  def sample(self) -> dict[str, tuple[float, ...] | int]:
    gyro = struct.unpack("<3h", self.read(GYR_DATA, 6))
    eul = struct.unpack("<3h", self.read(EUL_DATA, 6))
    grv = struct.unpack("<3h", self.read(GRV_DATA, 6))
    return {
      "gyro": tuple(v / 900.0 for v in gyro),  # 900 LSB per rad/s
      "euler": tuple(v / 16.0 for v in eul),  # heading, roll, pitch [deg]
      "grav": tuple(v / 100.0 for v in grv),  # 100 LSB per m/s^2
      "calib": self.read(CALIB_STAT, 1)[0],
    }


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--bus", type=int, default=7)
  parser.add_argument("--addr", type=lambda s: int(s, 0), default=0x29)
  parser.add_argument("--seconds", type=float, default=0, help="0 = until Ctrl+C")
  parser.add_argument("--rate", type=float, default=10.0)
  parser.add_argument(
    "--axes",
    default="x,y,z",
    help="robot axes from IMU axes, e.g. x,-y,-z for an IMU turned over about "
    "its x axis (robot: x forward, y left, z up)",
  )
  args = parser.parse_args()

  axes = [a.strip() for a in args.axes.split(",")]
  index = ["xyz".index(a[-1]) for a in axes]
  sign = [-1.0 if a.startswith("-") else 1.0 for a in axes]

  def to_robot(v: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(sign[i] * v[index[i]] for i in range(3))

  imu = Bno055(args.bus, args.addr)
  imu.start()
  print(f"BNO055 in IMU mode, robot axes = IMU {args.axes}. Ctrl+C to stop.")
  print("gravity (sim: (0,0,-1) level) | gyro x y z [rad/s] | roll pitch heading")
  t0 = time.time()
  try:
    while args.seconds <= 0 or time.time() - t0 < args.seconds:
      s = imu.sample()
      g = s["grav"]
      gyro = s["gyro"]
      eul = s["euler"]
      assert isinstance(g, tuple) and isinstance(gyro, tuple)
      assert isinstance(eul, tuple)
      head, roll, pitch = eul
      norm = max((g[0] ** 2 + g[1] ** 2 + g[2] ** 2) ** 0.5, 1e-6)
      # The BNO055 reports the reaction to gravity (+z when level); the
      # policy's projected_gravity points DOWN, so flip it.
      down = to_robot(tuple(-v / norm for v in g))
      gyro = to_robot(gyro)
      c = s["calib"]
      assert isinstance(c, int)
      print(
        f"{down[0]:+5.2f} {down[1]:+5.2f} {down[2]:+5.2f} | "
        f"{gyro[0]:+5.2f} {gyro[1]:+5.2f} {gyro[2]:+5.2f} | "
        f"{roll:+6.1f} {pitch:+6.1f} {head:6.1f} deg | "
        f"cal sys{c >> 6 & 3} gyr{c >> 4 & 3} acc{c >> 2 & 3}",
        flush=True,
      )
      time.sleep(1.0 / args.rate)
  except KeyboardInterrupt:
    pass


if __name__ == "__main__":
  main()
