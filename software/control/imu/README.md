# IMU

Bosch BNO055 orientation sensor on the Jetson's I²C bus.

- `imu_watch.py`: live readout about 10 times a second, in the walking policy's terms
  (which way is down, rotation rate) plus roll / pitch / heading. Standard library only.
  On the Jetson: `python3 imu_watch.py [--bus 7] [--addr 0x29] [--axes x,y,z]`.
