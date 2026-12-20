# Control

The software that runs the robot: it reads the sensors, runs the walking policy and sends
commands to the motors.

- `deploy/`: the programs you start to make the robot stand and walk (or the same in sim).
- `policy/`: the trained walking policies, one folder per training round.
- `motors/`: RS00 motor and CAN bus tools.
- `imu/`: BNO055 orientation sensor readout.
- `camera/`: OAK-D Lite camera stream.
- `REQUIREMENTS.md`: what the full control system must do (draft).
