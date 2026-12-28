# Modules

Add-on modules that attach to the dog, each with its model and tools.

- `ro-arm/`: RoArm-M2-S arm on the front of the dog: MuJoCo model, URDF and meshes;
  `view.py` opens it.
- `painting_project/`: paint roller on the end of the servo bar; `view_painting.py` paints a
  wall with it in MuJoCo.
- `smart-art/`: pen plotter for walls on the same bar and piston, pointing up from the dog's back;
  draws SVG files in MuJoCo.
- `servo_keyboard_control.py`: drive a servo through the ESP32 over serial from the
  keyboard (`+` / `-`, `a90` = angle, `u1600` = pulse width, `q` = quit).
