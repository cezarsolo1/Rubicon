# Painting project

A paint roller on the end of the servo bar (`hardware/parts/star_bar_yoke/`), to paint walls.

`view_painting.py` shows it in MuJoCo on the bench support, without the dog. The wall turns
blue where the roller touches it.

- `.venv/bin/python modules/painting_project/view_painting.py`: strokes up and down by itself
- add `--manual` to move it with the `bar_servo` and `piston` sliders

The piston is two pieces: a fixed tube (the bar, on the servo) and one rod that slides out of
it with the roller on its end. The rod has to fit inside, so the fixed tube is 15 cm longer
than the travel. The bar swings in an arc and the wall is flat, so the piston gets longer as
the bar tilts.

## Folders
- `drivers/servo.py`: moves the bar servo through the ESP32: `up`, `down`, `move_to`, and
  `step_to` for control loops. Angle in degrees, 0 = level, + = up.
- `drivers/piston.py`: the same for the piston: `out`, `back`, `move_to`, `step_to`, in metres.
  Simulation only until a real piston is chosen.
- `drivers/camera.py`: distance and angle of the wall from the OAK-D Lite depth image.
  `drivers/camera_page.py`: the live page with colour, depth and distance, http://localhost:8090.
- `drivers/simulation.py`: `run(program)` runs code that uses the drivers in MuJoCo.
- `control/manual.py`: move the bar with w / s or the arrow keys.
- `control/manual_piston.py`: slide the piston out and in with w / s.
- `control/manual_both.py`: both together, w / s for the bar and d / a for the piston; shows the
  roller position (x, z). On the wall, w / s roll along it and leave paint. Shows the camera distance and the gap in front of the roller.

Run from this folder: `../../.venv/bin/python control/manual.py`. It moves the simulated bar;
`--real` moves the real servo instead (not tried yet).

- `control/position.py`: the maths between (x, z) and servo angle + piston length, explained.
- `control/contact.py`: extend until the roller touches, then keep it pressed at 5 N while it rolls.
- `control/go_to.py`: type a height: `0.5` goes there and extends until it touches, the next height
  rolls there and paints. Also `paint 0 0.7`, `off`, and `0.5 0.05` (stay 5 cm away).
  `--wall 0.1` moves the wall, `--camera-error 0.02` makes the camera wrong, to try that.

## Touch
The camera brings the roller near the wall, the touch sensor (`drivers/touch.py`) finds the wall
itself. In simulation the camera can be 2 cm wrong either way and the strip still has no gaps
(force 1.4-10 N). The real robot needs a small force sensor between piston and roller, e.g. a
load cell with an HX711 board; not chosen yet.

## Camera
OAK-D Lite on its own printed mount (`hardware/parts/oak_mount/`) on top of the servo mount,
20 deg up: the same place on the bench and on the dog. The yoke stays 29 mm clear of it.

- In simulation it finds the wall within about 1 mm, with the bar in view too. That includes random noise,
  but not the constant errors of a real camera; expect 1-2 cm there until it is measured.
- It has no pattern projector, so a plain, evenly painted wall may give little or no depth.
- It needs 0.3 m or more to the wall. With the bar level the roller is just below the picture.
- `go_to.py` uses the measured distance; `manual_both.py` only shows it.

## Result (simulation, guessed parts)

| | |
|---|---|
| Piston travel | 0.5 m |
| Fixed tube | 0.65 m |
| Servo to wall | 0.78 m |
| Painted, above the floor | 6 cm to 1.21 m, 10 cm wide, no gaps |
| One up-and-down | 9 s |
| Force on the wall | 2-6 N |
| Servo torque while painting | 5.1 N*m |
| Servo torque, level, fully out | 5.4 N*m |

- The servo guess for the real robot is 6 N*m, so there is almost no margin; the scene uses 40 N*m.
- The piston does not feel the wall, so it depends on the wall being where it expects (a few mm).
- Tube and rod are perfectly stiff here; real ones bend. The support is fixed to the floor:
  tipping of the 6 kg dog has not been simulated.

## Still to do
- Measure the real roller (width, diameter, handle rod), bar and servo; the numbers at the top
  of `view_painting.py` are guesses.
- Printable holder for the roller on the bar end, with the piston.
- Wall sensing: a force sensor or a short spring between piston and roller.
- On the dog the bar can only go 10 deg down before it hits the front-left hip motor
  (this scene uses 15 deg). Sideways strokes need the dog to move.
