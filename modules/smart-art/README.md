# Smart art

A pen plotter for walls, on the dog (simulation only). The dog stands facing the wall. The bar points
up from its back and tilts left and right like a metronome (servo), the piston sets how far up the pen
is, and a tiny servo at the tip lifts the pen.

    cd modules/smart-art
    ../../.venv/bin/python control/draw.py                      # draws drawings/house.svg
    ../../.venv/bin/python control/draw.py my.svg --size 0.3    # largest side 30 cm
    ../../.venv/bin/python control/jog.py                       # move the pen with the keys

    ../../.venv/bin/python control/spray.py                     # sprays drawings/pumpkin.svg in 4 colours
    ../../.venv/bin/python control/spray.py --result            # the same, straight to the finished wall

- `view_plotter.py`: the MuJoCo scene with the pen.
- `control/plotter.py`: (x, z) on the wall -> bar tilt and piston length (maths at the top), and drawing.
- `control/svg.py`: reads SVG outlines. Text must be converted to paths first; fills are ignored.
- `view_spray.py`, `drivers/nozzle.py`: spray nozzle instead of the pen (below).
- `control/mural.py`: splits a coloured SVG into paints and plans the spray lines; `control/spray.py` runs it.
- `drivers/pen.py`: pen lift. The servo and piston drivers are the ones in `../painting_project/drivers`.

Reach: 0.73 to 1.23 m from the servo, 45 deg to each side; the largest square is about 45 cm.

## Spray
Only the nozzle and its valve are at the tip (0.2 kg guess); the paint pot and compressor stand on the
ground, with an air hose and a paint hose up the bar. One colour at a time, the dog stays where it is while
the hose is rinsed. Use flat colours and shapes thicker than 12 mm, background first in the file.

The pumpkin (42 cm, 4 colours) takes about 6 minutes of painting in simulation, without real rinsing time.
With 0.3 deg servo steps it looks the same: soft 12 mm lines hide what a pen shows.
Fully out, the arm with hoses needs 2.9 N*m at 30 deg tilt and 4.0 at 45; the weight shifts 4 and 6 cm sideways
(feet at 11.6 cm).

Guesses to replace after spraying by hand on cardboard, all at the top of `view_spray.py`: distance (10 cm),
line width (12 mm), speed (8 cm/s) and cover, nozzle and hose weight. Not simulated: drips, paint mist, wind,
hoses pulling, or lining up a bigger mural from several places.

## On the robot
- **New servo mount needed**, not designed yet (yellow blocks in the scene): same saddle place on the
  tubes, servo on the centre line, shaft forward. The yoke fits as printed.
- The camera sat on the old mount and needs a new place.
- **Servo precision** decides the quality: `--servo-step 0.3` shows a servo that moves in 0.3 deg steps
  (up to 2.5 mm off, wobbly lines). 1 deg is about 2 cm at the far end.
- The dog is fixed in this simulation: swaying and tipping are not simulated. Not included either: finding
  the wall and standing straight in front of it, and bending of the bar.
- Servo, piston, pen and mount numbers are guesses.
