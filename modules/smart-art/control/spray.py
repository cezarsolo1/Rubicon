"""Spray a coloured SVG on the wall, one colour after the other (simulation: opens the MuJoCo window).

  ../../.venv/bin/python control/spray.py                       # drawings/pumpkin.svg
  ../../.venv/bin/python control/spray.py --result              # skip the wait, show the finished wall
  ../../.venv/bin/python control/spray.py my.svg --size 0.3     # largest side 30 cm

Use flat colours and shapes thicker than 12 mm on the wall. Every different colour is one paint
change. Put the shapes in the file from back to front, the background colour first.
"""
import argparse
import math
import sys
import traceback
from pathlib import Path

import numpy as np

import mural
import svg
from draw import MIDDLE, SIZE, place
from plotter import check, follow, order, to_cartesian, travel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from view_spray import LINE, SPEED, rgb  # noqa: E402

PARK = (0.0, 0.75)          # m, where the nozzle waits during a paint change


def paint(servo, piston, nozzle, layers, say=print):
    for i, (colour, lines) in enumerate(layers):
        travel(servo, piston, nozzle, *PARK)
        nozzle.load(colour)
        say(f"colour {i + 1} of {len(layers)}: {colour}, {len(lines)} lines")
        for s in order(lines, to_cartesian(servo.angle, piston.length)):
            travel(servo, piston, nozzle, *s[0])
            nozzle.down()
            follow(servo, piston, s[1:], SPEED, corner=0)     # never stop with the valve open: it drips
            nozzle.up()
    travel(servo, piston, nozzle, *PARK)


def right_colour(shapes, spray):
    """Share of the picture that looks most like the paint it should have."""
    x, z = np.meshgrid(spray.x, spray.z)
    want, colours = mural.target(shapes, LINE, x, z)
    paints = np.array([rgb(c) for c in colours])
    looks = np.linalg.norm(spray.colours[:, :, None] - paints, axis=-1).argmin(-1)
    return (looks == want)[want >= 0].mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", default=Path(__file__).resolve().parents[1] / "drawings/pumpkin.svg")
    ap.add_argument("--size", type=float, default=SIZE, help="largest side, m")
    ap.add_argument("--at", type=float, nargs=2, default=MIDDLE, metavar=("X", "Z"))
    ap.add_argument("--servo-step", type=float, default=0.0, help="deg, smallest step of the servo")
    ap.add_argument("--result", action="store_true", help="show only the finished wall")
    a = ap.parse_args()
    if a.size <= 0 or a.servo_step < 0:
        sys.exit("--size must be more than 0, --servo-step 0 or more")
    try:
        shapes, ignored = svg.shapes(a.file)
    except ValueError as e:
        sys.exit(str(e))
    shapes = [s for s in shapes if s[0] or s[1]]
    if ignored:
        print("not painted:", ", ".join(sorted(ignored)), "(convert text to paths first)")
    if not shapes:
        sys.exit("no coloured shapes found in this file")
    flat = iter(place([s for _, _, strokes in shapes for s in strokes], a.size, a.at))
    shapes = [(f, o, [next(flat) for _ in strokes]) for f, o, strokes in shapes]
    layers, lost = mural.plan(shapes, LINE)
    if lost > 1e-6:
        print(f"{1e4 * lost:.1f} cm2 is too thin for the spray and is left out; try a bigger --size")
    why = check([s for _, lines in layers for s in lines])
    if why:
        sys.exit(f"the picture does not fit: {why}. Try a smaller --size or another --at")
    metres = sum(math.dist(p, q) for _, lines in layers for s in lines for p, q in zip(s, s[1:]))
    print(f"{len(layers)} colours, {metres:.0f} m of spraying, at least {metres / SPEED / 60:.0f} minutes")

    def program(servo, piston, nozzle, spray):
        try:
            paint(servo, piston, nozzle, layers)
            print(f"done: {100 * right_colour(shapes, spray):.0f} % of the picture has the right colour")
        except Exception:
            traceback.print_exc()

    from drivers.simulation import run
    run(program, result=a.result, servo_step=a.servo_step, area=(*a.at, a.size))


if __name__ == "__main__":
    main()
