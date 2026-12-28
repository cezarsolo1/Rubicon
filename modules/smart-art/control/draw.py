"""Draw an SVG file on the wall (simulation: opens the MuJoCo window).

  ../../.venv/bin/python control/draw.py                         # drawings/house.svg
  ../../.venv/bin/python control/draw.py my.svg --size 0.25      # largest side 25 cm
  ../../.venv/bin/python control/draw.py my.svg --servo-step 0.3 # as if the servo moved in 0.3 deg steps

--at X Z is the middle of the drawing: metres to the right of the servo axis, and above it. The window stays open when
the drawing is finished.
"""
import argparse
import math
import sys
import traceback
from pathlib import Path

import numpy as np

import svg
from plotter import SPEED, check, draw, travel

MIDDLE, SIZE = (0.0, 0.955), 0.42      # m, about the largest square that fits in the fan


def place(strokes, size, middle):
    """Scale the drawing so its largest side is `size`, put it round `middle`, and turn y up."""
    p = np.array([q for s in strokes for q in s])
    low, high = p.min(0), p.max(0)
    k, centre = size / max(high - low), (low + high) / 2
    return [[(float(middle[0] + k * (x - centre[0])), float(middle[1] - k * (y - centre[1]))) for x, y in s]
            for s in strokes]


def _far(points, segments):
    """Distance from each point to the nearest segment."""
    a, b = np.array([s[0] for s in segments]), np.array([s[1] for s in segments])
    ab, out = b - a, []
    for p in points:
        t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab**2).sum(1), 1e-12), 0, 1)
        out.append(np.hypot(*(a + t[:, None] * ab - p).T).min())
    return np.array(out)


def compare(strokes, lines):
    """Ink against the drawing: (average, worst) ink error, and the largest missing bit (m)."""
    wanted = [s for st in strokes for s in zip(st, st[1:])]
    off = _far(np.array([q for _, q in lines]), wanted)
    corners = np.array([q for st in strokes for q in st])
    return off.mean(), off.max(), _far(corners, lines).max()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", default=Path(__file__).resolve().parents[1] / "drawings/house.svg")
    ap.add_argument("--size", type=float, default=SIZE, help="largest side, m")
    ap.add_argument("--at", type=float, nargs=2, default=MIDDLE, metavar=("X", "Z"))
    ap.add_argument("--speed", type=float, default=SPEED, help="pen speed, m/s")
    ap.add_argument("--servo-step", type=float, default=0.0, help="deg, smallest step of the servo")
    a = ap.parse_args()
    if a.size <= 0 or a.speed <= 0 or a.servo_step < 0:
        sys.exit("--size and --speed must be more than 0, --servo-step 0 or more")
    strokes, ignored = svg.read(a.file)
    if ignored:
        print("not drawn:", ", ".join(sorted(ignored)), "(convert text to paths first)")
    if not strokes:
        sys.exit("no lines found in this file")
    strokes = place(strokes, a.size, a.at)
    why = check(strokes)
    if why:
        sys.exit(f"the drawing does not fit: {why}. Try a smaller --size or another --at")
    metres = sum(math.dist(p, q) for s in strokes for p, q in zip(s, s[1:]))
    print(f"{len(strokes)} strokes, {metres:.1f} m of line")

    def program(servo, piston, pen, ink):
        try:
            draw(servo, piston, pen, strokes, a.speed,
                 lambda i, n: print(f"\rstroke {i} of {n} ", end="", flush=True))
            if ink.lines:
                mean, worst, missing = compare(strokes, ink.lines)
                print(f"\ndone. Line is off by {1000 * mean:.1f} mm on average, {1000 * worst:.1f} mm at worst; "
                      f"largest missing bit {1000 * missing:.1f} mm")
            travel(servo, piston, pen, 0.0, 0.75)      # out of the way
        except Exception:
            traceback.print_exc()

    from drivers.simulation import run
    run(program, servo_step=a.servo_step)


if __name__ == "__main__":
    main()
