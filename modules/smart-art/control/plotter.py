"""Move the pen over the wall: turns (x, z) points into bar tilt and piston length.

The bar points up from the dog's back and tilts sideways like a metronome. Seen from behind the
dog, looking at the wall, x = to the right and z = up, in metres from the servo axis:

               z
               |   / pen (x, z)
               |  /
               |a/ R          R     = sqrt(x^2 + z^2)   -> piston = R - 0.731 m
               |/             angle = atan2(x, z)       -> servo, 0 = straight up, + = right
             servo ---- x

It is atan2(x, z), not (z, x), because the angle is counted from straight up. The bar's centre line
runs 2.8 mm left of the servo axis; the functions below include that.
The pen reaches a fan from 0.73 to 1.23 m, 45 degrees to each side.
"""
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2] / "painting_project/control"))
from drivers.piston import MAX_M  # noqa: E402
from drivers.piston import MAX_SPEED as PISTON_SPEED  # noqa: E402
from drivers.servo import MAX_SPEED as SERVO_SPEED  # noqa: E402
from position import BAR_OFFSET, SHORTEST  # noqa: E402  (same bar as the painting project)

MAX_TILT = 45.0            # deg, each side
DT = 0.02                  # s, control step
SPEED = 0.05               # m/s of the pen on the wall
CORNER_DEG = 20            # stop a moment at corners sharper than this, so they stay sharp
SETTLE = 0.2               # s


def to_cartesian(deg, length):
    """Bar tilt and piston length -> (x, z) of the pen."""
    a, r = math.radians(deg), SHORTEST + length
    return (r * math.sin(a) - BAR_OFFSET * math.cos(a),
            r * math.cos(a) + BAR_OFFSET * math.sin(a))


def to_polar(x, z):
    """(x, z) of the pen -> bar tilt (deg) and piston length (m)."""
    r = math.hypot(x, z)
    angle = math.atan2(x, z) + math.asin(BAR_OFFSET / r)
    return math.degrees(angle), math.sqrt(r**2 - BAR_OFFSET**2) - SHORTEST


def problem(x, z):
    """Why the pen cannot get to this point, or None."""
    if math.hypot(x, z) < 0.1:
        return "too close to the servo"
    deg, length = to_polar(x, z)
    if abs(deg) > MAX_TILT:
        return f"the bar would need {deg:.0f} deg, it can do -{MAX_TILT:.0f} to {MAX_TILT:.0f}"
    if length < 0:
        return f"{-100 * length:.1f} cm too close to the servo"
    if length > MAX_M:
        return f"{100 * (length - MAX_M):.1f} cm too far"
    return None


def between(a, b, step=0.005):
    """Points on the line from a to b, without a."""
    n = max(1, math.ceil(math.dist(a, b) / step))
    return [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(1, n + 1)]


def check(strokes):
    """First problem anywhere on the drawing, or None. A straight line can also be too close in its middle."""
    for s in strokes:
        for p in [s[0]] + [q for a, b in zip(s, s[1:]) for q in between(a, b)]:
            if problem(*p):
                return problem(*p)
    return None


def travel(servo, piston, pen, x, z):
    """Pen up, then servo and piston together to (x, z)."""
    pen.up()
    deg, length = to_polar(x, z)
    deg0, length0 = servo.angle, piston.length
    # Ease in and out (3s^2 - 2s^3), so the long bar does not swing; its top speed is 1.5 x average.
    seconds = 1.6 * max(abs(deg - deg0) / SERVO_SPEED, abs(length - length0) / PISTON_SPEED, 0.05)
    n = math.ceil(seconds / DT)
    for i in range(1, n + 1):
        s = 3 * (i / n)**2 - 2 * (i / n)**3
        servo.step_to(deg0 + s * (deg - deg0), DT)
        piston.step_to(length0 + s * (length - length0), DT)
        time.sleep(DT)
    time.sleep(SETTLE)


def follow(servo, piston, points, speed=SPEED, corner=SETTLE):
    """Straight lines through the points from where the pen is now. corner: s to stop at sharp corners."""
    at, heading = to_cartesian(servo.angle, piston.length), None
    for goal in points:
        if math.dist(at, goal) < 1e-6:
            continue
        way = math.atan2(goal[1] - at[1], goal[0] - at[0])
        if heading is not None and abs(math.remainder(way - heading, math.tau)) > math.radians(CORNER_DEG):
            time.sleep(corner)
        heading = way
        while at != goal:
            left, step = math.dist(at, goal), speed * DT
            while True:                    # slow down if the servo or the piston cannot keep up
                f = min(1, step / left)
                new = goal if f == 1 else (at[0] + (goal[0] - at[0]) * f, at[1] + (goal[1] - at[1]) * f)
                deg, length = to_polar(*new)
                over = max(abs(deg - servo.angle) / (SERVO_SPEED * DT),
                           abs(length - piston.length) / (PISTON_SPEED * DT))
                if over <= 1.0001:
                    break
                step = min(step, left) * 0.95 / over
            servo.step_to(deg, DT)
            piston.step_to(length, DT)
            at = new
            time.sleep(DT)


def order(strokes, start):
    """Nearest stroke first (from either end), to travel less with the pen up."""
    left, out, at = list(strokes), [], start
    while left:
        i, back = min(((i, b) for i in range(len(left)) for b in (0, 1)),
                      key=lambda c: math.dist(at, left[c[0]][-c[1]]))
        s = left.pop(i)
        out.append(s[::-1] if back else s)
        at = out[-1][-1]
    return out


def draw(servo, piston, pen, strokes, speed=SPEED, progress=lambda done, n: None):
    strokes = order(strokes, to_cartesian(servo.angle, piston.length))
    for i, s in enumerate(strokes):
        travel(servo, piston, pen, *s[0])
        pen.down()
        follow(servo, piston, s[1:], speed)
        time.sleep(SETTLE)
        pen.up()
        progress(i + 1, len(strokes))
