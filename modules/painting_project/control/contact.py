"""Extend until the roller touches the wall, then keep it pressed evenly while the bar moves.

The wall position is not taken from the camera here but from touch: `touch_x` (x of the roller
axle on the wall) is set at first contact, and corrected all the time while rolling:
too little force -> a bit further out, too much -> a bit back.
"""
import time

from position import to_cartesian, wall_length
from drivers.piston import MAX_M
from drivers.piston import MAX_SPEED as PISTON_SPEED
from drivers.servo import MAX_DEG, MAX_SPEED, MIN_DEG

FORCE = 5.0            # N, how hard to press while painting
GAIN = 0.004           # m/s of correction per N of error
MAX_FIX = 0.02         # m/s, fastest correction
TOUCH_SPEED = 0.03     # m/s, slow approach, so it touches gently
SLOW_BAR = 4.0         # deg/s, bar speed when the wall may be close
DT = 0.02              # s, control step


def _press(servo, piston, touch, touch_x):
    """One correction step. Returns the new touch_x."""
    fix = min(max(GAIN * (FORCE - touch.force), -MAX_FIX), MAX_FIX)
    touch_x += fix * DT
    piston.step_to(wall_length(servo.angle, touch_x), DT)
    return touch_x


def extend_until_touch(servo, piston, touch, furthest=MAX_M):
    """Piston out until the roller touches, but not beyond `furthest` (m). True if it touched."""
    while not touch.touching:
        if piston.length >= min(furthest, MAX_M):
            return False
        piston.step_to(min(piston.length + TOUCH_SPEED * DT, furthest), DT)
        time.sleep(DT)
    touch_x = to_cartesian(servo.angle, piston.length)[0]
    for _ in range(30):                     # settle at the wanted force
        touch_x = _press(servo, piston, touch, touch_x)
        time.sleep(DT)
    return True


def move_bar(servo, piston, touch, target, slow=False):
    """Move the bar to `target` degrees. If the roller is on the wall, or meets it on the way, it
    stays pressed on it. Returns None, or why it stopped early."""
    target = min(max(target, MIN_DEG), MAX_DEG)
    touch_x = to_cartesian(servo.angle, piston.length)[0] if touch.touching else None
    lost = 0.0
    while servo.angle != target:
        step = (SLOW_BAR if slow else MAX_SPEED) * DT
        if touch_x is None and touch.touching:            # met the wall
            touch_x = to_cartesian(servo.angle, piston.length)[0]
        if touch_x is not None:                           # leave the piston time to keep up
            slope = abs(wall_length(servo.angle + 0.5, touch_x) - wall_length(servo.angle - 0.5, touch_x))
            step = min(step, 0.8 * PISTON_SPEED * DT / max(slope, 1e-6))
        ahead = servo.angle + min(max(target - servo.angle, -step), step)
        if touch_x is not None and wall_length(ahead, touch_x) > MAX_M:
            return "the piston is fully out"
        servo.step_to(ahead, DT)
        if touch_x is not None:
            touch_x = _press(servo, piston, touch, touch_x)
            lost = 0.0 if touch.touching else lost + DT
            if lost > 1.5:
                return "lost the wall"
        time.sleep(DT)
    return None
