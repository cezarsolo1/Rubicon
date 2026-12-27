"""Type a height and the roller goes there, using the wall distance from the camera. Simulation.

  ../../.venv/bin/python control/go_to.py               # wall in its normal place
  ../../.venv/bin/python control/go_to.py --wall 0.10          # wall 10 cm further away
  ../../.venv/bin/python control/go_to.py --camera-error 0.02  # camera reads 2 cm too much

Type in the terminal (heights in metres from the servo axis, + = up):
  0.5            go to height 0.5 and extend until the roller touches the wall.
                 If it is already on the wall, it rolls there and paints on the way
  paint 0 0.7    touch at height 0, paint up to 0.7, come off the wall
  off            come off the wall
  0.5 0.05       go to height 0.5 but stay 5 cm in front of the wall
  q              quit

The camera brings the roller close; the touch sensor finds the wall itself.
"""
import argparse
import time

from manual import simulate             # manual.py also makes the drivers folder importable
from contact import DT, extend_until_touch, move_bar
from position import ROLLER_R, SHORTEST, to_cartesian, to_polar, wall_x
from drivers.piston import MAX_M
from drivers.piston import MAX_SPEED as PISTON_SPEED
from drivers.servo import MAX_DEG, MAX_SPEED, MIN_DEG

GAP = 0.03       # m, where to start feeling for the wall: more than the camera can be wrong


def problem(deg, length):
    """Why this position cannot be reached, or None."""
    if not MIN_DEG <= deg <= MAX_DEG:
        return f"the bar would need {deg:.0f} deg, it can do {MIN_DEG:g} to {MAX_DEG:g}"
    if length > MAX_M:
        return f"too far: the piston would need {100 * length:.0f} cm, it has {100 * MAX_M:g}"
    if length < -0.0005:
        return f"too close to the servo by {-100 * length:.1f} cm, even with the piston fully in"
    return None


def go(servo, piston, touch, x, z, stop_on_touch=True):
    """Move the roller in a straight line to (x, z). Stops if it touches the wall on the way."""
    x0, z0 = to_cartesian(servo.angle, piston.length)
    done = 0.0                                     # 0 = start, 1 = there
    while done < 1:
        step = min(0.02, 1 - done)
        for _ in range(3):                         # shorten the step until both parts can follow
            deg, length = to_polar(x0 + (x - x0) * (done + step), z0 + (z - z0) * (done + step))
            need = max(abs(deg - servo.angle) / (MAX_SPEED * DT),
                       abs(max(length, 0) - piston.length) / (PISTON_SPEED * DT))
            if need > 1:
                step *= 0.98 / need
        done += step
        servo.step_to(deg, DT)
        piston.step_to(length, DT)
        time.sleep(DT)
        if stop_on_touch and touch.touching:
            return
    deg, length = to_polar(x, z)
    servo.move_to(deg)
    piston.move_to(length)


def in_front(distance, z):
    """x to wait at in front of the wall: GAP away, or as far back as the piston allows."""
    nearest = max(SHORTEST**2 - z**2, 0) ** 0.5 + 0.001
    return max(wall_x(distance, GAP), nearest)


def off(servo, piston, touch, distance):
    """Straight back from the wall."""
    x, z = to_cartesian(servo.angle, piston.length)
    go(servo, piston, touch, min(in_front(distance, z), x), z, stop_on_touch=False)


def touch_at(servo, piston, touch, distance, z):
    """Get the roller on the wall at height z, rolling there if it is already on it."""
    if not touch.touching:
        go(servo, piston, touch, in_front(distance, z), z)
        if not extend_until_touch(servo, piston, touch):
            return "fully out and no wall felt"
    for _ in range(2):                    # the second time corrects the last few mm
        x = to_cartesian(servo.angle, piston.length)[0]
        why = move_bar(servo, piston, touch, to_polar(x, z)[0])
        if why:
            return why
    return None


def program(servo, piston, camera, touch):
    while camera.count < 2:
        time.sleep(0.1)
    print("Type a height like 0.5 to touch the wall there, or: paint 0 0.7, off, q")
    while (line := input("> ").strip()) != "q":
        words = line.split()
        painting = words[:1] == ["paint"]
        try:
            numbers = [] if line == "off" else [float(w) for w in words[painting:]]
            assert line == "off" or len(numbers) in ((2,) if painting else (1, 2))
            assert painting or len(numbers) < 2 or numbers[1] >= 0
        except (ValueError, AssertionError):
            print("use: 0.5   or   paint 0 0.7   or   off   or   0.5 0.05   or   q")
            continue
        wall = camera.wall
        if wall is None:
            print("the camera sees no wall, not moving")
            continue
        hover = len(numbers) == 2 and not painting
        heights = numbers[:1] if hover else numbers
        points = [(wall_x(wall.distance, numbers[1] if hover else 0), z) for z in heights]
        why = next(filter(None, (problem(*to_polar(*p)) for p in points)), None)
        if why:
            print("cannot get there:", why)
            continue
        if line == "off" or hover or painting:
            off(servo, piston, touch, wall.distance)
        if hover:
            go(servo, piston, touch, *points[0])
        for z in [] if hover else heights:
            why = why or touch_at(servo, piston, touch, wall.distance, z)
        x, z = to_cartesian(servo.angle, piston.length)
        if touch.touching:
            print(f"TOUCHING with {touch.force:.1f} N at height {z:.3f}: wall felt at "
                  f"{x + ROLLER_R:.3f} m, camera said {wall.distance:.3f} m")
        if painting:
            off(servo, piston, touch, wall.distance)
        if why:
            print("stopped:", why)
        x, z = to_cartesian(servo.angle, piston.length)
        print(f"bar {servo.angle:.1f} deg, piston {100 * piston.length:.1f} cm, roller x {x:.3f}, z {z:.3f}, "
              f"{'on the wall' if touch.touching else 'in the air'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wall", type=float, default=0.0, help="move the wall this many metres further away")
    ap.add_argument("--camera-error", type=float, default=0.0, help="metres added to what the camera measures")
    a = ap.parse_args()
    if not 0 <= a.wall <= 0.4:
        ap.error("--wall must be 0 to 0.4")
    simulate(program, "servo", "piston", "camera", "touch", typing=True, wall=a.wall,
             camera_error=a.camera_error)
