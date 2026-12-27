"""Move the bar and the piston together from the keyboard, in simulation.

  ../../.venv/bin/python control/manual_both.py

Click the terminal before pressing keys: they are read there, not in the MuJoCo window.

Keys: w / s = bar up / down, d / a = piston out / in, 0 = piston in and bar level, q = quit.
The piston goes out until the touch sensor feels the wall. From then on w / s roll the roller along
the wall and paint, with the piston keeping an even pressure, until a pulls it off.
The camera distance is shown here and on the page http://localhost:8090.
Shows where the roller is: x = forward, z = up, in metres from the servo axis.
"""
import time

from manual import read_key, simulate   # manual.py also makes the drivers folder importable
from drivers.piston import MAX_M
from contact import extend_until_touch, move_bar
from position import ROLLER_R, to_cartesian

STEP_DEG, STEP_M = 5, 0.05


def camera_text(camera, x):
    """Wall distance and the gap left in front of the roller, from the camera."""
    if camera.wall is None:
        return "camera sees no wall   "
    gap = max(camera.wall.distance - x - ROLLER_R, 0)      # 0 = touching
    return f"wall {camera.wall.distance:.3f}  gap {100 * gap:4.1f} cm"


def keys(servo, piston, camera, touch):
    """Read keys and move both parts until q."""
    print("w/s = bar up/down, d/a = piston out/in, 0 = back to start, q = quit")
    while True:
        count = camera.count
        for _ in range(20):        # wait up to 1 s for a picture taken after the move
            if camera.count >= count + 2:
                break
            time.sleep(0.05)
        x, z = to_cartesian(servo.angle, piston.length)
        state = f"TOUCH {touch.force:.0f} N" if touch.touching else ""
        print(f"\rbar {servo.angle:5.1f}  piston {100 * piston.length:4.1f} cm  x {x:.3f}  z {z:6.3f}  "
              f"{camera_text(camera, x)}  {state:9}", end="", flush=True)
        key = read_key()
        if key in ("q", ""):
            break
        if key == "0":
            piston.move_to(0)      # in first, so the roller is off the wall
            servo.move_to(0)
        elif key in ("w", "s"):
            step = STEP_DEG if key == "w" else -STEP_DEG
            close = camera.wall is None or camera.wall.distance - x - ROLLER_R < 0.06
            move_bar(servo, piston, touch, servo.angle + step, slow=close)
        elif key == "d":
            extend_until_touch(servo, piston, touch, piston.length + STEP_M)
        elif key == "a":
            piston.back(STEP_M)


if __name__ == "__main__":
    simulate(keys, "servo", "piston", "camera", "touch")
