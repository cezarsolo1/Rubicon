"""Move the pen by hand with the keys (simulation: opens the MuJoCo window).

  ../../.venv/bin/python control/jog.py

Click the terminal first. Keys: w / s = up / down, a / d = left / right, space = pen down / up,
+ / - = bigger / smaller step, q = quit.
"""
import os
import sys
import termios
import traceback
import tty

from plotter import check, follow, to_cartesian
from manual import read_key  # the painting project's

MOVES = {"w": (0, 1), "s": (0, -1), "a": (-1, 0), "d": (1, 0)}


def keys(servo, piston, pen, ink):
    follow(servo, piston, [(0.0, 0.85)])          # away from the edge of the fan
    step, note = 0.02, ""
    print("w/s = up/down, a/d = left/right, space = pen, +/- = step, q = quit")
    while True:
        x, z = to_cartesian(servo.angle, piston.length)
        print(f"\rx {x:.3f}  z {z:.3f}  bar {servo.angle:5.1f} deg  piston {100 * piston.length:4.1f} cm  "
              f"pen {'DOWN' if pen.is_down else 'up  '}  step {100 * step:.0f} cm  {note:52}", end="", flush=True)
        key, note = read_key(), ""
        if key in ("q", ""):
            break
        if key == " ":
            pen.up() if pen.is_down else pen.down()
        elif key in ("+", "="):
            step = min(step + 0.01, 0.10)
        elif key == "-":
            step = max(step - 0.01, 0.01)
        elif key in MOVES:
            goal = x + MOVES[key][0] * step, z + MOVES[key][1] * step
            note = check([[(x, z), goal]]) or ""
            if not note:
                follow(servo, piston, [goal])


def main():
    from drivers.simulation import run
    terminal = termios.tcgetattr(sys.stdin)

    def program(*parts):
        code = 0
        try:
            keys(*parts)
        except BaseException:
            traceback.print_exc()
            code = 1
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, terminal)
        print(flush=True)
        os._exit(code)                            # q also closes the MuJoCo window

    tty.setcbreak(sys.stdin)
    try:
        run(program)
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, terminal)


if __name__ == "__main__":
    main()
