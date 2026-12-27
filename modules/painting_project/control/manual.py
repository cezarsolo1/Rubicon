"""Move the bar servo up and down with the arrow keys.

  ../../.venv/bin/python control/manual.py           # simulation: opens the MuJoCo window
  ../../.venv/bin/python control/manual.py --real    # moves the real servo

Click the terminal before pressing keys: they are read there, not in the MuJoCo window.

Keys: up / down arrow (or w / s) = move one step, + / - = bigger / smaller step,
      0 = level, q = quit.
"""
import argparse
import os
import sys
import termios
import traceback
import tty
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drivers.servo import MAX_DEG, MIN_DEG, Servo  # noqa: E402

ARROWS = {"\x1b[A": "w", "\x1b[B": "s", "\x1bOA": "w", "\x1bOB": "s"}


def read_key():
    termios.tcflush(sys.stdin, termios.TCIFLUSH)   # forget keys pressed while moving
    key = sys.stdin.read(1)
    if key == "\x1b":                      # an arrow arrives as three characters
        key = ARROWS.get(key + sys.stdin.read(2))
    return key


def keys(servo):
    """Read keys and move the servo until q."""
    step = 5
    print(f"up/down arrows = move, +/- = step size, 0 = level, q = quit   ({MIN_DEG:g} to {MAX_DEG:g} deg)")
    while True:
        print(f"\rbar {servo.angle:6.1f} deg   step {step} deg   ", end="", flush=True)
        key = read_key()
        if key in ("q", ""):
            break
        if key == "w":
            servo.up(step)
        elif key == "s":
            servo.down(step)
        elif key == "0":
            servo.move_to(0)
        elif key in ("+", "="):
            step = min(step + 1, 20)
        elif key == "-":
            step = max(step - 1, 1)


def simulate(program, *parts, typing=False, **scene):
    """Run program(parts...) on the terminal's keys with the MuJoCo window open.

    typing=True: whole lines instead of single keys. scene: see drivers/simulation.py."""
    from drivers.simulation import run
    terminal = termios.tcgetattr(sys.stdin)

    def restore():
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, terminal)
        print()

    def in_thread(*drivers):
        code = 0
        try:
            program(*drivers)
        except BaseException:
            traceback.print_exc()
            code = 1
        restore()
        sys.stdout.flush()
        os._exit(code)                      # q also closes the MuJoCo window

    if not typing:
        tty.setcbreak(sys.stdin)            # react to each key without Enter
    try:
        run(in_thread, *parts, **scene)
    except KeyboardInterrupt:
        pass
    finally:
        restore()


def real(port):
    if input("The servo jumps to level when connecting. Bar clear? Type yes: ") != "yes":
        return
    servo = Servo(True, port)
    terminal = termios.tcgetattr(sys.stdin)
    try:
        tty.setcbreak(sys.stdin)
        keys(servo)
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, terminal)
        servo.close()
        print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", action="store_true", help="move the real servo instead of the simulation")
    ap.add_argument("--port", help="ESP32 serial port, if it is not found by itself")
    a = ap.parse_args()
    if a.real:
        real(a.port)
    else:
        simulate(keys, "servo")


if __name__ == "__main__":
    main()
