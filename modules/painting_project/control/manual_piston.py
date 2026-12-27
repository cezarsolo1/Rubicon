"""Slide the piston out and in with the w and s keys, in simulation. The bar stays level.

  ../../.venv/bin/python control/manual_piston.py

Click the terminal before pressing keys: they are read there, not in the MuJoCo window.

Keys: w = out, s = in (arrows work too), + / - = bigger / smaller step, 0 = fully in, q = quit.
"""
from manual import read_key, simulate   # manual.py also makes the drivers folder importable
from drivers.piston import MAX_M


def keys(piston):
    """Read keys and move the piston until q."""
    step = 5     # cm
    print(f"w = out, s = in, +/- = step size, 0 = fully in, q = quit   (0 to {100 * MAX_M:g} cm)")
    while True:
        print(f"\rpiston {100 * piston.length:5.1f} cm   step {step} cm   ", end="", flush=True)
        key = read_key()
        if key in ("q", ""):
            break
        if key == "w":
            piston.out(step / 100)
        elif key == "s":
            piston.back(step / 100)
        elif key == "0":
            piston.move_to(0)
        elif key in ("+", "="):
            step = min(step + 1, 20)
        elif key == "-":
            step = max(step - 1, 1)


if __name__ == "__main__":
    simulate(keys, "piston")
