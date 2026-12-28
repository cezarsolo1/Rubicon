"""Run a program that uses the servo, piston and pen drivers in the MuJoCo plotter scene.

    run(program)                     # program(servo, piston, pen, ink)
    run(program, area=(x, z, size))  # program(servo, piston, nozzle, spray): paints that square

ink.lines and spray.colours are what really got on the wall.
"""
import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import view_plotter  # noqa: E402
import view_spray  # noqa: E402
from drivers.nozzle import Nozzle  # noqa: E402
from drivers.pen import Pen  # noqa: E402
from drivers.piston import Piston  # noqa: E402
from drivers.servo import Servo  # noqa: E402

PISTON_DELAY = 0.029       # s, the simulated bar trails its command by this much more than the piston


def make(servo_step=0.0, area=None):
    """servo_step (deg): the servo can only stop at multiples of this, like a cheap one."""
    limit = view_plotter.MAX_TILT
    servo, piston, pen, ink = Servo(low=-limit, high=limit), Piston(), Pen(), None
    if area:
        m, d = view_spray.build(area)
        pen = Nozzle()
        ink = view_spray.Spray(m, pen, area)
    else:
        m, d = view_plotter.build()
        ink = view_plotter.Ink(m)
    servo.wait = piston.wait = pen.wait = True
    bar_id, piston_id, pen_id = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
                                 for n in ("bar_servo", "piston", "pen"))

    def follow(m, d):
        deg = round(servo.angle / servo_step) * servo_step if servo_step else servo.angle
        d.ctrl[bar_id] = np.radians(deg)
        d.ctrl[piston_id] += (piston.length - d.ctrl[piston_id]) * m.opt.timestep / PISTON_DELAY
        if pen_id >= 0:
            d.ctrl[pen_id] = view_plotter.LIFT + view_plotter.PRESS if pen.is_down else 0
        ink(m, d)

    return m, d, (servo, piston, pen, ink), follow


def _without_window(program, m, d, parts):
    """Run the program as fast as the computer can: every sleep moves the simulation on instead."""
    real = time.sleep

    def sleep(seconds):
        for _ in range(round(seconds / m.opt.timestep)):
            mujoco.mj_step(m, d)

    time.sleep = sleep
    try:
        program(*parts)
    finally:
        time.sleep = real


def run(program, result=False, **scene):
    """Open the window and run the program next to it. Returns when the window is closed.

    result=True: run it first, much faster than real time, then show the finished wall."""
    import mujoco.viewer
    m, d, parts, follow = make(**scene)
    mujoco.set_mjcb_control(follow)
    try:
        if result:
            _without_window(program, m, d, parts)
        else:
            threading.Thread(target=program, args=parts, daemon=True).start()
        mujoco.viewer.launch(m, d)       # has to be on the main thread on macOS
    finally:
        mujoco.set_mjcb_control(None)
