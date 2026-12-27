"""Run a program that uses the servo driver in the MuJoCo painting scene.

    from drivers.simulation import run

    def program(servo):        # the same calls as on the real servo
        servo.move_to(30)
        servo.move_to(0)

    run(program)

run(program, "piston") gives the program the piston instead, and run(program, "servo", "piston")
gives it both; add "camera" for the wall distance and the live
page, and "touch" for the force on the roller. A part that is not asked for stays still: bar level, piston in. With only the
piston, the wall is moved back 1 m so the roller has room. The wall turns blue where the roller
touches it; Reset in the MuJoCo window cleans it.
"""
import copy
import sys
import threading
import webbrowser
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import view_painting  # noqa: E402
from drivers.camera import HEIGHT, WIDTH, Camera, add_noise  # noqa: E402
from drivers.camera_page import serve  # noqa: E402
from drivers.piston import Piston  # noqa: E402
from drivers.servo import Servo  # noqa: E402
from drivers.touch import Touch  # noqa: E402


# The simulated bar trails its command by 0.050 s and the piston by 0.021 s. Delaying the piston by
# the difference keeps the two in step, so the roller stays on the wall while both move.
PISTON_DELAY = 0.029


def make(*parts, wall=0.0, camera_error=0.0):
    """Scene, the drivers asked for, and the callback that makes the simulation follow them."""
    parts = parts or ("servo",)
    m, d = view_painting.build(wall_error=1.0 if parts == ("piston",) else wall)
    drivers = {"servo": Servo(), "piston": Piston(), "camera": Camera(error=camera_error),
               "touch": Touch()}
    drivers["servo"].wait = drivers["piston"].wait = True
    bar, piston = m.actuator("bar_servo").id, m.actuator("piston").id

    paint = view_painting.Painter(m, manual=True)      # manual: only colours the wall

    wall_id, roller_id, force = m.geom("wall").id, m.geom("roller").id, np.zeros(6)
    touch = drivers["touch"]

    def follow(m, d):
        push = 0.0
        for i in range(d.ncon):
            if {d.contact[i].geom1, d.contact[i].geom2} == {wall_id, roller_id}:
                mujoco.mj_contactForce(m, d, i, force)
                push += force[0]
        touch.force += (push - touch.force) * m.opt.timestep / 0.03       # smoothed, like a real sensor
        d.ctrl[bar] = np.radians(drivers["servo"].angle)
        d.ctrl[piston] += (drivers["piston"].length - d.ctrl[piston]) * m.opt.timestep / PISTON_DELAY
        if d.time > 0.5:                 # the scene starts with the roller just on the wall
            paint(m, d)

    return m, d, [drivers[p] for p in parts], follow


def look(m, d, camera, stop):
    """Camera thread: about 5 pictures a second from a copy of the scene."""
    mine, data = copy.copy(m), mujoco.MjData(m)
    rng = np.random.default_rng()
    with mujoco.Renderer(mine, HEIGHT, WIDTH) as r:
        while not stop.is_set():
            data.qpos[:] = d.qpos
            mine.geom_rgba[:] = m.geom_rgba          # fresh paint
            mujoco.mj_kinematics(mine, data)
            mujoco.mj_camlight(mine, data)
            r.update_scene(data, "oak_rgb")
            picture = r.render().copy()
            r.enable_depth_rendering()
            r.update_scene(data, "oak_rgb")
            depth = add_noise(r.render(), rng)
            r.disable_depth_rendering()
            camera.update(picture, depth)
            stop.wait(0.2)


def run(program, *parts, **scene):
    """Open the window and run the program next to it. Returns when the window is closed.

    scene: wall = metres to move the wall further away, camera_error = metres the camera is wrong."""
    import mujoco.viewer
    m, d, drivers, follow = make(*parts, **scene)
    mujoco.set_mjcb_control(follow)
    stop = threading.Event()
    if "camera" in parts:
        camera = drivers[parts.index("camera")]
        threading.Thread(target=look, args=(m, d, camera, stop), daemon=True).start()
        page = serve(camera, drivers[parts.index("touch")] if "touch" in parts else Touch())
        print(f"Camera page: {page}" if page else "Camera page not started: port 8090 is in use")
        if page:
            webbrowser.open(page)
    threading.Thread(target=program, args=drivers, daemon=True).start()
    try:
        mujoco.viewer.launch(m, d)       # has to be on the main thread on macOS
    finally:
        stop.set()
        mujoco.set_mjcb_control(None)
