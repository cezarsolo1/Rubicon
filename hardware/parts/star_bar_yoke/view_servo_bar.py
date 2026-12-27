"""Bench view: only the servo mount, fixed on a support, with the servo, yoke and bar.

The parts and positions are the ones of the full build (software/sim/models/view_full_build.py).
The support is a stand-in, not a printed part: two 25 mm tubes like the dog's, on two plates.
Move the bar with the `bar_servo` slider (rad, 0 = level, + = up).

Usage: .venv/bin/python hardware/parts/star_bar_yoke/view_servo_bar.py
"""
import sys
import tempfile
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "software/sim/models"))
import view_full_build as fb  # noqa: E402

ut = fb.ut
HEIGHT = 0.20                     # m, body centre above the floor
GREEN, STEEL = [0.3, 0.75, 0.35, 1], [0.6, 0.62, 0.65, 1]


def make_spec():
    """The bench scene, not compiled yet, so other scenes can add to it."""
    tmp = Path(tempfile.mkdtemp(prefix="servo_bar_"))
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    spec.option.timestep = 0.002
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1600, 1200
    spec.visual.headlight.ambient = [0.35] * 3
    spec.stat.center, spec.stat.extent = [0.15, 0, HEIGHT], 0.45

    def vis(parent, name, tris_m, rgba):
        ut.write_stl(tmp / f"{name}.stl", tris_m * 1000)
        spec.add_mesh(name=name, file=str(tmp / f"{name}.stl"), scale=[0.001] * 3)
        parent.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, contype=0,
                        conaffinity=0, density=0, rgba=rgba)

    world = spec.worldbody
    world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.01], rgba=[0.85, 0.85, 0.85, 1])
    world.add_light(pos=[0.4, -0.6, 1.2], dir=[-0.3, 0.5, -1], diffuse=[0.6] * 3)
    base = world.add_body(name="support", pos=[0, 0, HEIGHT])      # no joint: fixed
    tz = ut.TUBE_Z_BODY / 1000
    for s in (-1, 1):
        base.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[ut.TUBE_R / 1000, 0.06, 0],
                      pos=[0.05, s * ut.TUBE_X / 1000, tz], quat=[0.7071, 0, 0.7071, 0], rgba=STEEL)
    top = tz + 0.018
    for x in (0.0, 0.10):
        base.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.006, 0.05, (HEIGHT + top) / 2],
                      pos=[x, 0, (top - HEIGHT) / 2], rgba=GREEN)
    base.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.12, 0.09, 0.005],
                  pos=[0.05, 0, 0.005 - HEIGHT], rgba=GREEN)
    fb.add_servo_bar(spec, base, vis, min_deg=-30)     # no leg in the way here
    return spec


def build():
    m = make_spec().compile()
    m.dof_armature[:], m.dof_frictionloss[:] = 0.018, 0.15
    return m, mujoco.MjData(m)


if __name__ == "__main__":
    import mujoco.viewer
    mujoco.viewer.launch(*build())
