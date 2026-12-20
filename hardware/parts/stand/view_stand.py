"""Show the robot (walking-sim dog + under-body tray) parked on the stand.

Rebuilds the stand and tray from their scripts first, then opens the MuJoCo viewer with the
trunk resting on the cradles and the legs bent so the feet touch the floor.

Usage: .venv/bin/python hardware/parts/stand/view_stand.py
"""
import sys
import tempfile
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "undertray"))
import build_stand as st  # noqa: E402
import build_undertray as ut  # noqa: E402
from view_undertray import SIM_XML, body_to_trunk  # noqa: E402

LEGS = ("FL", "FR", "RL", "RR")


def stand_to_world(tris):
    """Stand frame (mm; x = right, y = forward, z = up from floor) -> world (m; x fwd, y left)."""
    return np.stack([tris[..., 1], -tris[..., 0], tris[..., 2]], axis=-1) / 1000.0


def build_model():
    st.main()
    ut.main()
    tmp = Path(tempfile.mkdtemp(prefix="stand_"))
    spec = mujoco.MjSpec.from_file(str(SIM_XML))

    def add(parent, name, tris, rgba):
        path = tmp / f"{name}.stl"
        ut.write_stl(path, tris)
        spec.add_mesh(name=name, file=str(path))
        parent.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, contype=0, conaffinity=0,
                        density=0, rgba=rgba)

    trunk = spec.body("trunk")
    tray = ut.load_stl(ut.HERE / "undertray.stl")
    base = ut.case_in_tray_frame(ut.load_stl(ut.CASE_DIR / "canhub_case_base_snap.stl"))
    lid = ut.lid_in_tray_frame(ut.load_stl(ut.CASE_DIR / "canhub_case_lid_snap.stl"))
    for name, tris, rgba in (("tray", tray, [0.2, 0.45, 0.85, 1]), ("case_base", base, [0.25, 0.25, 0.28, 1]),
                             ("case_lid", lid, [0.95, 0.55, 0.15, 1])):
        add(trunk, name, body_to_trunk(ut.to_body_frame(tris)), rgba)

    world = spec.worldbody
    for i, m in enumerate(st.assembly()):
        add(world, f"stand_{i}", stand_to_world(ut.tris_of(m)), [0.3, 0.75, 0.35, 1])
    if not any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.geoms):
        world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.01], rgba=[0.85, 0.85, 0.85, 1])
    return spec.compile()


def park(model, data):
    """Trunk on the cradles; bend every leg the same way until the feet touch the floor."""
    data.qpos[:] = 0
    data.qpos[2] = (st.TUBE_Z - ut.TUBE_Z_BODY) / 1000.0
    data.qpos[3:7] = [1, 0, 0, 0]

    def set_bend(a):
        for leg in LEGS:
            data.qpos[model.joint(f"{leg}_thigh_joint").qposadr[0]] = a
            data.qpos[model.joint(f"{leg}_calf_joint").qposadr[0]] = -2 * a
        mujoco.mj_kinematics(model, data)
        return min(data.site_xpos[model.site(l).id][2] for l in LEGS) - 0.0165

    lo, hi = 0.0, 1.2
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if set_bend(mid) < 0 else (lo, mid)
    set_bend(hi)
    mujoco.mj_forward(model, data)


def main():
    model = build_model()
    data = mujoco.MjData(model)
    park(model, data)
    model.opt.gravity[:] = 0
    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
