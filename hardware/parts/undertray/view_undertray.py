"""Show the under-body tray on the walking-sim dog (software/sim/models/rs_dog), standing pose.

Tray (blue), CAN hub case base (dark) and lid (orange) are added to the trunk, placed
from body-n.stl coordinates. Rebuilds undertray.stl first so you always see the script's
current dimensions.

Usage: .venv/bin/python hardware/parts/undertray/view_undertray.py [--no-legs]
"""
import json
import sys
import tempfile
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

import build_undertray as b

ROOT = Path(__file__).resolve().parents[3]
SIM_XML = ROOT / "software/sim/models/rs_dog/rs_dog.xml"
POLICY = ROOT / "software/control/policy/round1/rs_dog_policy.json"


def body_to_trunk(tris):
    """body-n.stl frame (mm; x = right, y = forward, z = up) -> sim trunk frame (m; x fwd, y left)."""
    x, y, z = tris[..., 0], tris[..., 1] - b.BODY_Y_CENTRE, tris[..., 2]
    return np.stack([y, -x, z], axis=-1) / 1000.0


def main():
    b.main()  # regenerate the tray from the current parameters
    tray = b.load_stl(b.HERE / "undertray.stl")
    base = b.case_in_tray_frame(b.load_stl(b.CASE_DIR / "canhub_case_base_snap.stl"))
    lid = b.lid_in_tray_frame(b.load_stl(b.CASE_DIR / "canhub_case_lid_snap.stl"))

    tmp = Path(tempfile.mkdtemp(prefix="undertray_"))
    parts = {"tray": (tray, "0.20 0.45 0.85 1"), "case_base": (base, "0.25 0.25 0.28 1"),
             "case_lid": (lid, "0.95 0.55 0.15 1")}

    spec = mujoco.MjSpec.from_file(str(SIM_XML))
    trunk = spec.body("trunk")
    for name, (tris, rgba) in parts.items():
        path = tmp / f"{name}.stl"
        b.write_stl(path, body_to_trunk(b.to_body_frame(tris)))
        spec.add_mesh(name=name, file=str(path))
        trunk.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, contype=0, conaffinity=0,
                       group=0, density=0, rgba=[float(v) for v in rgba.split()])

    if "--no-legs" in sys.argv:
        for g in spec.geoms:
            if g.parent.name != "trunk" and g.parent.name != "world":
                g.rgba = [0, 0, 0, 0]

    model = spec.compile()
    data = mujoco.MjData(model)

    # Standing pose: policy default joint angles, trunk lowered until the feet touch the floor.
    pol = json.loads(POLICY.read_text())
    for n, q in zip(pol["joints"], pol["default_joint_pos"]):
        data.qpos[model.joint(n).qposadr[0]] = q
    data.qpos[3:7] = [1, 0, 0, 0]
    data.qpos[2] = 0.5
    mujoco.mj_kinematics(model, data)
    feet = [data.site_xpos[model.site(s).id][2] for s in ("FL", "FR", "RL", "RR")]
    data.qpos[2] -= min(feet) - 0.0165
    mujoco.mj_forward(model, data)

    # Freeze the robot in that pose (viewer runs physics otherwise).
    model.opt.gravity[:] = 0
    data.qvel[:] = 0
    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
