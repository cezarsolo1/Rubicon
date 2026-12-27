"""The full build parked on the stand, with physics: torso servo mount, second battery,
under-body tray and CAN hub case on the walking-sim dog, at the robot's measured mass.

Gravity is on, the stand is solid (a 2 mm height map of stand_assembly.stl), the body's
underside collides as its real parts (tubes, end plates, tray, CAN case) and the 12 motors
hold the parked pose like the RS00 MIT loop (kp 20, kd 1, +/-14 N*m).

Usage: .venv/bin/python software/sim/models/view_full_build.py              # viewer
       .venv/bin/python software/sim/models/view_full_build.py out.png      # settle 2 s, report, render

Positions are along the body, measured forward from its centre (mm):
  torso servo mount  saddle on the tubes at +30..+70, servo holder on the left at +30..+135.
                     Behind the front stand cradle (+94..+120: 24 mm clear when parked) and
                     the tray's tube ties (~+78).
  second battery     120 x 75 x 65 mm, 500 g, on top of the tubes at +25..-95, centred
                     across (5 mm behind the saddle, ~9 mm inside the hip motors).
  star bar yoke      ears either side of the servo holder, cradle on top, bar hanging under it and
                     pointing forward. Moved 8 mm forward and 4 mm out from the servo axis the
                     parts were drawn for, so it clears the holder; limited to -10..+90 deg
                     (lower, the bar hits the front-left hip motor).
                     The star horn is on the outer side: the servo has to be turned round (or
                     the yoke mirrored) to build it. Drive it with the `bar_servo` slider in the
                     viewer (rad, 0 = level, + = up).
Estimates, not measured: servo axis position (from the yoke/holder fit), servo body, bar
length, bar weight and servo torque.
"""
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np

HW = Path(__file__).resolve().parents[3] / "hardware"
sys.path.insert(0, str(HW / "parts/undertray"))
sys.path.insert(0, str(HW / "parts/stand"))
import build_undertray as ut  # noqa: E402
import view_stand as vs  # noqa: E402
from view_undertray import SIM_XML, body_to_trunk  # noqa: E402

TOTAL_KG = 6.0                    # measured, everything on
MOUNT_SHIFT = -25.0               # mm: torso_servo_mount.stl y is +55..+160 -> +30..+135
SERVO_KG = 0.10                   # mount + servo, estimate
BAT_L, BAT_W, BAT_H, BAT_KG = 0.120, 0.075, 0.065, 0.5
BAT_FRONT = (55.0 + MOUNT_SHIFT - 5.0) / 1000   # 5 mm behind the saddle
# Yoke STL frame: x = along the bar, y = left, z = up; servo axis along y at x = 0, z = 26.6.
YOKE_AXIS_Z = 26.6                # mm, centre of the star recess
YOKE_SHIFT = (8.0, 4.0)           # mm fwd, out: clearance to swing round the holder
SERVO_AXIS = (138.8 + MOUNT_SHIFT + YOKE_SHIFT[0], 57.7 + YOKE_SHIFT[1], 62.0)  # mm fwd, left, up
BAR_START, BAR_Z, BAR_R = 26.0, 23.8, 18.75     # mm, yoke frame; R from the 37.6 mm bore
BAR_LEN = 300.0                   # mm, guess
YOKE_KG, BAR_KG = 0.08, 0.15      # guesses, on top of TOTAL_KG (weighed without them)
BAR_SERVO_NM = 6.0                # guess (60 kg*cm class servo)
TUBE_TOP = (ut.TUBE_Z_BODY + ut.TUBE_R) / 1000


def add_servo_bar(spec, trunk, vis, min_deg=-10):
    """Servo mount, servo, yoke and bar on `trunk`, with the `bar_servo` joint and actuator."""
    mount = ut.load_stl(ut.PARTS / "torso_servo_mount/torso_servo_mount.stl")
    mount[..., 1] += ut.BODY_Y_CENTRE + MOUNT_SHIFT
    mount_t = body_to_trunk(mount)
    vis(trunk, "servo_mount", mount_t, [0.95, 0.75, 0.1, 1])
    trunk.add_geom(name="servo_mass", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0],
                   pos=mount_t.reshape(-1, 3).mean(0).tolist(), mass=SERVO_KG, contype=0,
                   conaffinity=0, group=4)

    # Servo body in its holder, then yoke + bar on the servo axis (trunk frame: x fwd, y left),
    # rolled 180 deg so the cradle is above the bar.
    ax = np.array(SERVO_AXIS) / 1000
    trunk.add_geom(name="servo_body", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0325, 0.019, 0.015],
                   pos=[(123.5 + MOUNT_SHIFT) / 1000, 0.058, ax[2]], contype=0, conaffinity=0,
                   density=0, rgba=[0.1, 0.1, 0.12, 1])
    arm = trunk.add_body(name="bar", pos=ax.tolist(), quat=[0, 1, 0, 0])
    arm.add_joint(name="bar_servo", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0],
                  limited=1, range=[np.radians(min_deg), np.pi / 2])
    yoke = ut.load_stl(ut.PARTS / "star_bar_yoke/star_bar_yoke.stl") - [0, 0, YOKE_AXIS_Z]
    vis(arm, "yoke", yoke / 1000, [0.85, 0.2, 0.25, 1])
    arm.add_geom(name="yoke_mass", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0],
                 pos=[0.035, 0, 0], mass=YOKE_KG, contype=0, conaffinity=0, group=4)
    arm.add_geom(name="bar", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                 size=[BAR_R / 1000, BAR_LEN / 2000, 0], quat=[0.7071, 0, 0.7071, 0],
                 pos=[(BAR_START + BAR_LEN / 2) / 1000, 0, (BAR_Z - YOKE_AXIS_Z) / 1000],
                 mass=BAR_KG, contype=1, conaffinity=1, rgba=[0.75, 0.77, 0.8, 1])
    spec.add_actuator(name="bar_servo", target="bar_servo", trntype=mujoco.mjtTrn.mjTRN_JOINT,
                      gaintype=mujoco.mjtGain.mjGAIN_FIXED, gainprm=[40] + [0] * 9,
                      biastype=mujoco.mjtBias.mjBIAS_AFFINE, biasprm=[0, -40, -2] + [0] * 7,
                      ctrllimited=1, ctrlrange=[np.radians(min_deg), np.pi / 2],
                      forcelimited=1, forcerange=[-BAR_SERVO_NM, BAR_SERVO_NM])


def build():
    tmp = Path(tempfile.mkdtemp(prefix="full_build_"))
    spec = mujoco.MjSpec.from_file(str(SIM_XML))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1600, 1200
    spec.option.timestep = 0.002
    spec.option.impratio = 10
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    trunk = spec.body("trunk")
    spec.delete(spec.geom("trunk_collision"))   # one big box: replaced by the real parts

    def vis(parent, name, tris_m, rgba):
        ut.write_stl(tmp / f"{name}.stl", tris_m * 1000)
        spec.add_mesh(name=name, file=str(tmp / f"{name}.stl"), scale=[0.001] * 3)
        parent.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, contype=0,
                        conaffinity=0, density=0, rgba=rgba)

    def col(parent, name, size, pos, gtype=mujoco.mjtGeom.mjGEOM_BOX, **kw):
        parent.add_geom(name=name, type=gtype, size=size, pos=pos, contype=1, conaffinity=1,
                        density=0, group=3, **kw)

    # Underside for contact (trunk frame, m): tubes, end plates, tray, CAN case.
    tx, tz = ut.TUBE_X / 1000, ut.TUBE_Z_BODY / 1000
    for s in (-1, 1):
        col(trunk, f"tube{s}", [ut.TUBE_R / 1000, 0.15, 0], [0, s * tx, tz],
            mujoco.mjtGeom.mjGEOM_CAPSULE, quat=[0.7071, 0, 0.7071, 0])
        col(trunk, f"endplate{s}", [0.0145, 0.1035, 0.0285], [s * 0.143, 0, 0])
    col(trunk, "tray_c", [0.0875, 0.046, 0.009], [0, 0, -0.0242])
    col(trunk, "case_c", [0.0452, 0.0299, 0.00985], [-0.027, 0, -0.04305])

    add_servo_bar(spec, trunk, vis)
    trunk.add_geom(name="battery2", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[BAT_L / 2, BAT_W / 2, BAT_H / 2],
                   pos=[BAT_FRONT - BAT_L / 2, 0, TUBE_TOP + BAT_H / 2], contype=1,
                   conaffinity=1, mass=BAT_KG, rgba=[0.15, 0.15, 0.18, 1])
    vis(trunk, "tray", body_to_trunk(ut.to_body_frame(ut.load_stl(ut.HERE / "undertray.stl"))),
        [0.2, 0.45, 0.85, 1])
    vis(trunk, "case_base", body_to_trunk(ut.to_body_frame(ut.case_in_tray_frame(
        ut.load_stl(ut.CASE_DIR / "canhub_case_base_snap.stl")))), [0.25, 0.25, 0.28, 1])
    vis(trunk, "case_lid", body_to_trunk(ut.to_body_frame(ut.lid_in_tray_frame(
        ut.load_stl(ut.CASE_DIR / "canhub_case_lid_snap.stl")))), [0.95, 0.55, 0.15, 1])

    # Stand: looks from the STL, solid from a height map of the same STL (rays straight down).
    stand = vs.stand_to_world(ut.load_stl(HW / "parts/stand/stand_assembly.stl"))
    vis(spec.worldbody, "stand", stand, [0.3, 0.75, 0.35, 1])
    probe = mujoco.MjSpec()
    ut.write_stl(tmp / "probe.stl", stand * 1000)
    probe.add_mesh(name="s", file=str(tmp / "probe.stl"), scale=[0.001] * 3)
    probe.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="s")
    pm = probe.compile()
    pd = mujoco.MjData(pm)
    mujoco.mj_forward(pm, pd)
    hx, hy, res = 0.16, 0.10, 0.002
    xs, ys = np.arange(-hx, hx + 1e-9, res), np.arange(-hy, hy + 1e-9, res)
    gid, down = np.zeros(1, np.int32), np.array([0, 0, -1.0])
    elev = np.zeros((len(ys), len(xs)))
    for r, y in enumerate(ys):
        for c, x in enumerate(xs):
            dist = mujoco.mj_ray(pm, pd, np.array([x, y, 0.3]), down, None, 1, -1, gid)
            elev[r, c] = 0.3 - dist if dist >= 0 else 0.0
    spec.add_hfield(name="stand_hf", size=[hx, hy, float(elev.max()), 0.001], nrow=len(ys),
                    ncol=len(xs), userdata=(elev / elev.max()).ravel().tolist())
    spec.worldbody.add_geom(name="stand_solid", type=mujoco.mjtGeom.mjGEOM_HFIELD,
                            hfieldname="stand_hf", rgba=[0, 0, 0, 0])
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.01],
                            rgba=[0.85, 0.85, 0.85, 1])
    spec.worldbody.add_light(pos=[0.4, -0.6, 1.2], dir=[-0.3, 0.5, -1], diffuse=[0.6] * 3)

    joints = [f"{leg}_{j}_joint" for leg in ("FL", "FR", "RL", "RR")
              for j in ("hip", "thigh", "calf")]
    for j in joints:   # position servo: tau = 20 (target - q) - 1 qdot, +/-14 N*m
        spec.add_actuator(name=j, target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                          gaintype=mujoco.mjtGain.mjGAIN_FIXED, gainprm=[20] + [0] * 9,
                          biastype=mujoco.mjtBias.mjBIAS_AFFINE, biasprm=[0, -20, -1] + [0] * 7,
                          forcelimited=1, forcerange=[-14, 14])
    joints.insert(0, "bar_servo")   # actuator order: add_servo_bar made its own first
    m = spec.compile()
    m.dof_armature[6:] = 0.018     # RS00 rotor through the gearbox, as in training
    m.dof_frictionloss[6:] = 0.15
    extra = TOTAL_KG + YOKE_KG + BAR_KG - float(m.body_mass.sum())   # the rest: electronics, wiring
    m.body_mass[m.body("trunk").id] += extra
    d = mujoco.MjData(m)
    vs.park(m, d)
    d.ctrl[:] = [d.qpos[m.joint(j).qposadr[0]] for j in joints]
    print(f"total {m.body_mass.sum():.2f} kg (trunk adjusted by {extra:+.2f} kg to match)")
    return m, d, joints


def report(m, d, joints, out):
    import imageio
    z0 = d.qpos[2]
    for _ in range(int(2.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    f, on_stand = np.zeros(6), 0.0
    sid = m.geom("stand_solid").id
    for i in range(d.ncon):
        if sid in (d.contact[i].geom1, d.contact[i].geom2):
            mujoco.mj_contactForce(m, d, i, f)
            on_stand += f[0]
    tq = np.abs(d.actuator_force)
    print(f"after 2 s: body moved {1000 * (d.qpos[2] - z0):+.1f} mm; stand carries {on_stand:.0f} N "
          f"of {9.81 * m.body_mass.sum():.0f} N; max holding torque {tq.max():.2f} N*m "
          f"({joints[int(tq.argmax())]})")
    shots = []
    for az, el, dist in ((135, -25, 0.95), (90, -2, 0.8)):
        r = mujoco.Renderer(m, 600, 800)
        cam = mujoco.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance, cam.lookat[:] = az, el, dist, [0, 0, 0.15]
        r.update_scene(d, cam)
        shots.append(r.render())
        r.close()
    imageio.imwrite(out, np.hstack(shots))
    print("saved", out)


def main():
    m, d, joints = build()
    if len(sys.argv) > 1:
        report(m, d, joints, sys.argv[1])
    else:
        import mujoco.viewer
        mujoco.viewer.launch(m, d)


if __name__ == "__main__":
    main()
