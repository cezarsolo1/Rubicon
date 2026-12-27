"""Paint roller on the end of the servo bar, painting a wall (bench scene, no dog).

The servo swings the bar in an arc but the wall is flat, so the roller sits on a linear piston
made of two pieces: a fixed tube (the bar) and one rod that slides out of
it. The rod must fit inside, so the fixed tube is always 15 cm longer than the travel. The piston length follows the bar angle:
length to the wall = distance / cos(angle). There is no wall or force sensor in this loop; only
the few mm of give in the roller's nap take up errors.
The wall turns blue wherever the roller touches it.

Usage: .venv/bin/python modules/painting_project/view_painting.py            # paints by itself
       .venv/bin/python modules/painting_project/view_painting.py --manual   # `bar_servo` and `piston` sliders

All roller, piston and wall numbers are guesses until the real parts are measured.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "hardware/parts/star_bar_yoke"))
import view_servo_bar as bench  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from drivers import camera as oak  # noqa: E402

fb = bench.fb

ROLLER_R, ROLLER_W = 0.024, 0.100     # m, small 10 cm roller
ROLLER_KG, FRAME_KG = 0.15, 0.10      # roller with wet paint, wire frame + moving piston rod
RETRACTED = 0.055                     # m, bar end to roller axle, piston fully in
TRAVEL = 0.5                          # m, piston stroke
OVERLAP = 0.15                        # m of rod still inside the fixed tube when fully out
TUBE = TRAVEL + OVERLAP               # m, length of the fixed tube and of the rod
ROD_R, ROD_KG = 0.0125, 0.24 * TUBE   # m, kg (0.24 kg per metre)
PISTON_N, PISTON_SPEED = 100.0, 0.40  # N, m/s
PISTON_LAG = 0.021                    # s, drive and tube damping / drive stiffness
SERVO_NM, SERVO_KP = 40.0, 4000.0     # N*m, N*m/rad: stronger than the 6 N*m guess (see README)
NAP_K, NAP_MAX, PRESS = 1500.0, 0.008, 0.004   # N/m, m, m: give of the nap, how far to press in
TILE = 0.010                          # m, height of one paint patch
PAINT = [0.10, 0.35, 0.85, 1]

AXIS = np.array(fb.SERVO_AXIS) / 1000 + [0, 0, bench.HEIGHT]
fb.BAR_KG *= TUBE * 1000 / fb.BAR_LEN       # the full build's bar, made longer
fb.BAR_LEN = TUBE * 1000
BAR_END = (fb.BAR_START + fb.BAR_LEN) / 1000
SHORTEST = BAR_END + RETRACTED              # servo axis to roller axle, piston fully in
DIST = SHORTEST + 0.02                      # same, bar level and roller touching the wall
_reach = SHORTEST + TRAVEL - 0.03           # 3 cm of travel kept spare
STROKE_H = (-0.20, float(np.sqrt(_reach**2 - DIST**2)))   # m, stroke height from the servo axis
WALL_Z = (0.02, AXIS[2] + STROKE_H[1] + 0.15)
EXT_LEVEL = DIST - BAR_END - RETRACTED      # m, piston out when the bar is level
WALL_X = AXIS[0] + DIST + ROLLER_R          # wall surface
BAR_DROP = (fb.YOKE_AXIS_Z - fb.BAR_Z) / 1000   # bar centre line above the servo axis


def piston_for(angle):
    """Piston length (m) that keeps the roller pressed on the wall at this bar angle (rad)."""
    along = (DIST + BAR_DROP * np.sin(angle)) / np.cos(angle)
    return np.clip(along - BAR_END - RETRACTED + PRESS * np.cos(angle), 0, TRAVEL)


# One up-and-down stroke, sinusoidal in height; the piston is never asked to beat its speed.
_mid, _amp = (STROKE_H[0] + STROKE_H[1]) / 2, (STROKE_H[1] - STROKE_H[0]) / 2
STROKE_S = 2 * np.pi * _amp / PISTON_SPEED     # s


def height_at(t):
    """Roller height relative to the servo axis (m); starts level."""
    return _mid + _amp * np.sin(2 * np.pi * t / STROKE_S + np.arcsin(-_mid / _amp))


def _camera_quat(up):
    """MuJoCo camera looking forward (+x) and tilted, with this up direction."""
    right = np.array([0.0, -1.0, 0.0])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([right, up, np.cross(right, up)], axis=1).ravel())
    return q


def build(wall_error=0.0):
    """wall_error (m): real wall further away (+) or closer (-) than the piston control thinks."""
    spec = bench.make_spec()
    bar = spec.body("bar")            # its frame: x along the bar, y right, z down
    z = (fb.BAR_Z - fb.YOKE_AXIS_Z) / 1000
    steel, grey = [0.6, 0.62, 0.65, 1], [0.2, 0.2, 0.22, 1]
    look = dict(contype=0, conaffinity=0, density=0)
    cyl, cap = mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE

    bar.add_geom(name="end_cap", type=cyl, size=[0.021, 0.012, 0], quat=[0.7071, 0, 0.7071, 0],
                 pos=[BAR_END - 0.008, 0, z], rgba=grey, **look)
    rod = bar.add_body(name="piston_rod", pos=[SHORTEST + EXT_LEVEL, 0, z])
    rod.add_joint(name="piston", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], ref=EXT_LEVEL,
                  limited=1, range=[0, TRAVEL], damping=20)
    rod.add_geom(name="rod", type=cyl, size=[ROD_R, TUBE / 2, 0], quat=[0.7071, 0, 0.7071, 0],
                 rgba=[1.0, 0.6, 0.1, 1], mass=ROD_KG, pos=[-TUBE / 2 - RETRACTED + 0.01, 0, 0],
                 contype=0, conaffinity=0)
    spec.add_actuator(name="piston", target="piston", trntype=mujoco.mjtTrn.mjTRN_JOINT,
                      gaintype=mujoco.mjtGain.mjGAIN_FIXED, gainprm=[20000] + [0] * 9,
                      biastype=mujoco.mjtBias.mjBIAS_AFFINE, biasprm=[0, -20000, -400] + [0] * 7,
                      ctrllimited=1, ctrlrange=[0, TRAVEL], forcelimited=1,
                      forcerange=[-PISTON_N, PISTON_N])
    # The nap's give, modelled as a short stiff slide between piston and roller.
    frame = rod.add_body(name="roller_frame")
    frame.add_joint(name="nap", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], limited=1,
                    range=[-NAP_MAX, 0], stiffness=NAP_K, damping=10)
    side, back = ROLLER_W / 2 + 0.012, -0.045        # wire frame, bent round one end of the roller
    pts = [[-RETRACTED, 0, 0], [back, 0, 0], [back, side, 0], [0, side, 0], [0, -ROLLER_W / 2, 0]]
    for i, (a, b) in enumerate(zip(pts, pts[1:])):
        frame.add_geom(name=f"wire{i}", type=cap, size=[0.0035, 0, 0], fromto=a + b, rgba=steel, **look)
    frame.add_geom(name="frame_mass", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0],
                   pos=[back, 0, 0], mass=FRAME_KG, group=4, contype=0, conaffinity=0)
    roller = frame.add_body(name="roller")
    roller.add_joint(name="roller_spin", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], damping=1e-4)
    roller.add_geom(name="roller", type=cyl, size=[ROLLER_R, ROLLER_W / 2, 0],
                    quat=[0.7071, 0.7071, 0, 0], mass=ROLLER_KG, rgba=[0.95, 0.95, 0.9, 1],
                    friction=[1, 0.005, 0.0001])
    roller.add_geom(name="roller_mark", type=mujoco.mjtGeom.mjGEOM_BOX, rgba=PAINT,   # shows it turning
                    size=[0.002, ROLLER_W / 2 - 0.002, 0.003], pos=[ROLLER_R - 0.001, 0, 0], **look)

    # OAK-D Lite on its printed mount, clipped on the servo mount (same place on the dog).
    base = spec.body("support")
    spec.add_mesh(name="oak_mount", file=str(ROOT / "hardware/parts/oak_mount/oak_mount.stl"),
                  scale=[0.001] * 3)
    base.add_geom(name="oak_mount", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="oak_mount",
                  rgba=[0.3, 0.6, 0.9, 1], **look)
    half = np.array([0.01745, 0.091, 0.028]) / 2
    base.add_geom(name="oak_body", type=mujoco.mjtGeom.mjGEOM_BOX, size=half, rgba=grey,
                  pos=oak.SEAT + half[0] * oak._U + half[2] * oak._W,
                  quat=[np.cos(oak.TILT / 2), 0, -np.sin(oak.TILT / 2), 0], **look)
    base.add_camera(name="oak_rgb", pos=oak.LENS, fovy=oak.FOV_V,
                    quat=_camera_quat(oak._W))

    world = spec.worldbody
    world.first_geom().size = [4, 4, 0.01]          # bigger floor
    world.add_light(pos=[-0.3, -1.5, 2.5], dir=[0.4, 0.6, -0.7], diffuse=[0.5] * 3)
    mid, half = sum(WALL_Z) / 2, (WALL_Z[1] - WALL_Z[0]) / 2
    world.add_geom(name="wall", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 0.22, half],
                   pos=[WALL_X + wall_error + 0.01, AXIS[1], mid], rgba=[0.93, 0.92, 0.88, 1])
    for i in range(int(round(2 * half / TILE))):
        world.add_geom(name=f"paint{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                       size=[0.0004, ROLLER_W / 2, TILE / 2], rgba=PAINT[:3] + [0],
                       pos=[WALL_X + wall_error, AXIS[1], WALL_Z[0] + (i + 0.5) * TILE], **look)
    spec.stat.center, spec.stat.extent = [DIST / 2, 0.03, WALL_Z[1] / 2], 0.8 * WALL_Z[1]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST   # stiff piston
    m = spec.compile()
    for j in ("bar_servo", "roller_spin"):
        m.dof_armature[m.joint(j).dofadr[0]] = 0.018 if j == "bar_servo" else 1e-5
    m.dof_armature[m.joint("piston").dofadr[0]] = 2.0     # kg, motor through its gearbox
    m.dof_frictionloss[m.joint("bar_servo").dofadr[0]] = 0.15
    a = m.actuator("bar_servo").id
    m.actuator_gainprm[a, 0] = SERVO_KP
    m.actuator_biasprm[a, 1:3] = -SERVO_KP, -200.0
    m.actuator_forcerange[a] = -SERVO_NM, SERVO_NM
    return m, mujoco.MjData(m)


class Painter:
    """Control callback: moves bar and piston (unless manual) and colours the wall under the roller."""

    def __init__(self, m, manual=False):
        self.manual, self.last_t = manual, 0.0
        self.wall, self.roller = m.geom("wall").id, m.geom("roller").id
        self.servo, self.piston = m.actuator("bar_servo").id, m.actuator("piston").id
        self.angle = m.joint("bar_servo").qposadr[0]
        self.first = m.geom("paint0").id
        self.n = sum(m.geom(i).name.startswith("paint") for i in range(m.ngeom))

    def __call__(self, m, d):
        if d.time < self.last_t:      # simulation was reset: clean wall
            m.geom_rgba[self.first:self.first + self.n, 3] = 0
        self.last_t = d.time
        if not self.manual:
            d.ctrl[self.servo] = np.arctan2(height_at(d.time), DIST)
            # length for the measured angle, plus the planned speed x lag of the piston drive
            t = np.array([d.time - 0.01, d.time + 0.01])
            speed = np.diff(piston_for(np.arctan2(height_at(t), DIST)))[0] / 0.02
            d.ctrl[self.piston] = piston_for(d.qpos[self.angle]) + PISTON_LAG * speed
        for c in d.contact[:d.ncon]:
            if {c.geom1, c.geom2} == {self.wall, self.roller}:
                i = int((c.pos[2] - WALL_Z[0]) / TILE)
                if 0 <= i < self.n:
                    m.geom_rgba[self.first + i, 3] = 1

    def painted(self, m):
        """Lowest and highest painted height (m), and whether there are gaps between them."""
        on = np.flatnonzero(m.geom_rgba[self.first:self.first + self.n, 3])
        if not len(on):
            return None
        return WALL_Z[0] + on[0] * TILE, WALL_Z[0] + (on[-1] + 1) * TILE, len(on) != on[-1] - on[0] + 1


def main():
    import mujoco.viewer
    m, d = build()
    mujoco.set_mjcb_control(Painter(m, manual="--manual" in sys.argv))
    try:
        mujoco.viewer.launch(m, d)
    finally:
        mujoco.set_mjcb_control(None)


if __name__ == "__main__":
    main()
