"""Wall plotter on the dog: the bar points up from its back and tilts left and right, a pen at the
end draws on the wall in front of it.

The dog stands still, facing the wall (its legs are fixed here, it cannot walk or tip). Bar, piston
and yoke are the painting project's, turned upright: the servo axis points forward, at the wall.
That needs a NEW servo mount; the yellow blocks show where it goes, on the two body tubes at the
same saddle place as the old one, with the servo reaching forward. The yoke fits as printed: its
star side faces the wall, on the servo's shaft.
Pen, wall and mount sizes are guesses.

Usage: .venv/bin/python modules/smart-art/view_plotter.py      # sliders; to draw: control/draw.py
"""
import json
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "painting_project")]
import view_painting as arm  # noqa: E402  (bar and piston sizes)

fb = arm.fb                        # the full build of the dog
_policy = json.loads((ROOT / "software/control/policy/round19_go2_recipe/rs_dog_policy.json").read_text())
JOINTS = [f"{leg}_{j}_joint" for leg in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf")]

MOUNT = np.array([0.110, 0.0, 0.062])  # m, servo axis on the dog's trunk: forward, left, up
MAX_TILT = 45.0                    # deg, each side
WALL_GAP = 0.165                   # m, bar centre line to wall; leaves 4 cm in front of the dog
ARM = 0.085                        # m, how far the pen holder reaches from the piston to the wall
TIP_R = 0.0015                     # m, pen tip
LIFT = 0.008                       # m, tip to wall with the pen up
PRESS = 0.008                      # m, how far the spring is pushed in with the pen down
SPRING = 100.0                     # N/m, so about 0.8 N on the wall
INK_N, INK_STEP = 6000, 0.003      # pieces of line, and length of one (m): 18 m of ink
INK = [0.08, 0.10, 0.30, 1]


def _turn(axis, rad):
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.array(axis, float), rad)
    return q


def _dog():
    """The dog standing still in its walking pose, feet on the floor. Returns spec, trunk."""
    spec = mujoco.MjSpec.from_file(str(fb.SIM_XML))
    spec.option.timestep = 0.002
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1600, 1200
    spec.visual.headlight.ambient = [0.35] * 3
    for s in list(spec.sensors):
        spec.delete(s)
    angles = dict(zip(JOINTS, _policy["default_joint_pos"]))
    m = spec.compile()
    d = mujoco.MjData(m)
    for name, a in angles.items():
        d.qpos[m.joint(name).qposadr[0]] = a
    mujoco.mj_forward(m, d)
    low = min(d.site_xpos[m.site(leg).id][2] for leg in ("FL", "FR", "RL", "RR")) - 0.0165
    for name, a in angles.items():             # bake the pose in and fix the joints
        joint = spec.joint(name)
        body = joint.parent
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, np.array(body.quat), _turn(joint.axis, a))
        body.quat = q
        spec.delete(joint)
    trunk = spec.body("trunk")
    spec.delete(spec.joint("floating_base_joint"))
    trunk.pos = trunk.pos - [0, 0, low]
    return spec, trunk


def add_pen(spec, axis):
    """Pen with its lift on the piston rod, and the ink on the wall."""
    rod, look = spec.body("piston_rod"), dict(contype=0, conaffinity=0, density=0)
    cyl, box, grey = mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX, [0.2, 0.2, 0.22, 1]
    rod.add_geom(name="pen_arm", type=box, size=[0.008, ARM / 2, 0.008], pos=[0, -ARM / 2, 0], rgba=grey,
                 mass=0.03, contype=0, conaffinity=0)
    rod.add_geom(name="pen_holder", type=box, size=[0.012, 0.022, 0.012], pos=[0, -ARM, 0], rgba=[0.88, 0.2, 0.25, 1],
                 mass=0.03, contype=0, conaffinity=0)
    rod.add_geom(name="lift_servo", type=box, size=[0.012, 0.011, 0.006], pos=[0, -ARM + 0.008, -0.018],
                 rgba=[0.15, 0.35, 0.8, 1], mass=0.012, contype=0, conaffinity=0)
    # The pen slides towards the wall. Lift servo + spring are modelled as one soft position drive.
    pen = rod.add_body(name="pen")
    pen.add_joint(name="pen", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, -1, 0], limited=1,
                  range=[0, LIFT + PRESS])
    tip = -(WALL_GAP - LIFT - TIP_R)
    pen.add_geom(name="pen_body", type=cyl, size=[0.004, 0, 0], fromto=[0, -ARM + 0.045, 0, 0, tip + 0.012, 0],
                 rgba=[0.95, 0.8, 0.2, 1], mass=0.015, contype=0, conaffinity=0)
    pen.add_geom(name="pen_neck", type=cyl, size=[0.002, 0, 0], fromto=[0, tip + 0.012, 0, 0, tip, 0],
                 rgba=INK, **look)
    pen.add_geom(name="pen_tip", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[TIP_R, 0, 0], pos=[0, tip, 0],
                 rgba=INK, mass=0.001, contype=2, conaffinity=2, friction=[0.3, 0.005, 0.0001])
    spec.add_actuator(name="pen", target="pen", trntype=mujoco.mjtTrn.mjTRN_JOINT,
                      gaintype=mujoco.mjtGain.mjGAIN_FIXED,
                      gainprm=[SPRING] + [0] * 9, biastype=mujoco.mjtBias.mjBIAS_AFFINE, biasprm=[0, -SPRING, -3] + [0] * 7,
                      ctrllimited=1, ctrlrange=[0, LIFT + PRESS])

    for i in range(INK_N):         # hidden until used
        spec.worldbody.add_geom(name=f"ink{i}", type=box, size=[0.0003, INK_STEP / 2, 0.0011],
                       pos=[axis[0] + WALL_GAP, 0, 0.01], rgba=INK[:3] + [0], **look)


def build(add_tool=add_pen):
    spec, trunk = _dog()
    tmp = Path(tempfile.mkdtemp(prefix="plotter_"))
    cyl, box = mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX
    look = dict(contype=0, conaffinity=0, density=0)
    joint, fixed, affine = mujoco.mjtTrn.mjTRN_JOINT, mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
    grey = [0.2, 0.2, 0.22, 1]
    along_x = [0.7071, 0, 0.7071, 0]

    # New servo mount, as blocks: saddle on the tubes, arm forward, cheeks holding the servo.
    yellow, (sx, _, sz) = [0.95, 0.75, 0.1, 1], MOUNT
    top = fb.TUBE_TOP
    for name, size, pos, colour in (
            ("saddle", [0.020, 0.040, 0.005], [0.050, 0, top + 0.005], yellow),
            ("mount_arm", [0.032, 0.019, 0.004], [0.099, 0, top + 0.006], yellow),
            ("cheek_l", [0.017, 0.002, 0.024], [sx, 0.0175, top + 0.032], yellow),
            ("cheek_r", [0.017, 0.002, 0.024], [sx, -0.0175, top + 0.032], yellow),
            ("servo_body", [0.018, 0.015, 0.0315], [sx, 0, sz - 0.0155], grey),
            ("battery2", [fb.BAT_L / 2, fb.BAT_W / 2, fb.BAT_H / 2],
             [fb.BAT_FRONT - fb.BAT_L / 2, 0, top + fb.BAT_H / 2], [0.15, 0.15, 0.18, 1])):
        trunk.add_geom(name=name, type=box, size=size, pos=pos, rgba=colour, **look)

    # Yoke and bar. Bar frame: x along the bar (up), y back, z to the dog's right.
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.array([0, -1, 0, 0, 0, -1, 1, 0, 0], float))
    bar = trunk.add_body(name="bar", pos=MOUNT, quat=q)
    z = (fb.BAR_Z - fb.YOKE_AXIS_Z) / 1000
    limit = np.radians(MAX_TILT)
    bar.add_joint(name="bar_servo", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, -1, 0], limited=1,
                  range=[-limit - 0.05, limit + 0.05])         # + = to the right
    yoke = fb.ut.load_stl(fb.ut.PARTS / "star_bar_yoke/star_bar_yoke.stl") - [0, 0, fb.YOKE_AXIS_Z]
    fb.ut.write_stl(tmp / "yoke.stl", yoke)
    spec.add_mesh(name="yoke", file=str(tmp / "yoke.stl"), scale=[0.001] * 3)
    bar.add_geom(name="yoke", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="yoke", rgba=[0.85, 0.2, 0.25, 1],
                 **look)
    bar.add_geom(name="yoke_mass", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], pos=[0.035, 0, 0],
                 mass=fb.YOKE_KG, contype=0, conaffinity=0, group=4)
    bar.add_geom(name="bar", type=cyl, size=[fb.BAR_R / 1000, arm.TUBE / 2, 0], quat=along_x,
                 pos=[fb.BAR_START / 1000 + arm.TUBE / 2, 0, z], mass=fb.BAR_KG, contype=0, conaffinity=0,
                 rgba=[0.75, 0.77, 0.8, 1])
    spec.add_actuator(name="bar_servo", target="bar_servo", trntype=joint, gaintype=fixed,
                      gainprm=[arm.SERVO_KP] + [0] * 9, biastype=affine,
                      biasprm=[0, -arm.SERVO_KP, -200] + [0] * 7, ctrllimited=1, ctrlrange=[-limit, limit],
                      forcelimited=1, forcerange=[-arm.SERVO_NM, arm.SERVO_NM])
    bar.add_geom(name="end_cap", type=cyl, size=[0.021, 0.012, 0], quat=along_x,
                 pos=[arm.BAR_END - 0.008, 0, z], rgba=grey, **look)
    rod = bar.add_body(name="piston_rod", pos=[arm.SHORTEST, 0, z])
    rod.add_joint(name="piston", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], limited=1,
                  range=[0, arm.TRAVEL], damping=20)
    rod.add_geom(name="rod", type=cyl, size=[arm.ROD_R, arm.TUBE / 2, 0], quat=along_x,
                 rgba=[1.0, 0.6, 0.1, 1], mass=arm.ROD_KG, contype=0, conaffinity=0,
                 pos=[-arm.TUBE / 2 - arm.RETRACTED + 0.04, 0, 0])
    spec.add_actuator(name="piston", target="piston", trntype=joint, gaintype=fixed,
                      gainprm=[20000] + [0] * 9, biastype=affine, biasprm=[0, -20000, -400] + [0] * 7,
                      ctrllimited=1, ctrlrange=[0, arm.TRAVEL], forcelimited=1,
                      forcerange=[-arm.PISTON_N, arm.PISTON_N])
    world = spec.worldbody
    axis = trunk.pos + MOUNT                       # the dog is level, so this is the servo axis
    wall_x = axis[0] + WALL_GAP
    world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[4, 4, 0.01], rgba=[0.75, 0.75, 0.75, 1])
    world.add_light(pos=[-1.5, 0.8, 2.6], dir=[0.8, -0.35, -0.6], diffuse=[0.35] * 3)
    world.add_geom(name="wall", type=box, size=[0.01, 1.1, 0.95], pos=[wall_x + 0.01, 0, 0.95],
                   rgba=[0.88, 0.87, 0.83, 1], contype=2, conaffinity=2)
    add_tool(spec, axis)
    spec.stat.center, spec.stat.extent = [0.1, 0, 0.85], 1.15
    spec.visual.global_.azimuth, spec.visual.global_.elevation = 25, -12
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    m = spec.compile()
    m.dof_armature[m.joint("bar_servo").dofadr[0]] = 0.018
    m.dof_frictionloss[m.joint("bar_servo").dofadr[0]] = 0.15
    m.dof_armature[m.joint("piston").dofadr[0]] = 2.0
    return m, mujoco.MjData(m)


class Ink:
    """Leaves a line on the wall where the pen tip touches it."""

    def __init__(self, m):
        self.tip, self.wall = m.geom("pen_tip").id, m.geom("wall").id
        self.first, self.last_t = m.geom("ink0").id, 0.0
        m.geom_sameframe[self.first:self.first + INK_N] = 0   # or MuJoCo ignores the pieces' rotation
        trunk = m.body("trunk")
        self.axis = trunk.pos + MOUNT          # servo axis in the world
        self.clear(m)

    def clear(self, m):
        m.geom_rgba[self.first:self.first + INK_N, 3] = 0
        self.n, self.last = 0, None
        self.lines = []            # (x, z) pieces from the servo axis: ((x0, z0), (x1, z1)), x = right

    def __call__(self, m, d):
        if d.time < self.last_t:   # simulation was reset: clean wall
            self.clear(m)
        self.last_t = d.time
        if not any({c.geom1, c.geom2} == {self.tip, self.wall} for c in d.contact[:d.ncon]):
            if self.last is not None:      # pen lifted: the last bit of the line
                self._piece(m, self.at, 0.0003)
            self.last = None
            return
        now = (d.geom_xpos[self.tip] - self.axis)[[1, 2]] * [-1, 1]
        if self.last is None:
            self.last = now
        self.at = now
        self._piece(m, now, INK_STEP)

    def _piece(self, m, now, shortest):
        step = now - self.last
        length = np.hypot(*step)
        if length < shortest or self.n == INK_N:
            return
        g, mid, half = self.first + self.n, (now + self.last) / 2, np.arctan2(step[1], step[0]) / 2
        m.geom_pos[g] = self.axis + [WALL_GAP, -mid[0], mid[1]]
        m.geom_quat[g] = np.cos(half), -np.sin(half), 0, 0
        m.geom_size[g, 1] = length / 2 + 0.0005
        m.geom_rgba[g, 3] = 1
        self.lines.append((self.last, now))
        self.last, self.n = now, self.n + 1
        if self.n == INK_N:
            print("\nout of ink pieces: the rest will not be shown (INK_N in view_plotter.py)")


def main():
    import mujoco.viewer
    m, d = build()
    mujoco.set_mjcb_control(Ink(m))
    try:
        mujoco.viewer.launch(m, d)
    finally:
        mujoco.set_mjcb_control(None)


if __name__ == "__main__":
    main()
