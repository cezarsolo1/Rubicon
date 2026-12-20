"""Open a robot in the MuJoCo viewer with a slider per joint.

The position actuators from the robot's mjlab config are compiled in,
so each slider in the viewer's Control panel (right side) sets that joint's
target angle and the PD motor drives the joint there. The robot starts standing
in its home pose on a floor. "Reset" or the "home" keyframe puts it back.

Usage:
  uv run python scripts/tools/robot_joint_viewer.py go1
  uv run python scripts/tools/robot_joint_viewer.py single_leg
  uv run python scripts/tools/robot_joint_viewer.py rs_dog --fixed-base
"""

from __future__ import annotations

import argparse
import re

import mujoco
import mujoco.viewer
import numpy as np

from mjlab.asset_zoo.robots.rs_dog import rs_dog_constants
from mjlab.asset_zoo.robots.single_actuator import single_actuator_constants
from mjlab.asset_zoo.robots.single_leg import single_leg_constants
from mjlab.asset_zoo.robots.unitree_go1 import go1_constants
from mjlab.entity.entity import Entity

ROBOTS = {
  "go1": (go1_constants.get_go1_robot_cfg, go1_constants.INIT_STATE),
  "single_leg": (
    single_leg_constants.get_single_leg_robot_cfg,
    single_leg_constants.INIT_STATE,
  ),
  "rs_dog": (rs_dog_constants.get_rs_dog_robot_cfg, rs_dog_constants.INIT_STATE),
}
# Robots whose RS00 actuators are torque motors (mjlab runs the PD law in
# Python), so a slider would set raw torque.
RS00_ROBOTS = ("single_leg", "rs_dog")


def build(robot: str, fixed_base: bool) -> mujoco.MjModel:
  get_cfg, init_state = ROBOTS[robot]
  spec = Entity(get_cfg()).spec

  if fixed_base:
    # Pin the trunk in the air so you can move the legs freely.
    for j in spec.joints:
      if j.type == mujoco.mjtJoint.mjJNT_FREE:
        spec.delete(j)
    trunk = spec.body("trunk")
    trunk.pos = [0, 0, 0.5]
    # MuJoCo skips parent-child contacts, except when the parent is welded to the
    # world. Without these excludes Go1's head geom pushes the front hips.
    for child in trunk.bodies:
      spec.add_exclude(bodyname1="trunk", bodyname2=child.name)

  if robot in RS00_ROBOTS:
    # Swap in position actuators with the RS00 gains and torque cap, so each
    # slider sets a target angle like on the real motor.
    rs00 = single_actuator_constants
    joints = [act.target for act in spec.actuators]
    for act in list(spec.actuators):
      spec.delete(act)
    for name in joints:
      spec.add_actuator(
        name=name,
        target=name,
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
        gaintype=mujoco.mjtGain.mjGAIN_FIXED,
        gainprm=[rs00.STIFFNESS] + [0] * 9,
        biastype=mujoco.mjtBias.mjBIAS_AFFINE,
        biasprm=[0, -rs00.STIFFNESS, -rs00.DAMPING] + [0] * 7,
        forcelimited=mujoco.mjtLimited.mjLIMITED_TRUE,
        forcerange=[-rs00.TORQUE_CAP, rs00.TORQUE_CAP],
      )

  # Drop mjlab's own keyframe; we add one below that also sets the sliders.
  for key in list(spec.keys):
    spec.delete(key)

  spec.worldbody.add_geom(
    name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1]
  )
  spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1])

  # Slider range = joint range, so every slider position is reachable.
  for act in spec.actuators:
    rng = spec.joint(act.target).range
    act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
    act.ctrlrange = rng

  m = spec.compile()

  # Home pose from the robot's mjlab init state.
  qpos = m.qpos0.copy()
  if m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE:
    qpos[:3] = init_state.pos
    qpos[3:7] = [1, 0, 0, 0]
  for jid in range(m.njnt):
    name = m.joint(jid).name
    for pattern, value in init_state.joint_pos.items():
      if re.fullmatch(pattern, name):
        qpos[m.jnt_qposadr[jid]] = value
  ctrl = np.array([qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]] for i in range(m.nu)])

  spec.add_key(name="home", qpos=qpos, ctrl=ctrl)
  return spec.compile()


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("robot", choices=sorted(ROBOTS))
  parser.add_argument("--fixed-base", action="store_true")
  args = parser.parse_args()

  m = build(args.robot, args.fixed_base)
  d = mujoco.MjData(m)
  mujoco.mj_resetDataKeyframe(m, d, 0)
  print("Actuators (Control panel sliders):")
  for i in range(m.nu):
    lo, hi = m.actuator_ctrlrange[i]
    print(f"  {m.actuator(i).name:<16} [{lo:+.2f}, {hi:+.2f}] rad")
  mujoco.viewer.launch(m, d)


if __name__ == "__main__":
  main()
