"""RS00 dog constants: the user's quadruped, 12 RobStride RS00 motors.

The model (xmls/rs_dog.xml) is generated from the CAD STL by
scripts/tools/build_rs_dog_from_stl.py.
"""

from dataclasses import replace
from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import DcMotorActuatorCfg
from mjlab.asset_zoo.robots.single_actuator.single_actuator_constants import (
  ARMATURE,
  DAMPING,
  EFFORT_LIMIT,
  FRICTIONLOSS,
  SATURATION_EFFORT,
  STIFFNESS,
  VELOCITY_LIMIT,
)
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets.
##

RS_DOG_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "rs_dog" / "xmls" / "rs_dog.xml"
)
assert RS_DOG_XML.exists()


# Sim-only study: the same dog with Unitree Go2 leg lengths (21.3 cm upper and
# lower leg, 42.6 cm instead of 24.3 cm): how much taller can it step?
RS_DOG_LONG_XML: Path = RS_DOG_XML.with_name("rs_dog_long.xml")
assert RS_DOG_LONG_XML.exists()


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(RS_DOG_XML))


def get_long_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(RS_DOG_LONG_XML))


# Parts added to the body since the model was built (trunk frame, m):
# a second 500 g battery (120 x 75 x 65 mm) on the tubes just behind the
# centre, and the torso servo mount with its servo (~0.1 kg) at the front-left.
# With them the model weighs 6.0 kg, as the real robot does.
FULL_BUILD_MASSES = (
  ("battery2", (0.06, 0.0375, 0.0325), (-0.035, 0.0, 0.0363), 0.5),
  ("servo_mount", (0.02, 0.02, 0.02), (0.0681, 0.0361, 0.0345), 0.1),
)


# Their shapes, solid, as boxes around each part's outline (trunk frame, m:
# min corner, max corner), from the parts' STLs as placed in the Rubicon repo's
# software/sim/models/view_full_build.py. The trunk's own collision box ends 28.5 mm below
# the body centre; the tray and the CAN-hub case under it reach 50 mm. No mass
# (the tray and case are in the trunk's electronics placeholder, the battery
# and mount in FULL_BUILD_MASSES). With the "_collision" suffix the collision
# rules make them solid against the legs and the ground.
FULL_BUILD_SHAPES = {
  "tray": ((-0.0875, -0.046, -0.0332), (0.0875, 0.046, -0.0152)),
  "canhub_case": ((-0.0722, -0.0299, -0.0504), (0.0182, 0.0299, -0.0332)),
  "battery2": ((-0.095, -0.0375, 0.0038), (0.025, 0.0375, 0.0688)),
  "servo_mount": ((0.03, -0.0426, -0.0087), (0.1353, 0.081, 0.0813)),
}


def get_full_build_spec() -> mujoco.MjSpec:
  spec = get_spec()
  trunk = spec.body("trunk")
  for name, size, pos, mass in FULL_BUILD_MASSES:
    trunk.add_geom(
      name=name,
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=size,
      pos=pos,
      mass=mass,
      contype=0,
      conaffinity=0,
      group=4,
    )
  for name, (lo, hi) in FULL_BUILD_SHAPES.items():
    trunk.add_geom(
      name=f"{name}_collision",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=[(b - a) / 2 for a, b in zip(lo, hi, strict=True)],
      pos=[(b + a) / 2 for a, b in zip(lo, hi, strict=True)],
      density=0,
      group=3,
    )
  return spec


##
# Actuator config.
##

# All 12 joints are RS00s: the bench-identified model (armature, friction,
# 14 N*m falling to 0 at 33 rad/s) and the gains used on the real motors.
RS_DOG_ACTUATOR_CFG = DcMotorActuatorCfg(
  target_names_expr=(".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"),
  stiffness=STIFFNESS,
  damping=DAMPING,
  effort_limit=EFFORT_LIMIT,
  saturation_effort=SATURATION_EFFORT,
  velocity_limit=VELOCITY_LIMIT,
  armature=ARMATURE,
  frictionloss=FRICTIONLOSS,
)

##
# Keyframes.
##

# Crouched stance: feet under the hips, trunk about 0.20 m up (thigh 113 mm,
# hip-to-foot-centre 113.5 mm, foot radius 16.5 mm).
INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.21),
  joint_pos={
    ".*_hip_joint": 0.0,
    ".*_thigh_joint": 0.6,
    ".*_calf_joint": -1.2,
  },
  joint_vel={".*": 0.0},
)

# Long-leg variant, same joint angles: 2 x 0.213 m x cos(0.6) + foot radius.
LONG_INIT_STATE = replace(INIT_STATE, pos=(0.0, 0.0, 0.37))

##
# Collision config.
##

_foot_regex = "^[FR][LR]_foot_collision$"
_collision_regex = r".*_collision"

# Feet get rolling/torsional friction (condim 6) and win contact priority;
# everything else is frictionless (condim 1), as on Go1 and ElectroPup.
FULL_COLLISION = CollisionCfg(
  geom_names_expr=(_collision_regex,),
  contype=1,
  conaffinity=1,
  solref=(0.01, 1),
  condim={_foot_regex: 6, _collision_regex: 1},
  priority={_foot_regex: 1, ".*": 0},
  friction={_foot_regex: (1, 5e-3, 5e-4)},
)

##
# Final config.
##

RS_DOG_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(RS_DOG_ACTUATOR_CFG,),
  soft_joint_pos_limit_factor=0.9,
)


def get_rs_dog_robot_cfg(
  long_legs: bool = False, full_build: bool = False
) -> EntityCfg:
  """Get a fresh RS00 dog configuration instance.

  long_legs=True: the sim-only variant with Go2-length legs (2 x 21.3 cm).
  full_build=True: the real robot as built, 6.0 kg (FULL_BUILD_MASSES added).
  """
  assert not (long_legs and full_build), "full_build is for the real legs"
  spec_fn = get_spec
  if long_legs:
    spec_fn = get_long_spec
  elif full_build:
    spec_fn = get_full_build_spec
  return EntityCfg(
    init_state=LONG_INIT_STATE if long_legs else INIT_STATE,
    collisions=(FULL_COLLISION,),
    spec_fn=spec_fn,
    articulation=RS_DOG_ARTICULATION,
  )


RS_DOG_ACTION_SCALE: dict[str, float] = {
  name: 0.25 * EFFORT_LIMIT / STIFFNESS
  for name in RS_DOG_ACTUATOR_CFG.target_names_expr
}


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_rs_dog_robot_cfg())

  viewer.launch(robot.spec.compile())
