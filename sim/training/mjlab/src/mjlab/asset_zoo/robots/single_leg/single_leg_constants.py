"""Single leg constants: the real bench leg, a hip and a knee RS00 on a clamp."""

from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import DcMotorActuatorCfg
from mjlab.asset_zoo.robots.single_actuator.single_actuator_constants import (
  ARMATURE,
  DAMPING,
  DELAY_MAX_STEPS,
  EFFORT_LIMIT,
  FRICTIONLOSS,
  SATURATION_EFFORT,
  STIFFNESS,
  TORQUE_CAP,
  VELOCITY_LIMIT,
)
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

##
# MJCF and assets.
##

SINGLE_LEG_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "single_leg" / "xmls" / "single_leg.xml"
)
assert SINGLE_LEG_XML.exists()


# Link lengths [m], same as the XML (measured on the real leg).
THIGH_LENGTH = 0.115  # hip axis to knee axis
CALF_LENGTH = 0.115  # knee axis to foot tip


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(SINGLE_LEG_XML))


##
# Actuator config.
##

# Both joints are RS00s, so they reuse the bench-identified motor model, gains,
# torque cap and delay from the single actuator. The leg adds little inertia (the
# hip sees ~0.006 kg*m^2 of links on top of the 0.018 armature) and at most
# ~0.42 N*m of gravity torque, so kp 20 / kd 1 still suits it.
MAX_TARGET_OFFSET = TORQUE_CAP / STIFFNESS  # [rad], same clamp as the bench motor.
# Joint stops are +-90 deg; targets stay inside them with some margin.
TARGET_LIMIT = 1.2  # [rad], ~69 deg.

SINGLE_LEG_ACTUATOR_CFG = DcMotorActuatorCfg(
  target_names_expr=("hip_joint", "knee_joint"),
  stiffness=STIFFNESS,
  damping=DAMPING,
  effort_limit=EFFORT_LIMIT,
  saturation_effort=SATURATION_EFFORT,
  velocity_limit=VELOCITY_LIMIT,
  armature=ARMATURE,
  frictionloss=FRICTIONLOSS,
  delay_min_lag=0,
  delay_max_lag=DELAY_MAX_STEPS,
  delay_update_period=200,
)

##
# Final config.
##

# Leg hanging straight down, the pose it is powered on in.
INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.0),
  joint_pos={".*": 0.0},
  joint_vel={".*": 0.0},
)

SINGLE_LEG_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(SINGLE_LEG_ACTUATOR_CFG,),
)


def get_single_leg_robot_cfg() -> EntityCfg:
  """Get a fresh single leg configuration instance."""
  return EntityCfg(
    init_state=INIT_STATE,
    spec_fn=get_spec,
    articulation=SINGLE_LEG_ARTICULATION,
  )


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_single_leg_robot_cfg())

  viewer.launch(robot.spec.compile())
