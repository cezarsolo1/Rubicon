"""Single actuator constants: one gravity-loaded hinge on a fixed base."""

from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

##
# MJCF and assets.
##

SINGLE_ACTUATOR_XML: Path = (
  MJLAB_SRC_PATH
  / "asset_zoo"
  / "robots"
  / "single_actuator"
  / "xmls"
  / "single_actuator.xml"
)
assert SINGLE_ACTUATOR_XML.exists()


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(SINGLE_ACTUATOR_XML))


##
# Actuator config.
##

# Bare RobStride RS00, identified from MIT-mode tests on the real motor
# (~/Rubicon/sysid_run1, 2026-10-19). The fitted sim matched held-out steps at
# kp 20 / kd 1 within 0.46 deg RMS.
STIFFNESS = 20.0  # kp [N*m/rad], sent to the motor in each MIT frame.
DAMPING = 1.0  # kd [N*m*s/rad], same.
# Motor physics: 14 N*m at standstill falling linearly to 0 at 33 rad/s (fits the
# real steps).
SATURATION_EFFORT = 14.0  # [N*m], RS00 peak (stall) torque.
EFFORT_LIMIT = 14.0  # [N*m], what the real motor can deliver.
VELOCITY_LIMIT = 33.0  # [rad/s], no-load speed.
# Our safety cap. The MIT frame has no torque limit, so both the hardware loop and
# the sim (ClampedJointPositionAction) keep each target within
# MAX_TARGET_OFFSET of the measured angle: spring torque <= TORQUE_CAP.
# 5 N*m (rated continuous) was used first; raised to 10 after it ran cleanly.
TORQUE_CAP = 10.0  # [N*m]
MAX_TARGET_OFFSET = TORQUE_CAP / STIFFNESS  # [rad]
# Command latency, randomized in training: 0-20 ms (physics steps of 5 ms),
# held for ~1 s at a time. A 20 ms stale reading made the 5 N*m policy
# oscillate on hardware before the loop was fixed.
DELAY_MAX_STEPS = 4
ARMATURE = 0.018  # Rotor inertia through the 10:1 gearbox [kg*m^2], measured.
FRICTIONLOSS = 0.15  # Dry friction [N*m], measured (0.11 moving, ~0.19 to start).

SINGLE_ACTUATOR_ACTUATOR_CFG = DcMotorActuatorCfg(
  target_names_expr=("joint",),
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

INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.0),
  joint_pos={"joint": 0.0},
  joint_vel={".*": 0.0},
)

SINGLE_ACTUATOR_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(SINGLE_ACTUATOR_ACTUATOR_CFG,),
)


def get_single_actuator_robot_cfg() -> EntityCfg:
  """Get a fresh single actuator configuration instance."""
  return EntityCfg(
    init_state=INIT_STATE,
    spec_fn=get_spec,
    articulation=SINGLE_ACTUATOR_ARTICULATION,
  )


SINGLE_ACTUATOR_ACTION_SCALE: dict[str, float] = {
  "joint": 0.25 * TORQUE_CAP / STIFFNESS,
}


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_single_actuator_robot_cfg())

  viewer.launch(robot.spec.compile())
