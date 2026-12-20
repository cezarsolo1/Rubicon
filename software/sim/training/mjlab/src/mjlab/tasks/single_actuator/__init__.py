from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.single_actuator.single_actuator_env_cfg import (
  single_actuator_env_cfg,
  single_actuator_ppo_runner_cfg,
)

register_mjlab_task(
  task_id="Mjlab-SingleActuator-TrackAngle",
  env_cfg=single_actuator_env_cfg(),
  play_env_cfg=single_actuator_env_cfg(play=True),
  rl_cfg=single_actuator_ppo_runner_cfg(),
)
