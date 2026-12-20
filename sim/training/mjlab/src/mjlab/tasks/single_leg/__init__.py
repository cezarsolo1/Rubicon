from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.single_leg.single_leg_env_cfg import (
  single_leg_env_cfg,
  single_leg_ppo_runner_cfg,
)
from mjlab.tasks.single_leg.single_leg_oval_env_cfg import (
  single_leg_oval_env_cfg,
  single_leg_oval_ppo_runner_cfg,
)

register_mjlab_task(
  task_id="Mjlab-SingleLeg-TrackJoints",
  env_cfg=single_leg_env_cfg(),
  play_env_cfg=single_leg_env_cfg(play=True),
  rl_cfg=single_leg_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Mjlab-SingleLeg-Oval",
  env_cfg=single_leg_oval_env_cfg(),
  play_env_cfg=single_leg_oval_env_cfg(play=True),
  rl_cfg=single_leg_oval_ppo_runner_cfg(),
)
