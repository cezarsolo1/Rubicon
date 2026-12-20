from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  rs_dog_flat_env_cfg,
  rs_dog_rough_env_cfg,
  rs_dog_stairs_env_cfg,
  stairs_demo_cfg,
)
from .rl_cfg import rs_dog_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-RsDog",
  env_cfg=rs_dog_flat_env_cfg(),
  play_env_cfg=rs_dog_flat_env_cfg(play=True),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Round 14: the robot as built (6.0 kg, second battery, servo mount), round 2c
# recipe from scratch with a 13 N*m cap and a slightly higher step target (9 cm).
register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-RsDog-FullBuild",
  env_cfg=rs_dog_flat_env_cfg(full_build=True, torque_cap=13.0, step_height=0.09),
  play_env_cfg=rs_dog_flat_env_cfg(
    play=True, full_build=True, torque_cap=13.0, step_height=0.09
  ),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Round 15: the same robot and cap as round 14, with the plain Go1 recipe
# (round 1 rewards, no observation history) as the baseline.
register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-RsDog-FullBuild-Go1Recipe",
  env_cfg=rs_dog_flat_env_cfg(
    full_build=True, torque_cap=13.0, history=0, base_recipe=True
  ),
  play_env_cfg=rs_dog_flat_env_cfg(
    play=True, full_build=True, torque_cap=13.0, history=0, base_recipe=True
  ),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Round 16: the Go1 recipe (round 15) plus a pull for higher steps (8 cm) and
# no hopping, on the robot as built at 13 N*m.
register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-RsDog-FullBuild-LiftSteps",
  env_cfg=rs_dog_flat_env_cfg(
    full_build=True, torque_cap=13.0, history=0, base_recipe=True, lift_steps=1
  ),
  play_env_cfg=rs_dog_flat_env_cfg(
    play=True,
    full_build=True,
    torque_cap=13.0,
    history=0,
    base_recipe=True,
    lift_steps=1,
  ),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Round 17: round 16 fine-tuned with a stronger pull for higher steps and pay
# for quick swings (lift_steps=2).
register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-RsDog-FullBuild-LiftSteps2",
  env_cfg=rs_dog_flat_env_cfg(
    full_build=True, torque_cap=13.0, history=0, base_recipe=True, lift_steps=2
  ),
  play_env_cfg=rs_dog_flat_env_cfg(
    play=True,
    full_build=True,
    torque_cap=13.0,
    history=0,
    base_recipe=True,
    lift_steps=2,
  ),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Round 18: round 17 fine-tuned with more step pull and looser joints
# (lift_steps=3).
register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-RsDog-FullBuild-LiftSteps3",
  env_cfg=rs_dog_flat_env_cfg(
    full_build=True, torque_cap=13.0, history=0, base_recipe=True, lift_steps=3
  ),
  play_env_cfg=rs_dog_flat_env_cfg(
    play=True,
    full_build=True,
    torque_cap=13.0,
    history=0,
    base_recipe=True,
    lift_steps=3,
  ),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Round 19: Unitree's Go2 recipe (unitree_rl_gym) on the robot as built,
# 13 N*m, no observation history (as there).
register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-RsDog-FullBuild-Go2Recipe",
  env_cfg=rs_dog_flat_env_cfg(
    full_build=True, torque_cap=13.0, history=0, go2_recipe=True
  ),
  play_env_cfg=rs_dog_flat_env_cfg(
    play=True, full_build=True, torque_cap=13.0, history=0, go2_recipe=True
  ),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Round 13: round 2c with the torque cap raised from 10 to 12 N*m.
register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-RsDog-Cap12",
  env_cfg=rs_dog_flat_env_cfg(torque_cap=12.0),
  play_env_cfg=rs_dog_flat_env_cfg(play=True, torque_cap=12.0),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Round 12: higher but slow steps, fine-tuned from round 2c (same inputs).
register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-RsDog-HighSteps",
  env_cfg=rs_dog_flat_env_cfg(high_steps=True),
  play_env_cfg=rs_dog_flat_env_cfg(play=True, high_steps=True),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Same policy, play mode always commands zero velocity: hold position.
register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-RsDog-Stand",
  env_cfg=rs_dog_flat_env_cfg(),
  play_env_cfg=rs_dog_flat_env_cfg(play=True, stand=True),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Round 1 and round 2 checkpoints: no observation history (45 inputs).
register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-RsDog-NoHistory",
  env_cfg=rs_dog_flat_env_cfg(history=0, capped=False),
  play_env_cfg=rs_dog_flat_env_cfg(play=True, history=0, capped=False),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Round 4: stairs up to 10 cm, with a height scan of the ground.
register_mjlab_task(
  task_id="Mjlab-Velocity-Stairs-RsDog",
  env_cfg=rs_dog_stairs_env_cfg(),
  play_env_cfg=rs_dog_stairs_env_cfg(play=True),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Round 4, blind: stairs up to 10 cm without a camera (feels the steps).
register_mjlab_task(
  task_id="Mjlab-Velocity-Stairs-RsDog-Blind",
  env_cfg=rs_dog_stairs_env_cfg(blind=True),
  play_env_cfg=rs_dog_stairs_env_cfg(play=True, blind=True),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Round 5: the standard rough-terrain recipe (stairs 0-10 cm, slopes, bumps),
# blind, trained from scratch.
register_mjlab_task(
  task_id="Mjlab-Velocity-Rough-RsDog-Blind",
  env_cfg=rs_dog_rough_env_cfg(),
  play_env_cfg=rs_dog_rough_env_cfg(play=True),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Round 6: stairs only (up and down, 0-10 cm), blind, with a gait clock so the
# feet lift ~7 cm in a trot.
register_mjlab_task(
  task_id="Mjlab-Velocity-StairsGait-RsDog-Blind",
  env_cfg=rs_dog_rough_env_cfg(stairs_only=True, gait=True),
  play_env_cfg=rs_dog_rough_env_cfg(play=True, stairs_only=True, gait=True),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Round 7: the recipe as written: the policy sees the height map (as the
# OAK-D Lite will provide), stairs only (up and down, 0-10 cm), forward only.
# Also the teacher for a blind student later.
register_mjlab_task(
  task_id="Mjlab-Velocity-StairsRecipe-RsDog",
  env_cfg=rs_dog_rough_env_cfg(stairs_only=True, blind=False),
  play_env_cfg=rs_dog_rough_env_cfg(play=True, stairs_only=True, blind=False),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Round 8 (sim only): round 7 on a long-leg variant with Unitree Go2 leg
# lengths (2 x 21.3 cm instead of 11.3 cm), same RS00 motors and 10 N*m cap,
# stairs up and down to 25 cm. How tall a step do longer legs buy?
register_mjlab_task(
  task_id="Mjlab-Velocity-StairsRecipe-RsDogLong",
  env_cfg=rs_dog_rough_env_cfg(stairs_only=True, blind=False, long_legs=True),
  play_env_cfg=rs_dog_rough_env_cfg(
    play=True, stairs_only=True, blind=False, long_legs=True
  ),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Round 9 (sim only): round 8 with the cap raised from 10 to 14 N*m, the RS00's
# own maximum (the real deploy programs still cap at 10).
register_mjlab_task(
  task_id="Mjlab-Velocity-StairsRecipe-RsDogLong14",
  env_cfg=rs_dog_rough_env_cfg(
    stairs_only=True, blind=False, long_legs=True, torque_cap=14.0
  ),
  play_env_cfg=rs_dog_rough_env_cfg(
    play=True, stairs_only=True, blind=False, long_legs=True, torque_cap=14.0
  ),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Round 10 (sim only): round 9 (Go2-length legs, 14 N*m) with climbing fixes:
# tight speed tracking, a reward for height gained, a gentler up-stairs
# curriculum and speeds up to 0.8 m/s (round 9 stopped at the first step).
register_mjlab_task(
  task_id="Mjlab-Velocity-StairsClimb-RsDogLong14",
  env_cfg=rs_dog_rough_env_cfg(
    stairs_only=True, blind=False, long_legs=True, torque_cap=14.0, climb=True
  ),
  play_env_cfg=rs_dog_rough_env_cfg(
    play=True,
    stairs_only=True,
    blind=False,
    long_legs=True,
    torque_cap=14.0,
    climb=True,
  ),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Watch round 10 on one 23 cm staircase, up (play only; training config is
# round 10's so checkpoints load).
register_mjlab_task(
  task_id="Mjlab-Velocity-StairsClimb-RsDogLong14-Up23",
  env_cfg=rs_dog_rough_env_cfg(
    stairs_only=True, blind=False, long_legs=True, torque_cap=14.0, climb=True
  ),
  play_env_cfg=stairs_demo_cfg(
    rs_dog_rough_env_cfg(
      play=True,
      stairs_only=True,
      blind=False,
      long_legs=True,
      torque_cap=14.0,
      climb=True,
    ),
    height=0.23,
  ),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Round 11 (sim only): round 10 plus a reward for facing straight up or down
# the stairs (round 10 crabbed up 23 cm steps ~43 deg off), no turn commands.
# Fine-tuned from a round 10 checkpoint.
register_mjlab_task(
  task_id="Mjlab-Velocity-StairsStraight-RsDogLong14",
  env_cfg=rs_dog_rough_env_cfg(
    stairs_only=True,
    blind=False,
    long_legs=True,
    torque_cap=14.0,
    climb=True,
    straight=True,
  ),
  play_env_cfg=rs_dog_rough_env_cfg(
    play=True,
    stairs_only=True,
    blind=False,
    long_legs=True,
    torque_cap=14.0,
    climb=True,
    straight=True,
  ),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Watch round 11 climb straight up one 10 cm staircase (play only).
register_mjlab_task(
  task_id="Mjlab-Velocity-StairsStraight-RsDogLong14-Up10",
  env_cfg=rs_dog_rough_env_cfg(
    stairs_only=True,
    blind=False,
    long_legs=True,
    torque_cap=14.0,
    climb=True,
    straight=True,
  ),
  play_env_cfg=stairs_demo_cfg(
    rs_dog_rough_env_cfg(
      play=True,
      stairs_only=True,
      blind=False,
      long_legs=True,
      torque_cap=14.0,
      climb=True,
      straight=True,
    ),
    height=0.10,
  ),
  rl_cfg=rs_dog_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
