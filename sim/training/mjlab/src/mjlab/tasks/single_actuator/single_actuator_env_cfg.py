"""Single actuator: track a random target angle.

The policy sees where the joint is, how fast it moves, how far it is from the
target, and what it did last step. It outputs a position target for the PD
actuator defined in the asset constants.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.single_actuator.single_actuator_constants import (
  MAX_TARGET_OFFSET,
  get_single_actuator_robot_cfg,
)
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import (
  action_rate_l2,
  joint_pos_rel,
  joint_torques_l2,
  joint_vel_l2,
  joint_vel_rel,
  last_action,
  reset_joints_by_offset,
  time_out,
)
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import (
  ObservationGroupCfg,
  ObservationTermCfg,
)
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_JOINT_CFG = SceneEntityCfg("actuator", joint_names=("joint",))

# Command: a random target angle.


class TargetAngleCommand(CommandTerm):
  cfg: TargetAngleCommandCfg

  def __init__(self, cfg: TargetAngleCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.asset: Entity = env.scene[cfg.entity_name]
    self.target = torch.zeros(self.num_envs, 1, device=self.device)
    self.metrics["angle_error"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self.target

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    lo, hi = self.cfg.target_range
    self.target[env_ids, 0] = (
      torch.rand(len(env_ids), device=self.device) * (hi - lo) + lo
    )

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    pass

  def _update_metrics(self) -> None:
    pos = self.asset.data.joint_pos[:, 0]
    self.metrics["angle_error"] = (self.target[:, 0] - pos).abs()


@dataclass(kw_only=True)
class TargetAngleCommandCfg(CommandTermCfg):
  entity_name: str
  # Stay inside the joint range (+-3.14) so the stop is never the target.
  target_range: tuple[float, float] = (-math.pi / 2, math.pi / 2)

  def build(self, env: ManagerBasedRlEnv) -> TargetAngleCommand:
    return TargetAngleCommand(self, env)


# Action: position target, clamped like the hardware loop does it.


class ClampedJointPositionAction(JointPositionAction):
  cfg: ClampedJointPositionActionCfg

  def process_actions(self, actions: torch.Tensor) -> None:
    """Keep the target within max_offset of the measured angle.

    Same rule as deploy_single_actuator.py, which enforces the torque cap this
    way because the RS00's MIT frame has no torque limit.
    """
    super().process_actions(actions)
    pos = self._entity.data.joint_pos[:, self._target_ids]
    off = self.cfg.max_offset
    self._processed_actions = torch.clamp(
      self._processed_actions, min=pos - off, max=pos + off
    )


@dataclass(kw_only=True)
class ClampedJointPositionActionCfg(JointPositionActionCfg):
  max_offset: float

  def build(self, env: ManagerBasedRlEnv) -> ClampedJointPositionAction:
    return ClampedJointPositionAction(self, env)


# Observations.


def target_angle_error(
  env: ManagerBasedRlEnv,
  command_name: str = "target",
  asset_cfg: SceneEntityCfg = _JOINT_CFG,
) -> torch.Tensor:
  """target - angle, wrapped to [-pi, pi]. Shape: [num_envs, 1]."""
  asset: Entity = env.scene[asset_cfg.name]
  pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
  err = env.command_manager.get_command(command_name) - pos
  return torch.atan2(torch.sin(err), torch.cos(err))


# Rewards.


def track_angle_reward(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str = "target",
  asset_cfg: SceneEntityCfg = _JOINT_CFG,
) -> torch.Tensor:
  """1 on target, falling off as a gaussian of the angle error."""
  err = target_angle_error(env, command_name, asset_cfg).squeeze(-1)
  return torch.exp(-((err / std) ** 2))


# Environment config.


def single_actuator_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  actor_terms = {
    "joint_pos": ObservationTermCfg(
      func=joint_pos_rel,
      params={"asset_cfg": _JOINT_CFG},
      # Real RS00 encoder: position noise is negligible; keep a little for margin.
      noise=Unoise(n_min=-0.002, n_max=0.002),
    ),
    "joint_vel": ObservationTermCfg(
      func=joint_vel_rel,
      params={"asset_cfg": _JOINT_CFG},
      # Real RS00 velocity noise has std 0.039 rad/s; uniform +-0.07 matches it.
      noise=Unoise(n_min=-0.07, n_max=0.07),
    ),
    "angle_error": ObservationTermCfg(
      func=target_angle_error,
      params={"command_name": "target", "asset_cfg": _JOINT_CFG},
    ),
    "last_action": ObservationTermCfg(func=last_action),
  }
  # The critic sees the same terms without noise.
  critic_terms = {
    name: ObservationTermCfg(func=t.func, params=t.params)
    for name, t in actor_terms.items()
  }
  observations = {
    "actor": ObservationGroupCfg(actor_terms, enable_corruption=not play),
    "critic": ObservationGroupCfg(critic_terms, enable_corruption=False),
  }

  actions: dict[str, ActionTermCfg] = {
    "joint_pos": ClampedJointPositionActionCfg(
      entity_name="actuator",
      actuator_names=("joint",),
      # Action +-1 maps to +-pi/2, the full target range.
      scale=math.pi / 2,
      use_default_offset=True,
      max_offset=MAX_TARGET_OFFSET,
    ),
  }

  commands = {
    "target": TargetAngleCommandCfg(
      entity_name="actuator",
      resampling_time_range=(3.0, 6.0),
    ),
  }

  events = {
    "reset_joint": EventTermCfg(
      func=reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-math.pi / 2, math.pi / 2),
        "velocity_range": (-0.5, 0.5),
        "asset_cfg": _JOINT_CFG,
      },
    ),
  }

  rewards = {
    "track_angle": RewardTermCfg(
      func=track_angle_reward, weight=1.0, params={"std": 0.25}
    ),
    "joint_vel": RewardTermCfg(
      func=joint_vel_l2, weight=-0.005, params={"asset_cfg": _JOINT_CFG}
    ),
    "torque": RewardTermCfg(
      func=joint_torques_l2, weight=-0.001, params={"asset_cfg": _JOINT_CFG}
    ),
    "action_rate": RewardTermCfg(func=action_rate_l2, weight=-0.01),
  }

  terminations = {
    "time_out": TerminationTermCfg(func=time_out, time_out=True),
  }

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"actuator": get_single_actuator_robot_cfg()},
      num_envs=1,
      env_spacing=1.0,
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="actuator",
      body_name="output",
      distance=1.0,
      elevation=-35.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(mujoco=MujocoCfg(timestep=0.005, disableflags=("contact",))),
    decimation=4,
    episode_length_s=1e10 if play else 10.0,
  )


# RL config.


def single_actuator_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(64, 64),
      activation="elu",
      obs_normalization=False,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(64, 64),
      activation="elu",
      obs_normalization=False,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.005,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.98,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="single_actuator",
    save_interval=50,
    num_steps_per_env=24,
    max_iterations=300,
  )
