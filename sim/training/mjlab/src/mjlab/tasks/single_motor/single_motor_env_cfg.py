"""Single motor: hold a target angle.

One motor with an inertial load. The policy sees the angle error to a random
target and the joint velocity, and outputs a torque. Designed to be easy to
reproduce on real hardware (e.g. a RobStride RS00).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.actuator.xml_actuator import XmlActuatorCfg
from mjlab.entity import Entity, EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import joint_vel_rel, reset_joints_by_offset, time_out
from mjlab.envs.mdp.actions import JointEffortActionCfg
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
from mjlab.viewer import ViewerConfig

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_XML: Path = Path(__file__).parent / "single_motor.xml"
_MOTOR_CFG = SceneEntityCfg("motor", joint_names=("motor_joint",))

# Entity.


def _get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(_XML))


def _get_motor_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=_get_spec,
    articulation=EntityArticulationInfoCfg(
      actuators=(XmlActuatorCfg(target_names_expr=("motor_joint",)),),
    ),
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, 0.0),
      joint_pos={"motor_joint": 0.0},
      joint_vel={".*": 0.0},
    ),
  )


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
  target_range: tuple[float, float] = (-math.pi / 2, math.pi / 2)

  def build(self, env: ManagerBasedRlEnv) -> TargetAngleCommand:
    return TargetAngleCommand(self, env)


# Observations and rewards.


def angle_error(
  env: ManagerBasedRlEnv,
  command_name: str = "target",
  asset_cfg: SceneEntityCfg = _MOTOR_CFG,
) -> torch.Tensor:
  """target - angle, wrapped to [-pi, pi]. Shape: [num_envs, 1]."""
  asset: Entity = env.scene[asset_cfg.name]
  pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
  err = env.command_manager.get_command(command_name) - pos
  return torch.atan2(torch.sin(err), torch.cos(err))


def hold_target_reward(
  env: ManagerBasedRlEnv,
  command_name: str = "target",
  asset_cfg: SceneEntityCfg = _MOTOR_CFG,
  scale: float = 0.3,
) -> torch.Tensor:
  """1 when exactly on target, falling off as a gaussian of the angle error."""
  err = angle_error(env, command_name, asset_cfg).squeeze(-1)
  return torch.exp(-((err / scale) ** 2))


def velocity_penalty(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _MOTOR_CFG
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.joint_vel[:, asset_cfg.joint_ids].squeeze(-1) ** 2


def action_rate_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
  a = env.action_manager.action
  prev = env.action_manager.prev_action
  return ((a - prev) ** 2).sum(dim=-1)


# Environment config.


def _make_env_cfg() -> ManagerBasedRlEnvCfg:
  actor_terms = {
    "angle_error": ObservationTermCfg(
      func=angle_error,
      params={"command_name": "target", "asset_cfg": _MOTOR_CFG},
    ),
    "velocity": ObservationTermCfg(
      func=joint_vel_rel,
      params={"asset_cfg": _MOTOR_CFG},
    ),
  }
  observations = {
    "actor": ObservationGroupCfg(actor_terms, enable_corruption=False),
    "critic": ObservationGroupCfg({**actor_terms}),
  }

  actions: dict[str, ActionTermCfg] = {
    "effort": JointEffortActionCfg(
      entity_name="motor",
      actuator_names=("motor_joint",),
      scale=1.0,
    ),
  }

  commands = {
    "target": TargetAngleCommandCfg(
      entity_name="motor",
      resampling_time_range=(3.0, 6.0),
    ),
  }

  events = {
    "reset_motor": EventTermCfg(
      func=reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-math.pi / 2, math.pi / 2),
        "velocity_range": (-0.5, 0.5),
        "asset_cfg": _MOTOR_CFG,
      },
    ),
  }

  rewards = {
    "on_target": RewardTermCfg(func=hold_target_reward, weight=1.0),
    "velocity": RewardTermCfg(func=velocity_penalty, weight=-0.01),
    "action_rate": RewardTermCfg(func=action_rate_penalty, weight=-0.05),
  }

  terminations = {
    "time_out": TerminationTermCfg(func=time_out, time_out=True),
  }

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"motor": _get_motor_cfg()},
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
      entity_name="motor",
      body_name="arm",
      distance=1.2,
      elevation=-35.0,
      azimuth=90.0,
    ),
    # 0.005 s physics x 4 = 50 Hz policy, comfortable for a CAN-bus motor.
    sim=SimulationCfg(mujoco=MujocoCfg(timestep=0.005, disableflags=("contact",))),
    decimation=4,
    episode_length_s=10.0,
  )


def single_motor_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = _make_env_cfg()
  if play:
    cfg.episode_length_s = 1e10
  return cfg


def single_motor_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(32, 32),
      activation="elu",
      obs_normalization=False,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(32, 32),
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
    experiment_name="single_motor",
    save_interval=50,
    num_steps_per_env=24,
    max_iterations=300,
  )
