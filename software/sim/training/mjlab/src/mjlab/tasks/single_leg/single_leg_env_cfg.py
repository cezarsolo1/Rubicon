"""Single leg: hip and knee track random target angles.

Same recipe as the single actuator task, with two joints that load each other:
moving the hip swings the whole calf, so the policy has to coordinate both. The
policy outputs position targets for the RS00 PD actuators in the asset constants,
clamped near the measured angle exactly like the hardware loop does it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.single_leg.single_leg_constants import (
  MAX_TARGET_OFFSET,
  TARGET_LIMIT,
  get_single_leg_robot_cfg,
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
from mjlab.tasks.single_actuator.single_actuator_env_cfg import (
  ClampedJointPositionActionCfg,
)
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

JOINT_NAMES = ("hip_joint", "knee_joint")
_LEG_CFG = SceneEntityCfg("leg", joint_names=JOINT_NAMES, preserve_order=True)

# Target ranges per joint [rad], kept inside the +-90 deg stops so the stops are
# never the target.
HIP_TARGET_RANGE = (-TARGET_LIMIT, TARGET_LIMIT)
KNEE_TARGET_RANGE = (-TARGET_LIMIT, TARGET_LIMIT)


# Command: a random target angle per joint.


class JointTargetCommand(CommandTerm):
  cfg: JointTargetCommandCfg

  def __init__(self, cfg: JointTargetCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.asset: Entity = env.scene[cfg.entity_name]
    self.joint_ids, _ = self.asset.find_joints(cfg.joint_names, preserve_order=True)
    n = len(cfg.joint_names)
    self.target = torch.zeros(self.num_envs, n, device=self.device)
    lo, hi = zip(*cfg.target_ranges, strict=True)
    self._lo = torch.tensor(lo, device=self.device)
    self._hi = torch.tensor(hi, device=self.device)
    for name in cfg.joint_names:
      self.metrics[f"{name}_error"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self.target

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    r = torch.rand(len(env_ids), len(self._lo), device=self.device)
    self.target[env_ids] = self._lo + r * (self._hi - self._lo)

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    pass

  def _update_metrics(self) -> None:
    err = (self.target - self.asset.data.joint_pos[:, self.joint_ids]).abs()
    for i, name in enumerate(self.cfg.joint_names):
      self.metrics[f"{name}_error"] = err[:, i]


@dataclass(kw_only=True)
class JointTargetCommandCfg(CommandTermCfg):
  entity_name: str
  joint_names: tuple[str, ...] = JOINT_NAMES
  target_ranges: tuple[tuple[float, float], ...] = field(
    default_factory=lambda: (HIP_TARGET_RANGE, KNEE_TARGET_RANGE)
  )

  def build(self, env: ManagerBasedRlEnv) -> JointTargetCommand:
    return JointTargetCommand(self, env)


# Observations and rewards.


def joint_target_error(
  env: ManagerBasedRlEnv,
  command_name: str = "target",
  asset_cfg: SceneEntityCfg = _LEG_CFG,
) -> torch.Tensor:
  """target - angle per joint. Shape: [num_envs, num_joints]."""
  asset: Entity = env.scene[asset_cfg.name]
  pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
  return env.command_manager.get_command(command_name) - pos


def track_joints_reward(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str = "target",
  asset_cfg: SceneEntityCfg = _LEG_CFG,
) -> torch.Tensor:
  """1 when every joint is on target, gaussian in the summed squared error."""
  err = joint_target_error(env, command_name, asset_cfg)
  return torch.exp(-(err**2).sum(dim=-1) / std**2)


# Environment config.


def single_leg_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  actor_terms = {
    "joint_pos": ObservationTermCfg(
      func=joint_pos_rel,
      params={"asset_cfg": _LEG_CFG},
      # Real RS00 encoder: position noise is negligible; keep a little for margin.
      noise=Unoise(n_min=-0.002, n_max=0.002),
    ),
    "joint_vel": ObservationTermCfg(
      func=joint_vel_rel,
      params={"asset_cfg": _LEG_CFG},
      # Real RS00 velocity noise has std 0.039 rad/s; uniform +-0.07 matches it.
      noise=Unoise(n_min=-0.07, n_max=0.07),
    ),
    "joint_error": ObservationTermCfg(
      func=joint_target_error,
      params={"command_name": "target", "asset_cfg": _LEG_CFG},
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
      entity_name="leg",
      actuator_names=JOINT_NAMES,
      # Action +-1 maps to +-TARGET_LIMIT around straight down, the target range.
      scale=TARGET_LIMIT,
      use_default_offset=True,
      max_offset=MAX_TARGET_OFFSET,
    ),
  }

  commands = {
    "target": JointTargetCommandCfg(
      entity_name="leg",
      resampling_time_range=(3.0, 6.0),
    ),
  }

  events = {
    "reset_leg": EventTermCfg(
      func=reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-TARGET_LIMIT, TARGET_LIMIT),
        "velocity_range": (-0.5, 0.5),
        "asset_cfg": _LEG_CFG,
      },
    ),
  }

  rewards = {
    "track_joints": RewardTermCfg(
      func=track_joints_reward, weight=1.0, params={"std": 0.25}
    ),
    "joint_vel": RewardTermCfg(
      func=joint_vel_l2, weight=-0.005, params={"asset_cfg": _LEG_CFG}
    ),
    "torque": RewardTermCfg(
      func=joint_torques_l2, weight=-0.001, params={"asset_cfg": _LEG_CFG}
    ),
    "action_rate": RewardTermCfg(func=action_rate_l2, weight=-0.01),
  }

  terminations = {
    "time_out": TerminationTermCfg(func=time_out, time_out=True),
  }

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"leg": get_single_leg_robot_cfg()},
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
      entity_name="leg",
      body_name="base",
      distance=0.8,
      elevation=-10.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(mujoco=MujocoCfg(timestep=0.005, disableflags=("contact",))),
    decimation=4,
    episode_length_s=1e10 if play else 10.0,
  )


# RL config.


def single_leg_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(128, 128),
      activation="elu",
      obs_normalization=False,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(128, 128),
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
    experiment_name="single_leg",
    save_interval=50,
    num_steps_per_env=24,
    max_iterations=800,
  )
