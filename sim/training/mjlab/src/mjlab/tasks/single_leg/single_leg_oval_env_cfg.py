"""Single leg: step the foot around an oval, forward, backward or not at all.

The first gait task. The policy is not given target angles. It gets a direction
command (+1 forward, -1 backward, 0 stop) and a phase clock (where on the oval
the foot should be now, as cos and sin), and has to produce the stepping motion
itself. Forward is the walking direction: the foot moves backward along the
bottom of the oval (stance, pushing the ground) and forward along the top
(swing). Stop freezes the clock, so the foot holds its place on the oval.

The oval is the one already run on the real leg with the tracking policy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.single_leg.single_leg_constants import (
  CALF_LENGTH,
  MAX_TARGET_OFFSET,
  TARGET_LIMIT,
  THIGH_LENGTH,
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
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.single_actuator.single_actuator_env_cfg import (
  ClampedJointPositionActionCfg,
)
from mjlab.tasks.single_leg.single_leg_env_cfg import (
  JOINT_NAMES,
  single_leg_ppo_runner_cfg,
)
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_LEG_CFG = SceneEntityCfg("leg", joint_names=JOINT_NAMES, preserve_order=True)


# Leg geometry. Angles: 0 = hanging straight down, positive = swinging backward.
# Foot position (x forward, z up) is relative to the hip axis.


def foot_position(joint_pos: torch.Tensor) -> torch.Tensor:
  """[..., 2] (hip, knee) -> [..., 2] foot (x, z) [m]."""
  hip, knee = joint_pos[..., 0], joint_pos[..., 1]
  x = -THIGH_LENGTH * torch.sin(hip) - CALF_LENGTH * torch.sin(hip + knee)
  z = -THIGH_LENGTH * torch.cos(hip) - CALF_LENGTH * torch.cos(hip + knee)
  return torch.stack([x, z], dim=-1)


def leg_ik(foot: torch.Tensor) -> torch.Tensor:
  """[..., 2] foot (x, z) -> [..., 2] (hip, knee), knee bent backward (> 0)."""
  x, z = foot[..., 0], foot[..., 1]
  c = (x**2 + z**2 - THIGH_LENGTH**2 - CALF_LENGTH**2) / (
    2 * THIGH_LENGTH * CALF_LENGTH
  )
  knee = torch.acos(c.clamp(-1.0, 1.0))
  hip = torch.atan2(-x, -z) - torch.atan2(
    CALF_LENGTH * torch.sin(knee), THIGH_LENGTH + CALF_LENGTH * torch.cos(knee)
  )
  return torch.stack([hip, knee], dim=-1)


# Command: direction + phase clock on the oval.


class OvalGaitCommand(CommandTerm):
  cfg: OvalGaitCommandCfg

  def __init__(self, cfg: OvalGaitCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.asset: Entity = env.scene[cfg.entity_name]
    self.joint_ids, _ = self.asset.find_joints(JOINT_NAMES, preserve_order=True)
    self.direction = torch.zeros(self.num_envs, device=self.device)
    self.phase = torch.zeros(self.num_envs, device=self.device)
    centre = foot_position(torch.tensor(cfg.centre_pose, device=self.device))
    self.centre = centre
    self.radii = torch.tensor(cfg.radii, device=self.device)
    self._choices = torch.tensor([-1.0, 0.0, 1.0], device=self.device)
    self._probs = torch.tensor(cfg.direction_probs, device=self.device)
    self.metrics["foot_error_mm"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    """What the policy sees: (direction, cos phase, sin phase)."""
    return torch.stack(
      [self.direction, torch.cos(self.phase), torch.sin(self.phase)], dim=-1
    )

  @property
  def foot_target(self) -> torch.Tensor:
    """Where the foot should be now, [num_envs, 2] (x, z) [m]."""
    ring = torch.stack([torch.cos(self.phase), torch.sin(self.phase)], dim=-1)
    return self.centre + self.radii * ring

  @property
  def joint_target(self) -> torch.Tensor:
    """Joint angles that put the foot on target, [num_envs, 2]."""
    return leg_ik(self.foot_target)

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    # New episodes start anywhere on the oval; direction changes keep the phase.
    ids = slice(None) if env_ids is None else env_ids
    n = self.phase[ids].shape[0]
    self.phase[ids] = torch.rand(n, device=self.device) * 2 * math.pi
    return super().reset(env_ids)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    pick = torch.multinomial(self._probs, len(env_ids), replacement=True)
    self.direction[env_ids] = self._choices[pick]

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    if env_ids is not None:
      return  # Reset path: no time passes.
    # Forward walks front -> bottom -> back -> top: the phase decreases.
    rate = 2 * math.pi / self.cfg.period_s
    self.phase -= self.direction * rate * self._env.step_dt
    self.phase = torch.remainder(self.phase, 2 * math.pi)

  def _update_metrics(self) -> None:
    pos = self.asset.data.joint_pos[:, self.joint_ids]
    err = (foot_position(pos) - self.foot_target).norm(dim=-1)
    self.metrics["foot_error_mm"] = err * 1000.0


@dataclass(kw_only=True)
class OvalGaitCommandCfg(CommandTermCfg):
  entity_name: str
  # Same oval as run on the real leg: centred on the foot position at hip -0.4,
  # knee 0.8 (hip -36..-6 deg, knee 19..62 deg along the way).
  centre_pose: tuple[float, float] = (-0.4, 0.8)
  radii: tuple[float, float] = (0.04, 0.015)  # [m] forward/back, up/down
  period_s: float = 2.0  # One lap.
  direction_probs: tuple[float, float, float] = (0.4, 0.2, 0.4)  # back, stop, fwd

  def build(self, env: ManagerBasedRlEnv) -> OvalGaitCommand:
    return OvalGaitCommand(self, env)


# Observations and rewards.


def gait_command(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """(direction, cos phase, sin phase). Shape: [num_envs, 3]."""
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  return cmd


def gait_joint_error(
  env: ManagerBasedRlEnv, command_name: str = "gait"
) -> torch.Tensor:
  """IK target - angle per joint. Critic only: the actor must work it out."""
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, OvalGaitCommand)
  return term.joint_target - term.asset.data.joint_pos[:, term.joint_ids]


def track_gait_joints(
  env: ManagerBasedRlEnv, std: float, command_name: str = "gait"
) -> torch.Tensor:
  """Coarse: gaussian in the summed squared joint error to the IK target."""
  err = gait_joint_error(env, command_name)
  return torch.exp(-(err**2).sum(dim=-1) / std**2)


def track_foot(
  env: ManagerBasedRlEnv, std: float, command_name: str = "gait"
) -> torch.Tensor:
  """Fine: gaussian in the foot's distance from its point on the oval [m]."""
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, OvalGaitCommand)
  pos = term.asset.data.joint_pos[:, term.joint_ids]
  err = foot_position(pos) - term.foot_target
  return torch.exp(-(err**2).sum(dim=-1) / std**2)


# Environment config.


def single_leg_oval_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  actor_terms = {
    "joint_pos": ObservationTermCfg(
      func=joint_pos_rel,
      params={"asset_cfg": _LEG_CFG},
      noise=Unoise(n_min=-0.002, n_max=0.002),
    ),
    "joint_vel": ObservationTermCfg(
      func=joint_vel_rel,
      params={"asset_cfg": _LEG_CFG},
      noise=Unoise(n_min=-0.07, n_max=0.07),
    ),
    "gait": ObservationTermCfg(func=gait_command, params={"command_name": "gait"}),
    "last_action": ObservationTermCfg(func=last_action),
  }
  critic_terms = {
    name: ObservationTermCfg(func=t.func, params=t.params)
    for name, t in actor_terms.items()
  }
  critic_terms["joint_error"] = ObservationTermCfg(func=gait_joint_error)
  observations = {
    "actor": ObservationGroupCfg(actor_terms, enable_corruption=not play),
    "critic": ObservationGroupCfg(critic_terms, enable_corruption=False),
  }

  actions: dict[str, ActionTermCfg] = {
    "joint_pos": ClampedJointPositionActionCfg(
      entity_name="leg",
      actuator_names=JOINT_NAMES,
      scale=TARGET_LIMIT,
      use_default_offset=True,
      max_offset=MAX_TARGET_OFFSET,
    ),
  }

  commands = {
    "gait": OvalGaitCommandCfg(
      entity_name="leg",
      resampling_time_range=(2.0, 5.0),
    ),
  }

  events = {
    "reset_leg": EventTermCfg(
      func=reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.8, 0.8),
        "velocity_range": (-0.5, 0.5),
        "asset_cfg": _LEG_CFG,
      },
    ),
  }

  rewards = {
    "track_joints": RewardTermCfg(
      func=track_gait_joints, weight=1.0, params={"std": 0.25}
    ),
    "track_foot": RewardTermCfg(func=track_foot, weight=1.0, params={"std": 0.01}),
    "joint_vel": RewardTermCfg(
      func=joint_vel_l2, weight=-0.001, params={"asset_cfg": _LEG_CFG}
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


def single_leg_oval_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = single_leg_ppo_runner_cfg()
  cfg.experiment_name = "single_leg_oval"
  cfg.max_iterations = 1500
  return cfg
