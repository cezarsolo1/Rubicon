"""Test an RS00 dog stairs policy on stairs of one fixed step height at a time.

For every step height, robots start at the bottom of a staircase (inverted
pyramid: walking forward climbs 5 steps UP) or on top of one (pyramid: walking
forward goes 5 steps DOWN), get a steady forward command and walk for
--seconds. A run counts as made it if the robot gets past the last step (3 m from
the tile centre) at least 4 steps higher (up) or lower (down) than it started,
without falling. Also reported:
how far from the tile centre it got, falls, highest foot lift, and peak / RMS motor torques.

Usage:
  uv run python scripts/tools/eval_rs_dog_stairs.py \
    --checkpoint logs/rsl_rl/rs_dog_velocity/<run>/model_5500.pt
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401  (populates the task registry)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.terrains.config import pyramid_stairs, pyramid_stairs_inv
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

TASK = "Mjlab-Velocity-StairsRecipe-RsDog"
FOOT_RADIUS = 0.0165


def run(args, direction: str, height: float) -> dict[str, float]:
  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.scene.num_envs = args.robots
  stairs = pyramid_stairs_inv if direction == "up" else pyramid_stairs
  assert env_cfg.scene.terrain is not None
  env_cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=10.0,
    num_rows=2,
    num_cols=4,
    curriculum=False,
    sub_terrains={"stairs": stairs(proportion=1.0, step_height_range=(height, height))},
  )
  env_cfg.events.pop("randomize_terrain", None)
  twist = env_cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.resampling_time_range = (1e9, 1e9)
  twist.rel_standing_envs = 0.0
  agent_cfg = load_rl_cfg(args.task)
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg=env_cfg, device=args.device),
    clip_actions=agent_cfg.clip_actions,
  )
  runner_cls = load_runner_cls(args.task)
  assert runner_cls is not None
  runner = runner_cls(env, asdict(agent_cfg), device=args.device)
  runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True)
  policy = runner.get_inference_policy(device=args.device)

  raw: ManagerBasedRlEnv = env.unwrapped
  robot = raw.scene["robot"]
  cmd = raw.command_manager.get_term("twist")
  assert isinstance(cmd, UniformVelocityCommand)
  feet = raw.scene["foot_height_scan"]
  obs, _ = env.reset()
  target = torch.tensor([args.speed, 0.0, 0.0], device=args.device)
  with torch.no_grad():  # Land and settle (standing) before measuring.
    for _ in range(int(1.0 / raw.step_dt)):
      cmd.vel_command_b[:] = 0.0
      obs, _, _, _ = env.step(policy(env.get_observations()))
  z0 = robot.data.root_link_pos_w[:, 2].clone()
  origin = raw.scene.env_origins[:, :2]
  fell = torch.zeros(raw.num_envs, dtype=torch.bool, device=args.device)
  best_dz = torch.zeros(raw.num_envs, device=args.device)
  dist = torch.zeros(raw.num_envs, device=args.device)
  lift = torch.zeros(raw.num_envs, device=args.device)
  tq_peak = torch.zeros(3, device=args.device)
  tq_sq, n = torch.zeros((), device=args.device), 0
  sign = 1.0 if direction == "up" else -1.0
  with torch.no_grad():
    for _ in range(int(args.seconds / raw.step_dt)):
      cmd.vel_command_b[:] = target
      obs = env.get_observations()
      obs, _, dones, _ = env.step(policy(obs))
      fell |= dones.bool()
      alive = ~fell
      pos = robot.data.root_link_pos_w
      dz = (pos[:, 2] - z0) * sign
      best_dz = torch.where(alive, torch.maximum(best_dz, dz), best_dz)
      d = torch.norm(pos[:, :2] - origin, dim=1)  # From the tile centre.
      dist = torch.where(alive, torch.maximum(dist, d), dist)
      lift = torch.maximum(lift, (feet.data.heights - FOOT_RADIUS).amax(1))
      tq = robot.data.actuator_force.abs()  # [envs, 12], legs x (hip, thigh, calf)
      tq_peak = torch.maximum(tq_peak, tq[alive].reshape(-1, 4, 3).amax((0, 1)))
      tq_sq += tq[alive].pow(2).sum()
      n += int(alive.sum()) * tq.shape[1]
  env.close()
  # Past the last step (the 5 steps span 1.5-3.0 m from the tile centre) and
  # at least 4 steps higher / lower, without falling.
  made_it = (dist > 3.0) & (best_dz >= 4 * height - 0.01) & ~fell
  return {
    "made_it": made_it.float().mean().item() * 100,
    "fell": fell.float().mean().item() * 100,
    "steps": (best_dz / height).clamp(max=5).mean().item(),
    "dist": dist.mean().item(),
    "lift": lift.mean().item() * 100,
    "hip": tq_peak[0].item(),
    "thigh": tq_peak[1].item(),
    "knee": tq_peak[2].item(),
    "rms": (tq_sq / max(n, 1)).sqrt().item(),
  }


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument("--task", default=TASK)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--robots", type=int, default=32)
  parser.add_argument("--speed", type=float, default=0.3, help="forward [m/s]")
  parser.add_argument("--seconds", type=float, default=30.0)
  parser.add_argument("--heights", default="2,4,6,8,10", help="step heights [cm]")
  parser.add_argument("--directions", default="up,down")
  args = parser.parse_args()

  results = []
  for direction in args.directions.split(","):
    for h in (int(x) for x in args.heights.split(",")):
      results.append((direction, h, run(args, direction, h / 100)))
  print(
    f"\n{'stairs':>6} {'step':>5} | {'made it':>7} | {'fell':>5} | "
    f"{'steps done':>10} | {'walked':>6} | {'foot lift':>9} | peak tq hip/thigh/knee | rms"
  )
  for direction, h, r in results:
    print(
      f"{direction:>6} {h:3d}cm | {r['made_it']:6.0f}% | {r['fell']:4.0f}% | "
      f"{r['steps']:6.1f} of 5 | {r['dist']:4.1f} m | {r['lift']:6.1f} cm | "
      f"{r['hip']:5.1f} {r['thigh']:5.1f} {r['knee']:5.1f} N*m | {r['rms']:4.2f}"
    )


if __name__ == "__main__":
  main()
