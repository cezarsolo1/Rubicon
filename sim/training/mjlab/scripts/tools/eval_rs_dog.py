"""Measure how the RS00 dog walking policy handles steady speed commands.

For each command (forward, sideways, turning, standing) several robots walk for
8 s with that one command, no pushes. Reported per command, over the last 5 s:
actual speed vs commanded, falls, how high the feet lift, how much of the time
each foot is on the ground, and the motor torques (peak and RMS, for the 10 N*m
safety cap and the 5 N*m rated torque of the RS00).

Usage:
  uv run python scripts/tools/eval_rs_dog.py \
    --checkpoint logs/rsl_rl/rs_dog_velocity/<run>/model_2999.pt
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

TASK = "Mjlab-Velocity-Flat-RsDog"
# (vx [m/s], vy [m/s], yaw rate [rad/s]).
COMMANDS = (
  (0.0, 0.0, 0.0),
  (0.3, 0.0, 0.0),
  (0.6, 0.0, 0.0),
  (1.0, 0.0, 0.0),
  (-0.4, 0.0, 0.0),
  (0.0, 0.3, 0.0),
  (0.0, 0.0, 0.6),
  (0.4, 0.0, 0.4),
)
COPIES = 8
FOOT_RADIUS = 0.0165


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument(
    "--task", default=TASK, help="Mjlab-Velocity-Flat-RsDog-NoHistory for rounds 1-2"
  )
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--seconds", type=float, default=8.0)
  args = parser.parse_args()

  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.scene.num_envs = len(COMMANDS) * COPIES
  twist = env_cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.resampling_time_range = (1e9, 1e9)
  twist.heading_command = False
  twist.ranges.heading = None
  twist.rel_standing_envs = 0.0
  twist.rel_forward_envs = 0.0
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
  cmd_term = raw.command_manager.get_term("twist")
  assert isinstance(cmd_term, UniformVelocityCommand)
  contact = raw.scene.sensors["feet_ground_contact"]
  site_ids, _ = robot.find_sites(("FR", "FL", "RR", "RL"), preserve_order=True)
  target = torch.tensor(COMMANDS, device=args.device).repeat_interleave(COPIES, 0)

  obs, _ = env.reset()
  steps = int(args.seconds / raw.step_dt)
  settle = int(3.0 / raw.step_dt)
  vel, lift, on_ground, tq = [], [], [], []
  fell = torch.zeros(raw.num_envs, dtype=torch.bool, device=args.device)
  with torch.no_grad():
    for i in range(steps):
      cmd_term.vel_command_b[:] = target
      obs = env.get_observations()
      obs, _, dones, _ = env.step(policy(obs))
      fell |= dones.bool() & (i < steps - 1)
      if i < settle:
        continue
      d = robot.data
      vel.append(
        torch.cat([d.root_link_lin_vel_b[:, :2], d.root_link_ang_vel_b[:, 2:]], 1)
      )
      lift.append(d.site_pos_w[:, site_ids, 2] - FOOT_RADIUS)
      found = contact.data.found
      assert found is not None
      on_ground.append((found.reshape(raw.num_envs, -1) > 0).float())
      tq.append(d.actuator_force.abs())
  env.close()

  vel_t = torch.stack(vel, 1)  # [envs, t, 3]
  lift_t = torch.stack(lift, 1)  # [envs, t, 4]
  ground_t = torch.stack(on_ground, 1)
  tq_t = torch.stack(tq, 1)  # [envs, t, 12], joints FL..RR x (hip, thigh, calf)
  print(
    f"\n{'command vx vy yaw':>20} | {'actual vx vy yaw':>20} | falls | "
    f"{'foot lift':>9} | {'on ground':>9} | {'all feet up':>11} | "
    "peak tq hip/thigh/knee | rms tq"
  )
  for k, c in enumerate(COMMANDS):
    s = slice(k * COPIES, (k + 1) * COPIES)
    a = vel_t[s].mean((0, 1))
    peak = tq_t[s].amax((0, 1)).reshape(4, 3).amax(0)
    rms = tq_t[s].pow(2).mean().sqrt()
    max_lift = lift_t[s].amax(1).mean() * 100  # Highest lift per foot, cm.
    # Share of time with no foot on the ground: hopping / jumping.
    flight = (ground_t[s].sum(-1) == 0).float().mean() * 100
    print(
      f"{c[0]:+6.2f} {c[1]:+6.2f} {c[2]:+6.2f} | {a[0]:+6.2f} {a[1]:+6.2f} "
      f"{a[2]:+6.2f} | {int(fell[s].sum()):3d}/{COPIES} | {max_lift:6.1f} cm | "
      f"{ground_t[s].mean() * 100:7.0f} % | {flight:9.0f} % | "
      f"{peak[0]:5.1f} {peak[1]:5.1f} "
      f"{peak[2]:5.1f} N*m  | {rms:4.2f}"
    )


if __name__ == "__main__":
  main()
