"""Measure how well a trained single actuator policy tracks target angles.

Two tests:
  1. Step response: start at rest at 0 rad, command a fixed target, record the
     angle. Reports rise time, overshoot, settling time and steady-state error,
     the usual numbers for judging a motor controller.
  2. Random tracking: targets resample every few seconds as in training. Reports
     the RMS and max angle error over the whole run.

Usage:
  uv run python scripts/tools/eval_single_actuator.py \
    --checkpoint logs/rsl_rl/single_actuator/<run>/model_299.pt
"""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import mjlab.tasks  # noqa: F401  (populates the task registry)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

TASK = "Mjlab-SingleActuator-TrackAngle"
SETTLE_TOL = 0.02  # rad. "Settled" once within this of the target for good.


def _make(num_envs: int, step_test: bool, checkpoint: str, device: str):
  env_cfg = load_env_cfg(TASK, play=True)
  env_cfg.scene.num_envs = num_envs
  if step_test:
    # Start every env at rest at 0 and never resample the target.
    reset = env_cfg.events["reset_joint"].params
    reset["position_range"] = (0.0, 0.0)
    reset["velocity_range"] = (0.0, 0.0)
    env_cfg.commands["target"].resampling_time_range = (1e9, 1e9)
  agent_cfg = load_rl_cfg(TASK)
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg=env_cfg, device=device),
    clip_actions=agent_cfg.clip_actions,
  )
  runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), device=device)
  runner.load(checkpoint, load_cfg={"actor": True}, strict=True, map_location=device)
  return env, runner.get_inference_policy(device=device)


@torch.no_grad()
def _rollout(env, policy, steps: int, targets: torch.Tensor | None = None):
  raw: ManagerBasedRlEnv = env.unwrapped
  obs, _ = env.reset()
  cmd = raw.command_manager.get_term("target")
  if targets is not None:
    cmd.target[:, 0] = targets
    obs = env.get_observations()
  asset = raw.scene["actuator"]
  angles, goals = [], []
  for _ in range(steps):
    obs, *_ = env.step(policy(obs))
    angles.append(asset.data.joint_pos[:, 0].clone())
    goals.append(cmd.target[:, 0].clone())
  return torch.stack(angles, 1).cpu(), torch.stack(goals, 1).cpu(), raw.step_dt


def _step_metrics(angle: torch.Tensor, target: float, dt: float) -> dict[str, float]:
  err = (target - angle).abs()
  # Rise time: 10% -> 90% of the step.
  frac = angle / target
  t10 = int((frac >= 0.1).nonzero()[0]) if (frac >= 0.1).any() else -1
  t90 = int((frac >= 0.9).nonzero()[0]) if (frac >= 0.9).any() else -1
  rise = (t90 - t10) * dt if t10 >= 0 and t90 >= 0 else math.nan
  overshoot = max(0.0, float((frac.max() - 1.0) * 100.0))
  outside = (err > SETTLE_TOL).nonzero()
  if len(outside) == 0:
    settle = 0.0
  elif int(outside[-1]) == len(err) - 1:
    settle = math.nan  # Never settled.
  else:
    settle = (int(outside[-1]) + 1) * dt
  tail = max(1, int(0.5 / dt))  # Last 0.5 s.
  return {
    "rise_s": rise,
    "overshoot_pct": overshoot,
    "settle_s": settle,
    "ss_err_rad": float(err[-tail:].mean()),
  }


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--out", default="single_actuator_eval.png")
  args = parser.parse_args()

  # 1. Step response.
  targets = torch.tensor([-1.5, -1.0, -0.5, -0.2, 0.2, 0.5, 1.0, 1.5])
  env, policy = _make(len(targets), True, args.checkpoint, args.device)
  angles, _, dt = _rollout(env, policy, steps=int(3.0 / 0.02), targets=targets)
  env.close()

  print(f"\nStep response (settle tolerance {SETTLE_TOL} rad):")
  print(
    f"{'target':>8} {'rise[s]':>8} {'overshoot[%]':>13} {'settle[s]':>10} "
    f"{'ss err[rad]':>12} {'ss err[deg]':>12}"
  )
  for i, tgt in enumerate(targets.tolist()):
    m = _step_metrics(angles[i], tgt, dt)
    print(
      f"{tgt:>8.2f} {m['rise_s']:>8.3f} {m['overshoot_pct']:>13.1f} "
      f"{m['settle_s']:>10.3f} {m['ss_err_rad']:>12.4f} "
      f"{math.degrees(m['ss_err_rad']):>12.2f}"
    )

  # 2. Random target tracking.
  env2, policy2 = _make(64, False, args.checkpoint, args.device)
  r_angles, r_goals, _ = _rollout(env2, policy2, steps=int(20.0 / dt))
  env2.close()
  err = torch.atan2(torch.sin(r_goals - r_angles), torch.cos(r_goals - r_angles))
  # Holding = the target has not changed for at least 0.5 s. The rest is the
  # arm travelling to a new target, where a large error is expected.
  changed = torch.zeros_like(r_goals, dtype=torch.bool)
  changed[:, 0] = True
  changed[:, 1:] = r_goals[:, 1:] != r_goals[:, :-1]
  since = torch.zeros_like(r_goals)
  for k in range(1, r_goals.shape[1]):
    since[:, k] = torch.where(changed[:, k], 0.0, since[:, k - 1] + dt)
  holding = since >= 0.5
  print("\nRandom tracking (64 envs x 20 s):")
  print(f"  RMS error, all time:     {err.pow(2).mean().sqrt():.4f} rad")
  print(f"  RMS error, holding:      {err[holding].pow(2).mean().sqrt():.4f} rad")
  print(f"  max error, holding:      {err[holding].abs().max():.4f} rad")

  # Plot.
  t = torch.arange(angles.shape[1]) * dt
  fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7))
  for i, tgt in enumerate(targets.tolist()):
    (line,) = ax1.plot(t, angles[i], label=f"{tgt:+.1f}")
    ax1.axhline(tgt, color=line.get_color(), ls="--", lw=0.8)
  ax1.set(title="Step response (dashed = target)", xlabel="time [s]")
  ax1.set_ylabel("angle [rad]")
  ax1.legend(ncol=4, fontsize=8)
  t2 = torch.arange(r_angles.shape[1]) * dt
  ax2.plot(t2, r_goals[0], "k--", lw=1, label="target")
  ax2.plot(t2, r_angles[0], label="angle")
  ax2.set(title="Random tracking, env 0", xlabel="time [s]", ylabel="angle [rad]")
  ax2.legend()
  fig.tight_layout()
  fig.savefig(args.out, dpi=120)
  print(f"\nPlot saved to {Path(args.out).resolve()}")


if __name__ == "__main__":
  main()
