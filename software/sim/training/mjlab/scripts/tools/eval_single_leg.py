"""Measure how well a trained single leg policy tracks hip and knee targets.

Two tests:
  1. Step response: start at rest hanging straight down, command a fixed
     (hip, knee) target pair, record both angles. Reports settling time,
     overshoot and steady-state error per joint.
  2. Random tracking: targets resample every few seconds as in training. Reports
     RMS and max error per joint while holding, and the peak motor torque.

Usage:
  uv run python scripts/tools/eval_single_leg.py \
    --checkpoint logs/rsl_rl/single_leg/<run>/model_799.pt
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

TASK = "Mjlab-SingleLeg-TrackJoints"
JOINTS = ("hip", "knee")
SETTLE_TOL = 0.02  # rad. "Settled" once within this of the target for good.
# (hip, knee) step targets [rad]: single joints, both together, opposite signs.
STEPS = (
  (0.5, 0.0),
  (0.0, 0.5),
  (1.0, 0.0),
  (0.0, -1.0),
  (0.8, 0.8),
  (-0.8, 0.8),
  (1.2, -1.2),
  (-1.2, -1.2),
)


def _make(num_envs: int, step_test: bool, checkpoint: str, device: str):
  env_cfg = load_env_cfg(TASK, play=True)
  env_cfg.scene.num_envs = num_envs
  if step_test:
    # Start every env at rest hanging down and never resample the target.
    reset = env_cfg.events["reset_leg"].params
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
    cmd.target[:] = targets
    obs = env.get_observations()
  asset = raw.scene["leg"]
  angles, goals, torques = [], [], []
  for _ in range(steps):
    obs, *_ = env.step(policy(obs))
    angles.append(asset.data.joint_pos.clone())
    goals.append(cmd.target.clone())
    torques.append(asset.data.actuator_force.clone())
  # Shapes: [num_envs, steps, 2].
  return (
    torch.stack(angles, 1).cpu(),
    torch.stack(goals, 1).cpu(),
    torch.stack(torques, 1).cpu(),
    raw.step_dt,
  )


def _step_metrics(angle: torch.Tensor, target: float, dt: float) -> dict[str, float]:
  err = (target - angle).abs()
  overshoot = (
    max(0.0, float((angle / target).max() - 1.0) * 100.0) if target else math.nan
  )
  outside = (err > SETTLE_TOL).nonzero()
  if len(outside) == 0:
    settle = 0.0
  elif int(outside[-1]) == len(err) - 1:
    settle = math.nan  # Never settled.
  else:
    settle = (int(outside[-1]) + 1) * dt
  tail = max(1, int(0.5 / dt))  # Last 0.5 s.
  return {
    "settle_s": settle,
    "overshoot_pct": overshoot,
    "ss_err_deg": math.degrees(float(err[-tail:].mean())),
  }


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--out", default="single_leg_eval.png")
  args = parser.parse_args()

  # 1. Step response.
  targets = torch.tensor(STEPS)
  env, policy = _make(len(targets), True, args.checkpoint, args.device)
  angles, _, torques, dt = _rollout(env, policy, int(3.0 / 0.02), targets)
  env.close()

  print(f"\nStep response from hanging down (settle tolerance {SETTLE_TOL} rad):")
  print(
    f"{'hip,knee target':>16} | {'joint':>5} {'settle[s]':>10} "
    f"{'overshoot[%]':>13} {'ss err[deg]':>12} {'peak torque':>12}"
  )
  for i, (h, k) in enumerate(STEPS):
    for j, name in enumerate(JOINTS):
      m = _step_metrics(angles[i, :, j], (h, k)[j], dt)
      label = f"{h:+.1f},{k:+.1f}" if j == 0 else ""
      print(
        f"{label:>16} | {name:>5} {m['settle_s']:>10.2f} "
        f"{m['overshoot_pct']:>13.1f} {m['ss_err_deg']:>12.2f} "
        f"{torques[i, :, j].abs().max():>10.2f} Nm"
      )

  # 2. Random target tracking.
  env2, policy2 = _make(64, False, args.checkpoint, args.device)
  r_angles, r_goals, r_torques, _ = _rollout(env2, policy2, int(20.0 / dt))
  env2.close()
  err = r_goals - r_angles
  # Holding = neither target has changed for at least 1 s. The rest is the leg
  # travelling to a new target, where a large error is expected.
  changed = torch.zeros(r_goals.shape[:2], dtype=torch.bool)
  changed[:, 0] = True
  changed[:, 1:] = (r_goals[:, 1:] != r_goals[:, :-1]).any(-1)
  since = torch.zeros(r_goals.shape[:2])
  for k in range(1, r_goals.shape[1]):
    since[:, k] = torch.where(changed[:, k], 0.0, since[:, k - 1] + dt)
  holding = since >= 1.0
  print("\nRandom tracking (64 envs x 20 s):")
  for j, name in enumerate(JOINTS):
    e = err[..., j][holding]
    print(
      f"  {name:>4}: RMS holding {math.degrees(e.pow(2).mean().sqrt()):.2f} deg, "
      f"max holding {math.degrees(e.abs().max()):.2f} deg, "
      f"peak torque {r_torques[..., j].abs().max():.2f} N*m"
    )

  # Plot: hip and knee step responses, then one random-tracking env.
  t = torch.arange(angles.shape[1]) * dt
  fig, axes = plt.subplots(3, 1, figsize=(9, 10))
  for j, name in enumerate(JOINTS):
    ax = axes[j]
    for i, tgt in enumerate(STEPS):
      (line,) = ax.plot(t, angles[i, :, j], label=f"{tgt[0]:+.1f},{tgt[1]:+.1f}")
      ax.axhline(tgt[j], color=line.get_color(), ls="--", lw=0.8)
    ax.set(title=f"{name} step response (dashed = target)", xlabel="time [s]")
    ax.set_ylabel("angle [rad]")
    ax.legend(ncol=4, fontsize=7, title="hip,knee target", title_fontsize=7)
  t2 = torch.arange(r_angles.shape[1]) * dt
  ax = axes[2]
  for j, name in enumerate(JOINTS):
    (line,) = ax.plot(t2, r_angles[0, :, j], label=f"{name} angle")
    ax.plot(t2, r_goals[0, :, j], "--", color=line.get_color(), lw=1)
  ax.set(title="Random tracking, env 0 (dashed = target)", xlabel="time [s]")
  ax.set_ylabel("angle [rad]")
  ax.legend()
  fig.tight_layout()
  fig.savefig(args.out, dpi=120)
  print(f"\nPlot saved to {Path(args.out).resolve()}")


if __name__ == "__main__":
  main()
