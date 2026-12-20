"""Watch the single actuator policy and print what it does, live.

Opens the simulation window and, in the terminal, prints a row every few control
steps comparing the real joint state with what the policy commands:

  target   the random goal angle the policy is asked to reach
  angle    where the arm really is
  error    target - angle
  vel      real joint speed
  action   raw policy output (roughly -1..1)
  motor    motor target angle = action x scale (pi/2); this is what the policy
           tells the PD motor to aim for
  torque   torque the motor actually applies (DC curve: 14 N*m peak)

Usage:
  uv run python scripts/tools/single_actuator_live.py \
    --checkpoint logs/rsl_rl/single_actuator/2026-10-14_01-53-36/model_299.pt
  # Terminal only, no window:
  uv run python scripts/tools/single_actuator_live.py --checkpoint ... --no-viewer
"""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401  (populates the task registry)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.viewer import NativeMujocoViewer

TASK = "Mjlab-SingleActuator-TrackAngle"
HEADER = (
  f"{'time[s]':>8} {'target':>8} {'angle':>8} {'error':>8} {'vel':>8} "
  f"{'action':>8} {'motor':>8} {'torque':>8}\n"
  f"{'':>8} {'[deg]':>8} {'[deg]':>8} {'[deg]':>8} {'[rad/s]':>8} "
  f"{'[-]':>8} {'[deg]':>8} {'[N*m]':>8}"
)


class PrintingPolicy:
  """Calls the trained policy and prints the state it acted on."""

  def __init__(self, policy, env: ManagerBasedRlEnv, every: int):
    self.policy = policy
    self.env = env
    self.every = every
    self.calls = 0
    self.rows = 0
    self.last_target: float | None = None
    action_cfg = env.cfg.actions["joint_pos"]
    assert isinstance(action_cfg, JointPositionActionCfg)
    assert isinstance(action_cfg.scale, float)
    self.scale = action_cfg.scale

  def __call__(self, obs) -> torch.Tensor:
    action = self.policy(obs)
    env = self.env
    asset = env.scene["actuator"]
    command = env.command_manager.get_command("target")
    assert command is not None
    target = float(command[0, 0])
    angle = float(asset.data.joint_pos[0, 0])
    vel = float(asset.data.joint_vel[0, 0])
    torque = float(asset.data.actuator_force[0, 0])
    a = float(action[0, 0])
    new_target = self.last_target is not None and target != self.last_target
    self.last_target = target

    if self.calls % self.every == 0 or new_target:
      if self.rows % 20 == 0:
        print("\n" + HEADER)
      err = math.atan2(math.sin(target - angle), math.cos(target - angle))
      t = float(env.episode_length_buf[0]) * env.step_dt
      print(
        f"{t:8.2f} {math.degrees(target):8.1f} {math.degrees(angle):8.1f} "
        f"{math.degrees(err):8.1f} {vel:8.2f} {a:8.3f} "
        f"{math.degrees(a * self.scale):8.1f} {torque:8.2f}"
        + ("   <- new target" if new_target else "")
      )
      self.rows += 1
    self.calls += 1
    return action


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument(
    "--every", type=int, default=5, help="print every N control steps (50/s)"
  )
  parser.add_argument("--no-viewer", action="store_true")
  parser.add_argument("--seconds", type=float, default=20.0, help="with --no-viewer")
  args = parser.parse_args()

  env_cfg = load_env_cfg(TASK, play=True)
  env_cfg.scene.num_envs = 1
  agent_cfg = load_rl_cfg(TASK)
  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
  env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), device=args.device)
  runner.load(
    args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=args.device
  )
  policy = PrintingPolicy(
    runner.get_inference_policy(device=args.device), raw_env, args.every
  )

  if args.no_viewer:
    obs, _ = env.reset()
    with torch.no_grad():
      for _ in range(int(args.seconds / raw_env.step_dt)):
        obs, *_ = env.step(policy(obs))
  else:
    NativeMujocoViewer(env, policy).run()
  env.close()


if __name__ == "__main__":
  main()
