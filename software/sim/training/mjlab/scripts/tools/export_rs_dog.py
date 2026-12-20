"""Export the RS00 dog walking policy to ONNX for running on the real robot.

Writes two files next to the checkpoint:
  rs_dog_policy.onnx   the network (input: observations, output: 12 actions)
  rs_dog_policy.json   what the hardware loop must reproduce: observation terms
                       in order with sizes, joint order, default (stance) angles,
                       action scale, joint ranges, control rate and PD gains

Then checks that ONNX Runtime gives the same outputs as PyTorch on real
observations from a simulated rollout.

Usage:
  uv run python scripts/tools/export_rs_dog.py \
    --checkpoint logs/rsl_rl/rs_dog_velocity/<run>/model_2999.pt
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

import mjlab.tasks  # noqa: F401  (populates the task registry)
from mjlab.asset_zoo.robots.rs_dog import rs_dog_constants as k
from mjlab.asset_zoo.robots.single_actuator import single_actuator_constants as rs00
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionAction
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Velocity-Flat-RsDog"
NAME = "rs_dog_policy"
HOW = {
  "base_ang_vel": "IMU angular velocity in the body frame [rad/s] (x fwd, y left, z up)",
  "projected_gravity": "gravity direction in the body frame, unit vector; level = 0,0,-1",
  "joint_pos": "joint angle - default_joint_pos [rad]",
  "joint_vel": "joint velocity [rad/s]",
  "actions": "previous raw network output",
  "command": "vx [m/s], vy [m/s], yaw rate [rad/s]",
}


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument(
    "--task", default=TASK, help="Mjlab-Velocity-Flat-RsDog-NoHistory for round 1"
  )
  args = parser.parse_args()
  out_dir = Path(args.checkpoint).parent

  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.scene.num_envs = 64
  agent_cfg = load_rl_cfg(args.task)
  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu")
  env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(args.task)
  assert runner_cls is not None
  runner = runner_cls(env, asdict(agent_cfg), device="cpu")
  runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True)
  runner.export_policy_to_onnx(str(out_dir), f"{NAME}.onnx")
  onnx_path = out_dir / f"{NAME}.onnx"

  term = raw_env.action_manager.get_term("joint_pos")
  assert isinstance(term, JointPositionAction)
  joints = list(term.target_names)
  scale = term.scale
  offset = term.offset
  scale = scale[0].tolist() if isinstance(scale, torch.Tensor) else [scale] * 12
  offset = offset[0].tolist() if isinstance(offset, torch.Tensor) else [offset] * 12
  # The env's torque cap (target clamped to +/- cap/kp around the joint), so a
  # policy trained at 13 N*m is deployed at 13, not the default 10.
  max_offset = getattr(term.cfg, "max_offset", None)
  effort_limit = (
    float(max_offset) * k.STIFFNESS if max_offset is not None else rs00.TORQUE_CAP
  )
  robot = raw_env.scene["robot"]
  default = robot.data.default_joint_pos
  assert default is not None
  mjm = raw_env.sim.mj_model
  ranges = [mjm.joint(f"robot/{j}").range.tolist() for j in joints]
  obs_mgr = raw_env.observation_manager
  # With history, each term's last `history` steps are stacked (oldest first)
  # before the next term; size is one step's worth.
  history = max(int(env_cfg.observations["actor"].history_length or 0), 1)
  observation = [
    {"name": n, "size": int(d[0]) // history, "how": HOW[n]}
    for n, d in zip(
      obs_mgr.active_terms["actor"], obs_mgr.group_obs_term_dim["actor"], strict=True
    )
  ]
  contract = {
    "task": args.task,
    "checkpoint": str(args.checkpoint),
    "control_rate_hz": 1.0 / raw_env.step_dt,
    "joints": joints,
    "angle_convention": "0 = leg straight down; hip roll + = foot to the left, "
    "hip pitch + = leg backward, knee + = lower leg backward",
    "observation": observation,
    "history_length": history,
    "history_layout": "per term: [term(t-h+1) ... term(t)], then the next term; "
    "on the first step every slot holds that step's value",
    "observation_normalization": "inside the ONNX model",
    "action": {
      "how": "target = action * action_scale + action_offset (per joint)",
      "action_scale": scale,
      "action_offset": offset,
      "clip": None,
    },
    "default_joint_pos": default[0].tolist(),
    "joint_range_rad": ranges,
    "pd_gains": {
      "kp": k.STIFFNESS,
      "kd": k.DAMPING,
      "effort_limit": effort_limit,
      "motor_peak_torque": rs00.SATURATION_EFFORT,
      "note": "the motor's own position loop must use these (RS00 MIT mode)",
    },
  }
  (out_dir / f"{NAME}.json").write_text(json.dumps(contract, indent=2))
  attach_metadata_to_onnx(str(onnx_path), {"contract": json.dumps(contract)})

  # Check ONNX against PyTorch on real observations.
  policy = runner.get_inference_policy(device="cpu")
  sess = ort.InferenceSession(str(onnx_path))
  in_name = sess.get_inputs()[0].name
  obs, _ = env.reset()
  worst = 0.0
  with torch.no_grad():
    for _ in range(200):
      torch_act = policy(obs)
      for row, expected in zip(obs["actor"].numpy(), torch_act.numpy(), strict=True):
        out = sess.run(None, {in_name: row[None].astype(np.float32)})[0]
        worst = max(worst, float(np.abs(np.asarray(out)[0] - expected).max()))
      obs, *_ = env.step(torch_act)
  env.close()

  inp = sess.get_inputs()[0]
  print(f"\nExported {onnx_path}\n         {out_dir / f'{NAME}.json'}")
  print(f"ONNX input '{inp.name}' shape {inp.shape}")
  print(f"joints: {joints}")
  print(f"Max |ONNX - PyTorch| over 200 steps x 64 envs: {worst:.2e}")


if __name__ == "__main__":
  main()
