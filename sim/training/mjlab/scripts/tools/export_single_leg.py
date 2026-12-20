"""Export a single leg policy to ONNX for running on the real leg.

Writes two files next to the checkpoint (NAME = single_leg_policy for the
tracking task, single_leg_oval_policy for the oval gait task):
  NAME.onnx   the network (input: observations, output: 2 joint actions)
  NAME.json   everything the hardware loop must reproduce: observation order
              and sizes, action scale, control rate, PD gains, and for the gait
              task the oval and phase clock

Then checks that ONNX Runtime gives the same outputs as PyTorch on real
observations from a simulated rollout.

Usage:
  uv run python scripts/tools/export_single_leg.py \
    --checkpoint logs/rsl_rl/single_leg/<run>/model_799.pt
  uv run python scripts/tools/export_single_leg.py --task Mjlab-SingleLeg-Oval \
    --checkpoint logs/rsl_rl/single_leg_oval/<run>/model_1499.pt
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
from mjlab.asset_zoo.robots.single_leg import single_leg_constants as k
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.tasks.single_leg.single_leg_env_cfg import JOINT_NAMES
from mjlab.tasks.single_leg.single_leg_oval_env_cfg import OvalGaitCommandCfg

NAMES = {
  "Mjlab-SingleLeg-TrackJoints": "single_leg_policy",
  "Mjlab-SingleLeg-Oval": "single_leg_oval_policy",
}
# How to compute each actor observation term on hardware.
HOW = {
  "joint_pos": "angle - default [rad]",
  "joint_vel": "joint velocity [rad/s]",
  "joint_error": "target - angle [rad]",
  "gait": "direction (+1 fwd, -1 back, 0 stop), cos(phase), sin(phase)",
  "last_action": "previous raw network output",
}


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument("--task", default="Mjlab-SingleLeg-TrackJoints")
  args = parser.parse_args()
  TASK, NAME = args.task, NAMES[args.task]
  out_dir = Path(args.checkpoint).parent

  env_cfg = load_env_cfg(TASK, play=True)
  env_cfg.scene.num_envs = 64
  agent_cfg = load_rl_cfg(TASK)
  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu")
  env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), device="cpu")
  runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True)

  runner.export_policy_to_onnx(str(out_dir), f"{NAME}.onnx")
  onnx_path = out_dir / f"{NAME}.onnx"

  action_cfg = env_cfg.actions["joint_pos"]
  assert isinstance(action_cfg, JointPositionActionCfg)
  obs_mgr = raw_env.observation_manager
  observation = [
    {"name": n, "size": int(dims[0]), "how": HOW[n]}
    for n, dims in zip(
      obs_mgr.active_terms["actor"], obs_mgr.group_obs_term_dim["actor"], strict=True
    )
  ]
  contract = {
    "task": TASK,
    "checkpoint": str(args.checkpoint),
    "control_rate_hz": 1.0 / raw_env.step_dt,
    "joints": list(JOINT_NAMES),
    "angle_convention": "0 = hanging straight down, positive = swings backward",
    "observation": observation,
    "observation_normalization": False,
    "action": {
      "how": "motor_target = action * action_scale + default_joint_pos",
      "action_scale": action_cfg.scale,
      "clip": None,
    },
    "default_joint_pos": [0.0, 0.0],
    "pd_gains": {
      "kp": k.STIFFNESS,
      "kd": k.DAMPING,
      "effort_limit": k.TORQUE_CAP,
      "max_target_offset": k.MAX_TARGET_OFFSET,
      "motor_peak_torque": k.SATURATION_EFFORT,
      "note": "the motor's own position loop must use these (e.g. RS00 MIT mode)",
    },
    "trained_target_range_rad": [-k.TARGET_LIMIT, k.TARGET_LIMIT],
  }
  gait = env_cfg.commands.get("gait")
  if isinstance(gait, OvalGaitCommandCfg):
    contract["gait"] = {
      "centre_pose": list(gait.centre_pose),
      "radii_m": list(gait.radii),
      "period_s": gait.period_s,
      "link_lengths_m": [k.THIGH_LENGTH, k.CALF_LENGTH],
      "phase": "foot target = centre + radii * (cos, sin)(phase); each step "
      "phase -= direction * 2 pi / period_s * dt (forward walks "
      "front -> bottom -> back -> top), wrapped to [0, 2 pi)",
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
      # The exported network takes one observation at a time (batch size 1).
      for row, expected in zip(obs["actor"].numpy(), torch_act.numpy(), strict=True):
        out = sess.run(None, {in_name: row[None].astype(np.float32)})[0]
        worst = max(worst, float(np.abs(np.asarray(out)[0] - expected).max()))
      obs, *_ = env.step(torch_act)
  env.close()

  inp, outp = sess.get_inputs()[0], sess.get_outputs()[0]
  print(f"\nExported {onnx_path}")
  print(f"         {out_dir / f'{NAME}.json'}")
  print(f"ONNX input  '{inp.name}' shape {inp.shape}, output '{outp.name}'")
  print(f"Max |ONNX - PyTorch| over 200 steps x 64 envs: {worst:.2e}")


if __name__ == "__main__":
  main()
