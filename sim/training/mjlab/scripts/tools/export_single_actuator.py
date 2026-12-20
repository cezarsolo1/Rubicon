"""Export the single actuator policy to ONNX for running on real hardware.

Writes two files next to the checkpoint:
  single_actuator_policy.onnx   the network (input: 4 floats, output: 1 float)
  single_actuator_policy.json   everything the hardware loop must reproduce:
                                observation order, units, action scale, control
                                rate and the PD gains the policy was trained with

Then checks that ONNX Runtime gives the same outputs as PyTorch on real
observations from a simulated rollout.

Usage:
  uv run python scripts/tools/export_single_actuator.py \
    --checkpoint logs/rsl_rl/single_actuator/2026-10-14_01-53-36/model_299.pt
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
from mjlab.asset_zoo.robots.single_actuator import single_actuator_constants as k
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

TASK = "Mjlab-SingleActuator-TrackAngle"
NAME = "single_actuator_policy"


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", required=True)
  args = parser.parse_args()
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
  contract = {
    "task": TASK,
    "checkpoint": str(args.checkpoint),
    "control_rate_hz": 1.0 / raw_env.step_dt,
    "observation": [
      {"name": "joint_pos", "unit": "rad", "how": "angle - default_joint_pos"},
      {"name": "joint_vel", "unit": "rad/s", "how": "joint velocity"},
      {
        "name": "angle_error",
        "unit": "rad",
        "how": "target - angle, wrapped to [-pi, pi] with atan2(sin, cos)",
      },
      {"name": "last_action", "unit": "-", "how": "previous raw network output"},
    ],
    "observation_normalization": False,
    "action": {
      "how": "motor_target = action * action_scale + default_joint_pos",
      "action_scale": action_cfg.scale,
      "clip": None,
    },
    "default_joint_pos": 0.0,
    "pd_gains": {
      "kp": k.STIFFNESS,
      "kd": k.DAMPING,
      "effort_limit": k.TORQUE_CAP,
      "max_target_offset": k.MAX_TARGET_OFFSET,
      "motor_peak_torque": k.SATURATION_EFFORT,
      "note": "the motor's own position loop must use these (e.g. RS00 MIT mode)",
    },
    "trained_target_range_rad": [-1.5708, 1.5708],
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
