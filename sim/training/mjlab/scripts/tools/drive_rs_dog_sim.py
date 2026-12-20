"""Drive the simulated RS00 dog with the keyboard and record its motor torques.

Keys are read from THIS TERMINAL (click it first; the MuJoCo window uses most
letters for its own display toggles), no Enter needed:
  w   faster forward (+0.2 m/s per press, up to 1.0)
  s   slower / backward (-0.2 m/s per press, down to -0.6)
  a   turn left more (+0.3 rad/s per press)    d   turn right more
  x or space   stop: stand still
  q   quit (or close the viewer window)

Every control step it records the command, the actual speed and all 12 motor
torques. On quit it writes a CSV, prints peak / RMS torque per motor, and saves
a plot of the torques over time.

Usage:
  uv run python scripts/tools/drive_rs_dog_sim.py \
    --checkpoint logs/rsl_rl/rs_dog_velocity/<run>/model_2999.pt
  add --script w3,w3,x2,s3,a3,x2 to drive it without the keyboard
  (each entry: key and how many seconds to wait after pressing it)
"""

from __future__ import annotations

import argparse
import select
import sys
import termios
import threading
import time
import tty
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import mjlab.tasks  # noqa: F401  (populates the task registry)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.viewer import NativeMujocoViewer

TASK = "Mjlab-Velocity-Flat-RsDog"
RATED, CAP = 5.0, 10.0  # RS00 continuous torque and our safety cap [N*m].


class Keyboard:
  """The command, changed by key presses from the terminal or a script."""

  def __init__(self):
    self.cmd = np.zeros(3)  # vx [m/s], vy [m/s], yaw rate [rad/s]
    self.quit = False

  def press(self, key: str) -> None:
    if key == "w":
      self.cmd[0] = min(self.cmd[0] + 0.2, 1.0)
    elif key == "s":
      self.cmd[0] = max(self.cmd[0] - 0.2, -0.6)
    elif key == "a":
      self.cmd[2] = min(self.cmd[2] + 0.3, 0.9)
    elif key == "d":
      self.cmd[2] = max(self.cmd[2] - 0.3, -0.9)
    elif key in ("x", " "):
      self.cmd[:] = 0.0
    elif key == "q":
      self.quit = True
      return
    else:
      return
    print(
      f"\n-> command: forward {self.cmd[0]:+.1f} m/s, turn {self.cmd[2]:+.1f} rad/s"
    )

  def read_terminal(self) -> None:
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    try:
      while not self.quit:
        if select.select([sys.stdin], [], [], 0.1)[0]:
          self.press(sys.stdin.read(1).lower())
    finally:
      termios.tcsetattr(fd, termios.TCSADRAIN, old)

  def run_script(self, script: str) -> None:
    time.sleep(2.0)  # Let the viewer open.
    for item in script.split(","):
      self.press(item[0])
      time.sleep(float(item[1:]))
    self.quit = True


class DrivenPolicy:
  """Puts the keyboard command into the env before each policy call, and
  records what happened."""

  def __init__(self, env, policy, keys: Keyboard, viewer_ref: list):
    self.env, self.policy, self.keys = env, policy, keys
    raw: ManagerBasedRlEnv = env.unwrapped
    self.robot = raw.scene["robot"]
    term = raw.command_manager.get_term("twist")
    assert isinstance(term, UniformVelocityCommand)
    self.term = term
    self.dt = raw.step_dt
    self.rows: list[np.ndarray] = []
    self.viewer_ref = viewer_ref

  def __call__(self, obs):
    if self.keys.quit and self.viewer_ref and self.viewer_ref[0].viewer:
      self.viewer_ref[0].viewer.close()
    self.term.vel_command_b[:] = torch.tensor(
      self.keys.cmd, dtype=torch.float32, device=self.term.device
    )
    obs = self.env.get_observations()  # Now with the new command in it.
    d = self.robot.data
    tq = d.actuator_force[0].cpu().numpy()
    vel = np.r_[
      d.root_link_lin_vel_b[0, :2].cpu().numpy(), d.root_link_ang_vel_b[0, 2].item()
    ]
    self.rows.append(np.r_[len(self.rows) * self.dt, self.keys.cmd, vel, tq])
    if len(self.rows) % 25 == 0:
      groups = np.abs(tq).reshape(4, 3).max(0)
      print(
        f"\r{len(self.rows) * self.dt:6.1f}s  speed {vel[0]:+.2f} m/s "
        f"turn {vel[2]:+.2f} rad/s | max torque now: hip {groups[0]:4.1f} "
        f"thigh {groups[1]:4.1f} knee {groups[2]:4.1f} N*m   ",
        end="",
        flush=True,
      )
    return self.policy(obs)


def report(rows: np.ndarray, names: list[str], out: Path) -> None:
  header = "t,cmd_vx,cmd_vy,cmd_yaw,vx,vy,yaw_rate," + ",".join(
    f"{n}_torque" for n in names
  )
  np.savetxt(out.with_suffix(".csv"), rows, delimiter=",", header=header, comments="")
  # Skip the first 0.5 s: the dog is spawned slightly above the floor and the
  # landing briefly saturates the motors.
  settled = rows[rows[:, 0] >= 0.5]
  t, tq = settled[:, 0], settled[:, 7:]
  print(f"\n\nTorque per motor over {t[-1]:.0f} s (rated {RATED}, cap {CAP} N*m;")
  print("first 0.5 s, the landing, left out):")
  print(f"{'motor':>16} {'peak':>6} {'RMS':>6}  time above rated")
  for i, n in enumerate(names):
    above = np.mean(np.abs(tq[:, i]) > RATED) * 100
    print(
      f"{n:>16} {np.abs(tq[:, i]).max():6.2f} {np.sqrt(np.mean(tq[:, i] ** 2)):6.2f}"
      f"  {above:5.1f} %"
    )
  fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
  axes[0].plot(t, settled[:, 1], "k--", label="commanded forward speed")
  axes[0].plot(t, settled[:, 4], label="actual forward speed")
  axes[0].plot(t, settled[:, 3], "k:", label="commanded turn rate")
  axes[0].plot(t, settled[:, 6], label="actual turn rate")
  axes[0].set_ylabel("m/s, rad/s")
  axes[0].legend(fontsize=8, ncol=2)
  for g, part in enumerate(("hip", "thigh", "calf")):
    ax = axes[g + 1]
    for i, n in enumerate(names):
      if n.endswith(f"{part}_joint"):
        ax.plot(t, tq[:, i], lw=0.8, label=n.split("_")[0])
    ax.axhline(RATED, color="orange", ls="--", lw=0.8)
    ax.axhline(-RATED, color="orange", ls="--", lw=0.8)
    ax.set_ylabel(f"{'knee' if part == 'calf' else part} torque [N*m]")
    ax.legend(fontsize=8, ncol=4, loc="upper right")
  axes[-1].set_xlabel("time [s]")
  fig.suptitle("RS00 dog in sim: command, speed and motor torques (orange = rated)")
  fig.tight_layout()
  fig.savefig(out.with_suffix(".png"), dpi=110)
  print(f"\nsaved {out.with_suffix('.csv')} and {out.with_suffix('.png')}")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument(
    "--task", default=TASK, help="Mjlab-Velocity-Flat-RsDog-NoHistory for rounds 1-2"
  )
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--script", help="e.g. w3,w3,x2,s3,a3,x2")
  parser.add_argument("--out", help="CSV/PNG name (default: next to checkpoint)")
  args = parser.parse_args()

  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.scene.num_envs = 1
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

  keys = Keyboard()
  viewer_ref: list = []
  driven = DrivenPolicy(env, policy, keys, viewer_ref)
  if args.script:
    threading.Thread(target=keys.run_script, args=(args.script,), daemon=True).start()
  elif sys.stdin.isatty():
    threading.Thread(target=keys.read_terminal, daemon=True).start()
  print((__doc__ or "").split("Every")[0])
  viewer = NativeMujocoViewer(env, driven)
  viewer_ref.append(viewer)
  try:
    viewer.run()
  finally:
    keys.quit = True
    names = list(driven.robot.actuator_names)
    out = Path(args.out) if args.out else Path(args.checkpoint).parent / "drive"
    if driven.rows:
      report(np.array(driven.rows), names, out)
    env.close()


if __name__ == "__main__":
  main()
