"""RS00 dog velocity environment configurations.

Round 1: walk on flat ground. Built on mjlab's base velocity recipe (the one
Go1 uses), with the small-dog values that made ElectroPup (same 0.24 m legs)
walk: slower speeds, 6 cm foot lift, its pose tolerances and foot friction
randomization. One change for the real robot: the actor does not see
base_lin_vel, which onboard sensors cannot measure; the critic still does.
"""

from dataclasses import replace

import torch

from mjlab.asset_zoo.robots.rs_dog.rs_dog_constants import (
  RS_DOG_ACTION_SCALE,
  get_rs_dog_robot_cfg,
)
from mjlab.asset_zoo.robots.single_actuator.single_actuator_constants import (
  STIFFNESS,
  TORQUE_CAP,
)
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensor,
  ContactSensorCfg,
  GridPatternCfg,
  ObjRef,
  RayCastSensorCfg,
  RingPatternCfg,
  TerrainHeightSensor,
  TerrainHeightSensorCfg,
)
from mjlab.tasks.single_actuator.single_actuator_env_cfg import (
  ClampedJointPositionActionCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.terrains.config import (
  flat,
  hf_pyramid_slope,
  hf_pyramid_slope_inv,
  pyramid_stairs,
  pyramid_stairs_inv,
  random_rough,
  wave_terrain,
)
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

LEGS = ("FR", "FL", "RR", "RL")
FOOT_GEOMS = tuple(f"{leg}_foot_collision" for leg in LEGS)
FOOT_SITES = LEGS  # A site at each foot centre, named after the leg.


def all_feet_up(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """1 when no foot touches the ground (a jump or flight phase), else 0."""
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, ContactSensor)
  found = sensor.data.found
  assert found is not None
  on_ground = (found.reshape(env.num_envs, -1) > 0).any(dim=1)
  return (~on_ground).float()


# Unitree's Go2 recipe (unitree_rl_gym, built on ETH's legged_gym) uses these
# terms, which mjlab's base recipe does not have.
LEG_GEOMS = tuple(
  f"{leg}_{part}_collision" for leg in LEGS for part in ("thigh", "knee_motor", "calf")
)


def lin_vel_z_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Cost: the trunk's vertical speed, squared (bouncing)."""
  return env.scene["robot"].data.root_link_lin_vel_b[:, 2].square()


def ang_vel_xy_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Cost: the trunk's roll and pitch rates, squared (wobbling)."""
  return env.scene["robot"].data.root_link_ang_vel_b[:, :2].square().sum(dim=1)


def track_yaw_rate(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  """Reward, 0..1, for matching the commanded turning rate."""
  command = env.command_manager.get_command(command_name)
  assert command is not None
  rate = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
  return torch.exp(-(command[:, 2] - rate).square() / std**2)


def air_time_at_landing(
  env: ManagerBasedRlEnv, sensor_name: str, command_name: str, target: float
) -> torch.Tensor:
  """legged_gym's feet_air_time: at each landing, (swing time - target).

  Swings longer than target earn, shorter ones cost, so every step is pushed
  to last at least target seconds. Off when the command is to stand still.
  """
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, ContactSensor)
  last_air_time = sensor.data.last_air_time
  assert last_air_time is not None
  first_contact = sensor.compute_first_contact(dt=env.step_dt).float()
  reward = ((last_air_time - target) * first_contact).sum(dim=1)
  command = env.command_manager.get_command(command_name)
  assert command is not None
  return reward * (torch.norm(command[:, :2], dim=1) > 0.1).float()


def legs_touching_ground(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Cost: how many thigh, knee-motor and calf parts touch the ground."""
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, ContactSensor)
  found = sensor.data.found
  assert found is not None
  return (found.reshape(env.num_envs, -1) > 0).float().sum(dim=1)


# Gait clock (round 6). A clock runs through one step cycle every GAIT_PERIOD
# seconds; the diagonal pairs FR+RL and FL+RR take turns (a trot). In the first
# half of its cycle a foot swings and should follow a hump up to SWING_HEIGHT
# above the ground under it; in the second half it should be on the ground.
# Rounds 5-5c found that sliding the feet beat any reward for lifting them:
# with the clock, a foot left on the ground in its swing half loses reward
# every step. The policy sees the clock (sin, cos), and so must the real robot.
GAIT_PERIOD = 0.5  # [s] one full step cycle, 2 steps per second per leg
SWING_HEIGHT = 0.07  # [m] lift of the foot's lowest point at mid-swing
FOOT_RADIUS = 0.0165  # [m]
GAIT_OFFSETS = (0.0, 0.5, 0.5, 0.0)  # Cycle offset of FR, FL, RR, RL.


def _gait_time(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.episode_length_buf.float() * env.step_dt / GAIT_PERIOD  # [B]


def gait_clock(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Observation: sin and cos of the step-cycle clock, [B, 2]."""
  angle = 2 * torch.pi * _gait_time(env)
  return torch.stack([torch.sin(angle), torch.cos(angle)], dim=1)


def _gait_targets(
  env: ManagerBasedRlEnv, command_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
  """Per foot: target lift [B, 4] and whether it should be in swing [B, 4].
  With a near-zero command every foot should stay down (stand still)."""
  offsets = torch.tensor(GAIT_OFFSETS, device=env.device)
  phase = (_gait_time(env)[:, None] + offsets) % 1.0
  command = env.command_manager.get_command(command_name)
  assert command is not None
  moving = (torch.norm(command[:, :2], dim=1) + command[:, 2].abs()) > 0.1
  swing = (phase < 0.5) & moving[:, None]
  lift = SWING_HEIGHT * torch.sin(2 * torch.pi * phase).clamp(min=0.0)
  return lift * swing.float(), swing


def gait_foot_height(
  env: ManagerBasedRlEnv,
  command_name: str,
  height_sensor_name: str,
  std: float = 0.03,
) -> torch.Tensor:
  """Reward, 0..1: how closely each foot follows its planned height."""
  target, _ = _gait_targets(env, command_name)
  sensor = env.scene[height_sensor_name]
  assert isinstance(sensor, TerrainHeightSensor)
  lift = sensor.data.heights - FOOT_RADIUS  # [B, 4]
  return torch.exp(-((lift - target) / std).square()).mean(dim=1)


def gait_swing_shortfall(
  env: ManagerBasedRlEnv, command_name: str, height_sensor_name: str
) -> torch.Tensor:
  """Cost [m]: how far the swinging feet are below their planned height."""
  target, swing = _gait_targets(env, command_name)
  sensor = env.scene[height_sensor_name]
  assert isinstance(sensor, TerrainHeightSensor)
  lift = sensor.data.heights - FOOT_RADIUS
  return ((target - lift).clamp(min=0.0) * swing.float()).sum(dim=1)


def gait_contact(
  env: ManagerBasedRlEnv, command_name: str, sensor_name: str
) -> torch.Tensor:
  """Reward, 0..1: share of feet on the ground exactly when planned."""
  _, swing = _gait_targets(env, command_name)
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, ContactSensor)
  found = sensor.data.found
  assert found is not None
  on_ground = found.reshape(env.num_envs, -1) > 0
  return (on_ground == ~swing).float().mean(dim=1)


def track_lin_vel_xy(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  """Reward, 0..1, for matching the commanded ground speed (x, y only).

  The base recipe's term also counts vertical speed as an error, which taxes
  every climb; and its std (0.5 m/s) made standing still at the stairs earn
  70% of the reward when asked for 0.3 m/s.
  """
  robot = env.scene["robot"]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  err = (command[:, :2] - robot.data.root_link_lin_vel_b[:, :2]).square().sum(1)
  return torch.exp(-err / std**2)


def height_gained(env: ManagerBasedRlEnv, max_gain: float = 1.0) -> torch.Tensor:
  """Reward [m]: how far the LOWEST foot is above the tile's start height.

  Only grows once every foot is up a step, so stretching or lifting a leg
  earns nothing; on flat and down-stairs tiles it stays 0.
  """
  robot = env.scene["robot"]
  site_ids, _ = robot.find_sites(FOOT_SITES)
  feet_z = robot.data.site_pos_w[:, site_ids, 2]
  gain = feet_z.min(dim=1).values - FOOT_RADIUS - env.scene.env_origins[:, 2]
  return gain.clamp(0.0, max_gain)


def stairs_heading(
  env: ManagerBasedRlEnv, std: float = 0.3, start: float = 1.2
) -> torch.Tensor:
  """Reward, 0..1, for facing straight up or down the stairs.

  On a pyramid staircase "straight" is the outward normal of the nearest edge:
  +-x or +-y from the tile centre, whichever is further. Only on stairs tiles,
  once start [m] from the centre (just before the first step at 1.5 m).
  """
  robot = env.scene["robot"]
  terrain = env.scene.terrain
  assert terrain is not None and terrain.cfg.terrain_generator is not None
  names = list(terrain.cfg.terrain_generator.sub_terrains)
  stairs_ids = [i for i, n in enumerate(names) if n.startswith("stairs")]
  on_stairs_tile = torch.isin(
    terrain.terrain_types, torch.tensor(stairs_ids, device=env.device)
  )
  rel = robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
  use_x = rel[:, 0].abs() >= rel[:, 1].abs()
  stair_yaw = torch.where(
    use_x,
    torch.where(rel[:, 0] >= 0, 0.0, torch.pi),
    torch.where(rel[:, 1] >= 0, torch.pi / 2, -torch.pi / 2),
  )
  q = robot.data.root_link_quat_w  # (w, x, y, z)
  yaw = torch.atan2(
    2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
    1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2),
  )
  err = torch.remainder(yaw - stair_yaw + torch.pi, 2 * torch.pi) - torch.pi
  active = on_stairs_tile & (rel.abs().amax(dim=1) > start)
  return torch.where(active, torch.exp(-((err / std) ** 2)), 0.0)


# Round 6: only stairs, up and down, 0 to 10 cm by row (10% flat tiles, to
# keep plain walking). Same sizes as the recipe's stairs: 30 cm treads, five
# steps from the 3 m platform to the edge of the tile.
RS_DOG_STAIRS_ONLY_CFG = TerrainGeneratorCfg(
  size=(8.0, 8.0),
  border_width=20.0,
  num_rows=10,
  num_cols=20,
  curriculum=True,
  sub_terrains={
    "flat": flat(proportion=0.1),
    "stairs_up": pyramid_stairs_inv(proportion=0.45, step_height_range=(0.0, 0.10)),
    "stairs_down": pyramid_stairs(proportion=0.45, step_height_range=(0.0, 0.10)),
  },
  add_lights=True,
)


# Stairs field for the dog. mjlab's STAIRS_TERRAINS_CFG only has "pyramid"
# stairs, where the robot spawns on the top platform, so walking away from the
# start only ever goes DOWN. Here a third of the tiles are inverted pyramids
# (spawn at the bottom, walking out climbs UP), a third normal pyramids (down)
# and a third flat. Step height grows with the curriculum row: 2 cm on the
# easiest row, 10 cm on the hardest. One column per type, as the curriculum
# expects.
STEP_HEIGHTS = (0.02, 0.10)  # [m] easiest row, hardest row
RS_DOG_STAIRS_CFG = TerrainGeneratorCfg(
  size=(8.0, 8.0),
  border_width=20.0,
  num_rows=10,
  num_cols=3,
  curriculum=True,
  sub_terrains={
    "flat": flat(proportion=1.0),
    "stairs_up": pyramid_stairs_inv(
      proportion=1.0,
      step_height_range=STEP_HEIGHTS,
      step_width=0.30,
      platform_width=2.5,
      border_width=0.5,
    ),
    "stairs_down": pyramid_stairs(
      proportion=1.0,
      step_height_range=STEP_HEIGHTS,
      step_width=0.30,
      platform_width=2.5,
      border_width=0.5,
    ),
  },
  add_lights=True,
)
# Leaving a tile's staircase: the platform reaches 1.25 m from the centre and
# the steps another (8 - 2.5) / 2 - 0.5 = 2.25 m, so 3.5 m means all the steps
# are done. mjlab's own rule (half the tile, 4 m) suits Go1's speed; at this
# dog's 0.2-0.4 m/s it was barely reachable even on the easiest row.
PROMOTE_DISTANCE = 3.5  # [m]

# Round 5: the standard rough-terrain recipe (Rudin et al. 2021, "Learning to
# Walk in Minutes"; mjlab's Go1 rough task): a mixed field of flat ground,
# stairs up and down, slopes, bumps and waves, 10 rows of difficulty x 20
# columns. Stairs go from 0 to 10 cm like Go1's; slopes, bumps and waves are
# scaled to this dog's legs (about 0.6x Go1's).
RS_DOG_ROUGH_CFG = TerrainGeneratorCfg(
  size=(8.0, 8.0),
  border_width=20.0,
  num_rows=10,
  num_cols=20,
  curriculum=True,
  sub_terrains={
    "flat": flat(proportion=0.2),
    "stairs_down": pyramid_stairs(proportion=0.2, step_height_range=(0.0, 0.10)),
    "stairs_up": pyramid_stairs_inv(proportion=0.2, step_height_range=(0.0, 0.10)),
    "slope_up": hf_pyramid_slope(proportion=0.1, slope_range=(0.0, 0.6)),
    "slope_down": hf_pyramid_slope_inv(proportion=0.1, slope_range=(0.0, 0.6)),
    "bumps": random_rough(proportion=0.1, noise_range=(0.01, 0.05), noise_step=0.01),
    "waves": wave_terrain(proportion=0.1, amplitude_range=(0.0, 0.12)),
  },
  add_lights=True,
)
DEMOTE_DISTANCE = 1.0  # [m] still on the start platform (edge at 1.25 m)


def rs_dog_terrain_levels(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  up_distance: float = PROMOTE_DISTANCE,
  down_distance: float = DEMOTE_DISTANCE,
) -> dict[str, torch.Tensor]:
  """Terrain curriculum: up a row after walking up_distance from the start,
  down a row after never leaving the start platform although asked to walk.

  (The usual rule, "down if it covered less than half the commanded distance",
  demoted almost every dog here: commands change direction during an episode,
  so the dog zig-zags and ends up near its start even when it walks well.)"""
  robot = env.scene["robot"]
  terrain = env.scene.terrain
  assert terrain is not None
  command = env.command_manager.get_command(command_name)
  assert command is not None
  distance = torch.norm(
    robot.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2],
    dim=1,
  )
  move_up = distance > up_distance
  move_down = (
    (distance < down_distance)
    & (torch.norm(command[env_ids, :2], dim=1) > 0.2)
    & ~move_up
  )
  if env.common_step_counter == 0:  # Spawn pose, nothing walked yet.
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)
  terrain.update_env_origins(env_ids, move_up, move_down)
  levels = terrain.terrain_levels.float()
  result = {"mean": levels.mean(), "max": levels.max()}
  gen = terrain.cfg.terrain_generator
  assert gen is not None
  for i, name in enumerate(gen.sub_terrains):
    mask = terrain.terrain_types == i
    if mask.any():
      result[name] = levels[mask].mean()
  return result


def rs_dog_flat_env_cfg(
  play: bool = False,
  stand: bool = False,
  history: int = 3,
  capped: bool = True,
  long_legs: bool = False,
  torque_cap: float = TORQUE_CAP,
  high_steps: bool = False,
  full_build: bool = False,
  step_height: float = 0.08,
  base_recipe: bool = False,
  lift_steps: int = 0,
  go2_recipe: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create RS00 dog flat terrain velocity configuration.

  stand=True always commands zero velocity: the policy holds its position.
  history is how many past steps of inputs the actor sees (0 = only now).
  capped keeps each joint target within 10 N*m / kp of the measured angle, the
  same torque cap the real deploy programs use (rounds 1-2 trained without it).
  long_legs uses the sim-only Go2-length leg variant (2 x 21.3 cm).
  torque_cap [N*m] is the cap used when capped (10 on the real robot; 14 is
  the motor's own maximum).
  high_steps asks for higher but slow, calm steps (round 12, from round 2c).
  full_build uses the robot as built: 6.0 kg with the second battery and the
  torso servo mount (rs_dog_constants.FULL_BUILD_MASSES).
  step_height [m] is the foot-centre height the step rewards aim for (round 2c:
  0.08; high_steps overrides it).
  base_recipe keeps the Go1 recipe's rewards (as round 1 trained): none of the
  round 2b/2c step-height, air-time and no-jumping changes.
  lift_steps (with base_recipe) adds a step-height pull and the no-jumping
  cost to the Go1 recipe: 1 = round 16 (no air-time pay), 2 = round 17 (a
  stronger pull and pay for quick swings, to fine-tune from round 16), 3 =
  round 18 (more of both, fine-tuned from round 17).
  go2_recipe replaces every reward with Unitree's Go2 recipe (round 19).
  """
  cfg = make_velocity_env_cfg()

  # Physics: flat ground needs few contacts; elliptic cones and a high
  # impratio make foot friction behave (no sliding on a stance foot).
  cfg.sim.mujoco.impratio = 10
  cfg.sim.mujoco.cone = "elliptic"
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.njmax = 300
  cfg.sim.nconmax = None
  cfg.sim.contact_sensor_maxmatch = 64

  # Robot and ground.
  cfg.scene.entities = {
    "robot": get_rs_dog_robot_cfg(long_legs=long_legs, full_build=full_build)
  }
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  # Sensors. No terrain scan on flat ground. Foot heights come from a small
  # ring of rays under each foot; foot contacts from a contact sensor.
  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
  )
  for sensor in cfg.scene.sensors:
    if sensor.name == "foot_height_scan":
      assert isinstance(sensor, TerrainHeightSensorCfg)
      sensor.frame = tuple(
        ObjRef(type="site", name=s, entity="robot") for s in FOOT_SITES
      )
      sensor.pattern = RingPatternCfg.single_ring(radius=0.04, num_samples=4)
  feet_ground = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=FOOT_GEOMS, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  cfg.scene.sensors = cfg.scene.sensors + (feet_ground,)

  # Observations. The real robot will know joint angles and speeds, and from
  # an IMU its rotation rate and which way is down, but not its velocity.
  del cfg.observations["actor"].terms["base_lin_vel"]
  # Round 2b: the last 3 steps of every input, so the policy can judge its own
  # speed from how its joints and body have been moving.
  # history=0 matches the round 1 and round 2 checkpoints (45 inputs).
  cfg.observations["actor"].history_length = history
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]

  # Actions: a target offset per joint from the crouched stance.
  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = RS_DOG_ACTION_SCALE
  if capped:
    # Round 2c: train with the real 10 N*m safety cap (the deploy programs
    # clamp targets the same way). Round 2b, uncapped, used up to 14 N*m.
    cfg.actions["joint_pos"] = ClampedJointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=RS_DOG_ACTION_SCALE,
      use_default_offset=True,
      max_offset=torque_cap / STIFFNESS,
    )

  # Commands: legs are about 0.6x Go1's, so speeds are scaled down; they grow
  # with the curriculum once it walks.
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.ranges.lin_vel_x = (-0.6, 0.6)
  twist_cmd.ranges.lin_vel_y = (-0.4, 0.4)
  cfg.curriculum["command_vel"].params["velocity_stages"] = [
    {"step": 0, "lin_vel_x": (-0.6, 0.6), "ang_vel_z": (-0.5, 0.5)},
    {"step": 5000 * 24, "lin_vel_x": (-0.9, 1.2), "ang_vel_z": (-0.7, 0.7)},
    {"step": 10000 * 24, "lin_vel_x": (-1.2, 1.8)},
  ]
  cfg.curriculum.pop("terrain_levels", None)

  # Randomization. The feet use rolling/torsional friction too (condim 6), so
  # each friction axis gets its own range.
  del cfg.events["foot_friction"]
  feet = SceneEntityCfg("robot", geom_names=FOOT_GEOMS)
  cfg.events["foot_friction_slide"] = EventTermCfg(
    mode="startup",
    func=envs_mdp.dr.geom_friction,
    params={
      "asset_cfg": feet,
      "operation": "abs",
      "axes": [0],
      "ranges": (0.3, 1.5),
      "shared_random": True,
    },
  )
  cfg.events["foot_friction_spin"] = EventTermCfg(
    mode="startup",
    func=envs_mdp.dr.geom_friction,
    params={
      "asset_cfg": feet,
      "operation": "abs",
      "distribution": "log_uniform",
      "axes": [1],
      "ranges": (1e-4, 2e-2),
      "shared_random": True,
    },
  )
  cfg.events["foot_friction_roll"] = EventTermCfg(
    mode="startup",
    func=envs_mdp.dr.geom_friction,
    params={
      "asset_cfg": feet,
      "operation": "abs",
      "distribution": "log_uniform",
      "axes": [2],
      "ranges": (1e-5, 5e-3),
      "shared_random": True,
    },
  )
  cfg.events["base_com"].params["asset_cfg"].body_names = ("trunk",)

  # Rewards: robot-specific names and sizes.
  cfg.rewards["upright"].params["asset_cfg"].body_names = ("trunk",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk",)
  for name in ("foot_clearance", "foot_slip"):
    cfg.rewards[name].params["asset_cfg"].site_names = FOOT_SITES
  if not base_recipe:
    # Bigger steps. Round 1 shuffled (feet up under 1 cm): sliding was the
    # cheapest way to follow the speed command. Round 2 (target 6.5 cm, clearance
    # -4, swing height -1, air time 0.5 for 0.08-0.5 s) reached only 1.5-2.3 cm.
    # Round 2b: aim higher (foot centre 8 cm = ~6.4 cm clearance), make every
    # step's peak count more, pay for longer swings at all our walking speeds
    # (the base recipe only paid air time above 0.5 m/s, and had it off), and
    # slightly cheaper sliding cost so speed does not suffer as much.
    for name in ("foot_clearance", "foot_swing_height"):
      cfg.rewards[name].params["target_height"] = step_height
    cfg.rewards["foot_clearance"].weight = -3.0
    cfg.rewards["foot_swing_height"].weight = -2.0
    # Round 2c: 2b learned to jump (all feet up 12-32% of the time): air time
    # paid per foot, so four feet up paid twice a trot. Halve it, and make any
    # moment with no foot on the ground cost more than a jump could earn.
    cfg.rewards["air_time"].weight = 0.5
    cfg.rewards["no_jumping"] = RewardTermCfg(
      func=all_feet_up, weight=-2.0, params={"sensor_name": "feet_ground_contact"}
    )
    cfg.rewards["air_time"].params["threshold_min"] = 0.12
    cfg.rewards["air_time"].params["threshold_max"] = 0.5
    cfg.rewards["air_time"].params["command_threshold"] = 0.1
  # How far each joint may stray from the stance: tight when standing still,
  # loose when walking (the knee most).
  cfg.rewards["pose"].params["std_standing"] = {
    r".*_(hip|thigh)_joint": 0.05,
    r".*_calf_joint": 0.1,
  }
  if base_recipe:
    # The Go1 recipe's tolerance while walking (round 1); its step rewards,
    # air time (off) and action-rate cost are the base defaults.
    go1 = {r".*_(hip|thigh)_joint": 0.3, r".*_calf_joint": 0.6}
    cfg.rewards["pose"].params["std_walking"] = go1
    cfg.rewards["pose"].params["std_running"] = go1
    cfg.rewards["pose"].params["running_threshold"] = 0.9
    if lift_steps:
      # Round 16: round 15 (Go1 recipe) tracked speed well but shuffled
      # (feet up ~1 cm); round 14b (2c rewards) lifted 3-5 cm but walked at
      # half speed, its air-time pay growing to ~1 s swings. Keep the Go1
      # recipe and only pull the feet up: target 8 cm, the swing-height pull
      # 4x the default, clearance as in 2c, and no hopping.
      for name in ("foot_clearance", "foot_swing_height"):
        cfg.rewards[name].params["target_height"] = step_height
      cfg.rewards["foot_clearance"].weight = -3.0
      cfg.rewards["foot_swing_height"].weight = -1.0
      if lift_steps >= 2:
        # Round 16 kept 15's speed but lifted only 0.6-2 cm: the swing cost is
        # charged at landing, so a foot sliding forward is never charged.
        # Round 16b, from scratch with swing -3, air time 0.5 for 0.1-0.3 s
        # and slip -0.3, learned to march in place (0 m/s). Round 17: half of
        # that push, fine-tuned from round 16, which already walks.
        cfg.rewards["foot_swing_height"].weight = -2.0
        cfg.rewards["air_time"].weight = 0.25
        cfg.rewards["air_time"].params["threshold_min"] = 0.1
        cfg.rewards["air_time"].params["threshold_max"] = 0.3
        cfg.rewards["air_time"].params["command_threshold"] = 0.1
      if lift_steps >= 3:
        # Round 17 kept round 16's speed and lifted a little more (1.1-2.5 cm).
        # Round 18, fine-tuned from 17: 16b's full push, and joints may stray
        # a bit further from the stance while walking so the legs can fold.
        cfg.rewards["foot_swing_height"].weight = -3.0
        cfg.rewards["air_time"].weight = 0.5
        looser = {r".*_(hip|thigh)_joint": 0.4, r".*_calf_joint": 0.8}
        cfg.rewards["pose"].params["std_walking"] = looser
        cfg.rewards["pose"].params["std_running"] = looser
      cfg.rewards["no_jumping"] = RewardTermCfg(
        func=all_feet_up,
        weight=-2.0,
        params={"sensor_name": "feet_ground_contact"},
      )
  else:
    # Round 2b: looser while walking, so legs can fold and swing for high steps.
    walking = {r".*_(hip|thigh)_joint": 0.5, r".*_calf_joint": 0.9}
    cfg.rewards["pose"].params["std_walking"] = walking
    cfg.rewards["pose"].params["std_running"] = walking
    cfg.rewards["pose"].params["running_threshold"] = 0.9
    # Round 2b: a real swing needs quicker joint motion than a shuffle.
    cfg.rewards["action_rate_l2"].weight = -0.05
  if high_steps:
    # Round 12: round 2c lifts its feet 3-5 cm. Ask for higher steps, but
    # slow ones: a higher target (foot centre 11 cm, ~9 cm clearance) with
    # stronger pull, air time that pays for long swings (0.2-0.6 s), and a
    # cost on joint speed so a high step is reached by a calm swing, not a
    # quick flick (the cost grows with the square of speed).
    for name in ("foot_clearance", "foot_swing_height"):
      cfg.rewards[name].params["target_height"] = 0.11
    cfg.rewards["foot_clearance"].weight = -4.0
    cfg.rewards["foot_swing_height"].weight = -3.0
    cfg.rewards["air_time"].params["threshold_min"] = 0.2
    cfg.rewards["air_time"].params["threshold_max"] = 0.6
    # Round 12 used -0.002: it nearly stopped walking (0.01 m/s at a 0.3 m/s
    # command) and lifted less. Round 12b: a quarter of that.
    cfg.rewards["joint_vel_l2"] = RewardTermCfg(
      func=envs_mdp.joint_vel_l2, weight=-0.0005
    )

  if go2_recipe:
    # Round 19: Unitree's Go2 recipe (unitree_rl_gym's go2 config on top of
    # legged_gym's defaults), in place of mjlab's. No pose reward and no foot
    # height terms: step height comes from paying for long swings, charged
    # at each landing. Weights as there (both multiply by the step time).
    # Changes for this robot: the swing-time target is scaled to its legs
    # (0.5 s for the Go2's 0.43 m legs; times scale with the square root of
    # length, so 0.4 s for 0.24 m); "collision" covers the knee motors too.
    # Not copied: only_positive_rewards (clipping the summed reward at 0).
    leg_ground = ContactSensorCfg(
      name="leg_ground_contact",
      primary=ContactMatch(mode="geom", pattern=LEG_GEOMS, entity="robot"),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found",),
      reduce="none",
      num_slots=1,
    )
    cfg.scene.sensors = cfg.scene.sensors + (leg_ground,)
    cfg.rewards = {
      "tracking_lin_vel": RewardTermCfg(
        func=track_lin_vel_xy,
        weight=1.0,
        params={"command_name": "twist", "std": 0.5},
      ),
      "tracking_ang_vel": RewardTermCfg(
        func=track_yaw_rate,
        weight=0.5,
        params={"command_name": "twist", "std": 0.5},
      ),
      "lin_vel_z": RewardTermCfg(func=lin_vel_z_l2, weight=-2.0),
      "ang_vel_xy": RewardTermCfg(func=ang_vel_xy_l2, weight=-0.05),
      "torques": RewardTermCfg(func=envs_mdp.joint_torques_l2, weight=-0.0002),
      "dof_acc": RewardTermCfg(func=envs_mdp.joint_acc_l2, weight=-2.5e-7),
      "feet_air_time": RewardTermCfg(
        func=air_time_at_landing,
        weight=1.0,
        params={
          "sensor_name": "feet_ground_contact",
          "command_name": "twist",
          "target": 0.4,
        },
      ),
      "collision": RewardTermCfg(
        func=legs_touching_ground,
        weight=-1.0,
        params={"sensor_name": "leg_ground_contact"},
      ),
      "action_rate": RewardTermCfg(func=envs_mdp.action_rate_l2, weight=-0.01),
      "dof_pos_limits": RewardTermCfg(func=envs_mdp.joint_pos_limits, weight=-10.0),
    }

  # Terminations: falling over (tilt > 70 deg) or the time limit.
  cfg.terminations.pop("out_of_terrain_bounds", None)

  cfg.viewer.body_name = "trunk"
  cfg.viewer.distance = 1.5
  cfg.viewer.elevation = -10.0

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    twist_cmd.ranges.lin_vel_x = (-0.9, 1.2)
    twist_cmd.ranges.ang_vel_z = (-0.7, 0.7)
  if stand:
    twist_cmd.rel_standing_envs = 1.0

  return cfg


def rs_dog_stairs_env_cfg(
  play: bool = False, history: int = 3, blind: bool = False
) -> ManagerBasedRlEnvCfg:
  """Round 4: climb stairs up to 10 cm, seeing the ground ahead.

  Everything from round 2c (high steps, no jumping, 10 N*m cap, 3-step memory),
  on RS_DOG_STAIRS_CFG: flat tiles, stairs up and stairs down, with steps from
  2 cm (easiest row) to 10 cm (hardest), and a curriculum that moves each dog
  to higher steps once it gets all the way through its staircase.
  The policy gets a height scan of the ground around it, the kind of map the
  OAK-D Lite depth camera would provide on the real dog.

  blind=True: the policy gets no height scan (the real dog has no camera yet);
  it has to feel the steps with its feet. The critic still sees the scan during
  training, which helps it judge how well the policy is doing.
  """
  cfg = rs_dog_flat_env_cfg(play=play, history=history)

  # Steps need more contacts and solver room than flat ground.
  cfg.sim.nconmax = 35 if not play else 80
  cfg.sim.njmax = 1500
  cfg.sim.mujoco.ccd_iterations = 100

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = replace(RS_DOG_STAIRS_CFG)
  cfg.scene.terrain.max_init_terrain_level = 2

  # Height scan: ground heights on a 1.2 m x 0.8 m grid (10 cm spacing) around
  # the trunk, turned with the robot's heading. Heights are distances down from
  # the trunk, up to 1 m.
  terrain_scan = RayCastSensorCfg(
    name="terrain_scan",
    frame=ObjRef(type="body", name="trunk", entity="robot"),
    ray_alignment="yaw",
    pattern=GridPatternCfg(size=(1.2, 0.8), resolution=0.1),
    max_distance=1.0,
    exclude_parent_body=True,
    include_geom_groups=(0,),  # Terrain only.
    debug_vis=True,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (terrain_scan,)
  if not blind:
    cfg.observations["actor"].terms["height_scan"] = ObservationTermCfg(
      func=envs_mdp.height_scan,
      params={"sensor_name": "terrain_scan"},
      noise=Unoise(n_min=-0.02, n_max=0.02),  # Depth-camera-like error [m].
    )
  cfg.observations["critic"].terms["height_scan"] = ObservationTermCfg(
    func=envs_mdp.height_scan, params={"sensor_name": "terrain_scan"}
  )

  # Robots that cross their tile move to higher steps, those that do not move
  # down. The field is finite, so leaving it ends the episode (not a failure).
  if not play:
    cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
      func=rs_dog_terrain_levels, params={"command_name": "twist"}
    )
  # One or two long commands per episode instead of 3-8 s ones, so a dog that
  # walks well actually travels across its staircase.
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.resampling_time_range = (10.0, 20.0)
  cfg.terminations["out_of_terrain_bounds"] = TerminationTermCfg(
    func=mdp.out_of_terrain_bounds, time_out=True
  )

  if play:
    gen = cfg.scene.terrain.terrain_generator
    assert gen is not None
    gen.curriculum = False
    gen.num_rows = 5
    gen.num_cols = 3
  return cfg


def rs_dog_rough_env_cfg(
  play: bool = False,
  history: int = 3,
  blind: bool = True,
  stairs_only: bool = False,
  gait: bool = False,
  long_legs: bool = False,
  torque_cap: float = TORQUE_CAP,
  climb: bool = False,
  straight: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Round 5: the standard rough-terrain recipe, trained from scratch.

  Same as mjlab's Go1 rough task: the mixed RS_DOG_ROUGH_CFG field with a
  terrain curriculum, penalties for the trunk and lower legs touching the
  ground or each other, and an episode that ends if a thigh touches the
  ground. Kept from round 2c: high steps, no jumping, 10 N*m cap, 3-step
  memory. blind=True (default): only the critic sees the height scan.
  long_legs=True (round 8, sim only): Go2-length legs, stairs up to 25 cm.
  """
  cfg = rs_dog_flat_env_cfg(
    play=play, history=history, long_legs=long_legs, torque_cap=torque_cap
  )

  cfg.sim.mujoco.ccd_iterations = 100  # Go1 uses 500: 4.3 GB, too much for 8 GB.
  cfg.sim.contact_sensor_maxmatch = 128  # Go1 uses 500; fits an 8 GB GPU.
  cfg.sim.nconmax = 35 if not play else 80
  cfg.sim.njmax = 1500

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = replace(
    RS_DOG_STAIRS_ONLY_CFG if stairs_only else RS_DOG_ROUGH_CFG
  )
  cfg.scene.terrain.max_init_terrain_level = 5
  if long_legs:
    # Round 8: Go2-length legs (42.6 cm, body ~37 cm up). Steps from 0 to
    # 25 cm by row, so the hardest rows are past the 23 cm goal.
    gen = cfg.scene.terrain.terrain_generator
    assert gen is not None
    gen.sub_terrains = {
      name: replace(sub, step_height_range=(0.0, 0.25))
      if name.startswith("stairs")
      else replace(sub)
      for name, sub in gen.sub_terrains.items()
    }

  terrain_scan = RayCastSensorCfg(
    name="terrain_scan",
    frame=ObjRef(type="body", name="trunk", entity="robot"),
    ray_alignment="yaw",
    pattern=GridPatternCfg(size=(1.2, 0.8), resolution=0.1),
    max_distance=1.0,
    exclude_parent_body=True,
    include_geom_groups=(0,),
    debug_vis=True,
  )

  def ground_touch(name: str, geoms: tuple[str, ...]) -> ContactSensorCfg:
    return ContactSensorCfg(
      name=name,
      primary=ContactMatch(mode="geom", entity="robot", pattern=geoms),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    )

  legs = ("FR", "FL", "RR", "RL")
  self_collision = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="trunk", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="trunk", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  thigh_ground = ground_touch(
    "thigh_ground_touch", tuple(f"{leg}_thigh_collision" for leg in legs)
  )
  shank_ground = ground_touch(
    "shank_ground_touch",
    tuple(f"{leg}_{p}_collision" for leg in legs for p in ("calf", "knee_motor")),
  )
  trunk_ground = ground_touch("trunk_ground_touch", ("trunk_collision",))
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    terrain_scan,
    self_collision,
    thigh_ground,
    shank_ground,
    trunk_ground,
  )

  scan = ObservationTermCfg(
    func=envs_mdp.height_scan, params={"sensor_name": "terrain_scan"}
  )
  cfg.observations["critic"].terms["height_scan"] = scan
  if not blind:
    cfg.observations["actor"].terms["height_scan"] = ObservationTermCfg(
      func=envs_mdp.height_scan,
      params={"sensor_name": "terrain_scan"},
      noise=Unoise(n_min=-0.02, n_max=0.02),
    )

  cfg.rewards["upright"].params["terrain_sensor_names"] = ("terrain_scan",)
  for name, sensor in (
    ("self_collisions", self_collision),
    ("shank_collision", shank_ground),
    ("trunk_collision", trunk_ground),
  ):
    cfg.rewards[name] = RewardTermCfg(
      func=mdp.self_collision_cost, weight=-0.1, params={"sensor_name": sensor.name}
    )

  # Round 5b (resumed at iteration 5500): round 5 shuffled, its feet rising
  # only ~0.5 cm above the ground on average, so steps were slid over rather
  # than stepped on. Twice the cost of a low swing.
  cfg.rewards["foot_swing_height"].weight = -4.0
  if long_legs:
    # Legs 1.75x longer: aim the swing 14 cm up instead of 8 cm.
    for name in ("foot_clearance", "foot_swing_height"):
      cfg.rewards[name].params["target_height"] = 0.14
    cfg.viewer.distance = 2.0

  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact, params={"sensor_name": thigh_ground.name}
  )
  cfg.terminations["out_of_terrain_bounds"] = TerminationTermCfg(
    func=mdp.out_of_terrain_bounds, time_out=True
  )
  # Round 10 crashed at iteration 2930: one robot's physics blew up (NaN) and
  # stopped the whole run. Reset such a robot instead.
  cfg.terminations["nan_detection"] = TerminationTermCfg(func=envs_mdp.nan_detection)

  # Curriculum: up a row after walking past the end of the staircase, 3 m from
  # the centre (round 5 used 4 m, half the tile as in the recipe, but even on
  # flat tiles few dogs got that far: the curriculum, not the skill, held them
  # back). Commands last 10 s, as in the original legged_gym recipe.
  # Down a row only if it never left the start area (the "half the commanded
  # distance" rule kept this slower dog on the easiest row, see round 4).
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.resampling_time_range = (10.0, 10.0)
  # Round 5c: keep the speeds this dog can actually walk (+-0.6 m/s forward).
  # The flat task's speed curriculum raised them to 1.2 m/s at iteration 5000,
  # and round 5 / 5b got worse on every terrain from then on.
  cfg.curriculum.pop("command_vel", None)
  if gait:
    # Round 6: the gait clock replaces the swing-height, clearance and air
    # time terms (they all asked for lifted feet, without saying when).
    clock = ObservationTermCfg(func=gait_clock)
    cfg.observations["actor"].terms["gait_clock"] = clock
    cfg.observations["critic"].terms["gait_clock"] = clock
    for name in ("foot_swing_height", "foot_clearance", "air_time"):
      cfg.rewards[name].weight = 0.0
    cfg.rewards["gait_foot_height"] = RewardTermCfg(
      func=gait_foot_height,
      weight=2.0,
      # Round 6b: std 0.03 m paid almost nothing until a foot came within
      # ~4 cm of the 7 cm target, so the feet stayed at ~1 cm; with 0.05 m
      # every extra centimetre of lift pays.
      params={
        "command_name": "twist",
        "height_sensor_name": "foot_height_scan",
        "std": 0.05,
      },
    )
    # Round 6c: rounds 6 and 6b still lifted only ~1 cm (a forced fold of the
    # same leg in sim lifts 5 cm with 3.7 N*m, so the leg can do it). A direct
    # cost per metre of shortfall: 3.5 cm short on two feet ~ -1.4 per step,
    # as much as the speed tracking is worth.
    cfg.rewards["gait_swing_shortfall"] = RewardTermCfg(
      func=gait_swing_shortfall,
      weight=-20.0,
      params={"command_name": "twist", "height_sensor_name": "foot_height_scan"},
    )
    cfg.rewards["gait_contact"] = RewardTermCfg(
      func=gait_contact,
      weight=1.0,
      params={"command_name": "twist", "sensor_name": "feet_ground_contact"},
    )
  twist.ranges.lin_vel_x = (-0.6, 0.6)  # Also in play (flat play uses 1.2).
  twist.ranges.ang_vel_z = (-0.5, 0.5)
  if stairs_only:
    # Round 6: forward only, up or down the stairs: no backward or sideways
    # walking, a little turning to steer. 10% of the dogs stand still.
    twist.ranges.lin_vel_x = (0.1, 0.5)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (-0.3, 0.3)
    twist.heading_command = False
    twist.ranges.heading = None
    twist.rel_heading_envs = 0.0
  down_distance = DEMOTE_DISTANCE
  if climb:
    # Round 10: round 9 learned to walk up to the first step and stop there.
    # 1) Standing still must cost: tight speed tracking (x, y only), and pay
    #    for height gained up the stairs (lowest foot, so ~1 per 10 cm step).
    cfg.rewards["track_linear_velocity"] = RewardTermCfg(
      func=track_lin_vel_xy, weight=2.0, params={"command_name": "twist", "std": 0.2}
    )
    cfg.rewards["height_gained"] = RewardTermCfg(func=height_gained, weight=10.0)
    # 2) Gentler climb curriculum: 15 rows (1.7 cm apart) instead of 10, and
    #    a dog that never gets past the first step (platform edge at 1.5 m)
    #    goes down a row (the old 1 m rule never caught a dog stopped there).
    gen = cfg.scene.terrain.terrain_generator
    assert gen is not None
    gen.num_rows = 15 if not play else gen.num_rows
    down_distance = 1.7
    # 3) Speeds that suit Go2-length legs: forward 0.1-0.8 m/s.
    twist.ranges.lin_vel_x = (0.1, 0.8)
  if straight:
    # Round 11: round 10 climbed 23 cm steps with its body ~43 deg off the
    # stairs' direction (crabbing). Pay for facing straight up or down, and
    # stop asking it to turn (a turn command fights a straight climb).
    cfg.rewards["stairs_heading"] = RewardTermCfg(func=stairs_heading, weight=1.5)
    twist.ranges.ang_vel_z = (0.0, 0.0)
  if not play:
    cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
      func=rs_dog_terrain_levels,
      params={
        "command_name": "twist",
        "up_distance": 3.0,
        "down_distance": down_distance,
      },
    )
  else:
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain, mode="reset", params={}
    )
    gen = cfg.scene.terrain.terrain_generator
    assert gen is not None
    gen.curriculum = False
    gen.num_rows = 5
    gen.num_cols = 5
    gen.border_width = 10.0
  return cfg


def stairs_demo_cfg(
  cfg: ManagerBasedRlEnvCfg, height: float, up: bool = True, speed: float = 0.5
) -> ManagerBasedRlEnvCfg:
  """Play-mode demo: one staircase of fixed step height, robots facing it and
  always told to walk forward at speed (for watching a stairs policy)."""
  assert cfg.scene.terrain is not None
  stairs = pyramid_stairs_inv if up else pyramid_stairs
  cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=10.0,
    num_rows=1,
    num_cols=1,
    curriculum=False,
    sub_terrains={"stairs": stairs(proportion=1.0, step_height_range=(height, height))},
    add_lights=True,
  )
  cfg.events.pop("randomize_terrain", None)
  # Facing +x (yaw 0): walking forward climbs (up) or descends (down).
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.3, 0.3),
    "y": (-1.0, 1.0),
    "z": (0.01, 0.05),
  }
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.ranges.lin_vel_x = (speed, speed)
  twist.ranges.lin_vel_y = (0.0, 0.0)
  twist.ranges.ang_vel_z = (0.0, 0.0)
  twist.rel_standing_envs = 0.0
  # Re-drawn every 10 s, always the same (the viewer's slider tops out at 10).
  twist.resampling_time_range = (10.0, 10.0)
  return cfg
