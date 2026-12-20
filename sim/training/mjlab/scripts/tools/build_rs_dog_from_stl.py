"""Build the RS00 dog's MuJoCo model from its one-piece assembly STL.

The CAD export is a single STL (millimetres, long axis along +y, z up) holding
every part of the robot. This script splits it into pieces, recognises the
parts by their size, works out the joint axes from the motor positions, gives
every piece to the body it moves with, and writes:

  src/mjlab/asset_zoo/robots/rs_dog/xmls/assets/<body>.stl   simplified meshes
  src/mjlab/asset_zoo/robots/rs_dog/xmls/rs_dog.xml          the model

Recognised parts (sizes in mm, any orientation):
  RS00 motor 52x57x57: axis along the body = hip roll (abduction, on the trunk);
    axis sideways at hip height = hip pitch; axis sideways lower = knee
  hip bracket 57x63x73, upper-leg plate 9x57x170, lower-leg plate 10x57x158,
  body rods 25x25x300, body cross plates 29x57x207, motor output discs 0.3x44x44
Everything else (screws, text) goes with the nearest recognised part.

Meshes are only for looks. Physics uses simple shapes with the masses below
(motors 310 g; plates from the bench leg's measured weights; rest estimated).

Usage (needs trimesh, fast-simplification for the mesh work):
  uv run --with trimesh --with fast-simplification --with scipy --with networkx \
    python scripts/tools/build_rs_dog_from_stl.py ~/Downloads/dog.stl
  add --front -y if the robot's front is at the low-y end of the CAD model.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh

OUT = Path(__file__).resolve().parents[2] / "src/mjlab/asset_zoo/robots/rs_dog/xmls"

# Masses [kg].
MOTOR_MASS = 0.31  # RS00 datasheet.
THIGH_PLATE_MASS = 0.040  # Weighed on the bench leg (same plate volume).
CALF_PLATE_MASS = 0.030  # Weighed on the bench leg.
BRACKET_MASS = 0.037  # ESTIMATE: volume x 0.55 g/cm^3, the bench plates' ratio.
CROSS_PLATE_MASS = 0.051  # ESTIMATE, same rule.
ROD_MASS = 0.070  # ESTIMATE for a 25 mm x 300 mm carbon tube.
ELECTRONICS_MASS = 1.0  # Battery, controller, IMU, wiring (user: battery 1 kg).
FOOT_RADIUS = 0.0165  # The plate's rounded end [m].

# Part recognition: sorted bounding-box size [mm] -> kind.
KINDS = {
  "motor": (52.0, 57.0, 57.0),
  "bracket": (57.0, 63.4, 72.7),
  "thigh_plate": (9.0, 57.0, 170.0),
  "calf_plate": (10.0, 57.0, 158.5),
  "rod": (25.0, 25.0, 300.0),
  "cross_plate": (29.0, 57.0, 207.0),
  "disc": (0.3, 44.0, 44.0),
}
LEGS = ("FL", "FR", "RL", "RR")


@dataclass
class Piece:
  mesh: trimesh.Trimesh
  centre: np.ndarray  # robot frame [m]
  size: np.ndarray  # robot frame [m], along X, Y, Z
  kind: str = "small"
  body: str = ""


@dataclass
class Leg:
  name: str
  hip: np.ndarray = field(default_factory=lambda: np.zeros(3))  # body origins
  thigh: np.ndarray = field(default_factory=lambda: np.zeros(3))
  calf: np.ndarray = field(default_factory=lambda: np.zeros(3))
  foot: np.ndarray = field(default_factory=lambda: np.zeros(3))  # world
  calf_y: float = 0.0  # lateral centre of the lower plate


def kind_of(size_mm: np.ndarray) -> str:
  s = np.sort(size_mm)
  for kind, ref in KINDS.items():
    if np.allclose(s, ref, atol=1.5):
      return kind
  return "small"


def to_robot(front: str):
  """CAD mm (x, y, z) -> robot m (X forward, Y left, Z up), right-handed."""
  sign = 1.0 if front == "+y" else -1.0

  def f(p: np.ndarray, y_mid: float) -> np.ndarray:
    p = np.atleast_2d(p)
    out = np.stack([sign * (p[:, 1] - y_mid), -sign * p[:, 0], p[:, 2]], axis=1)
    return out / 1000.0

  return f


def leg_name(c: np.ndarray) -> str:
  return ("F" if c[0] > 0 else "R") + ("L" if c[1] > 0 else "R")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("stl")
  parser.add_argument("--front", choices=("+y", "-y"), default="+y")
  parser.add_argument("--faces", type=int, default=20000, help="per leg body")
  parser.add_argument("--trunk-faces", type=int, default=40000)
  args = parser.parse_args()

  cad = trimesh.load(args.stl, force="mesh")
  raw = cad.split(only_watertight=False)
  print(f"{len(cad.faces)} triangles in {len(raw)} pieces")

  # Recognise parts in CAD units first, to find the body's middle.
  kinds = [kind_of(p.bounds[1] - p.bounds[0]) for p in raw]
  motors_cad = [p for p, k in zip(raw, kinds, strict=True) if k == "motor"]
  assert len(motors_cad) == 12, f"expected 12 motors, found {len(motors_cad)}"
  # Hip pitch and knee motors are thin along CAD x; their y marks the corners.
  corner_y = sorted(
    {
      round(float(m.bounds.mean(0)[1]), 1)
      for m in motors_cad
      if (m.bounds[1] - m.bounds[0])[0] < 54
    }
  )
  assert len(corner_y) == 2, corner_y
  y_mid = sum(corner_y) / 2
  conv = to_robot(args.front)

  pieces = []
  for p, k in zip(raw, kinds, strict=True):
    m = p.copy()
    m.vertices = conv(m.vertices, y_mid)
    lo, hi = m.bounds
    pieces.append(Piece(m, (lo + hi) / 2, hi - lo, k))

  # Sort the 12 motors into hip roll / hip pitch / knee.
  for pc in (p for p in pieces if p.kind == "motor"):
    along_body = pc.size[0] < 0.054
    if along_body:
      pc.kind = "abd_motor"
    elif pc.centre[2] > -0.03:
      pc.kind = "pitch_motor"
    else:
      pc.kind = "knee_motor"
  counts = {k: sum(p.kind == k for p in pieces) for k in ("abd_motor", "pitch_motor")}
  assert counts == {"abd_motor": 4, "pitch_motor": 4}, counts

  # Leg geometry from the parts.
  legs = {n: Leg(n) for n in LEGS}
  for pc in pieces:
    if pc.kind in ("pitch_motor", "knee_motor", "thigh_plate", "calf_plate"):
      leg = legs[leg_name(pc.centre)]
      if pc.kind == "pitch_motor":
        leg.hip[0] = pc.centre[0]
        leg.thigh[0] = leg.calf[0] = pc.centre[0]
      elif pc.kind == "knee_motor":
        leg.calf[2] = pc.centre[2]
      elif pc.kind == "thigh_plate":
        leg.thigh[1] = leg.calf[1] = pc.centre[1]
      else:
        leg.calf_y = pc.centre[1]
        leg.foot = np.array([pc.centre[0], pc.centre[1], pc.mesh.bounds[0][2]])
  for pc in (p for p in pieces if p.kind == "abd_motor"):
    # The hip roll axis runs along the body through this motor's centre line.
    leg = min(
      legs.values(),
      key=lambda lg: (
        np.hypot(lg.hip[0] - pc.centre[0], 0)
        + 10 * (np.sign(pc.centre[1]) != np.sign(lg.thigh[1]))
      ),
    )
    leg.hip[1] = pc.centre[1]
    leg.hip[2] = pc.centre[2]

  # Which body each recognised part moves with.
  body_of_kind = {
    "abd_motor": "trunk",
    "rod": "trunk",
    "cross_plate": "trunk",
    "bracket": "hip",
    "pitch_motor": "hip",
    "thigh_plate": "thigh",
    "knee_motor": "thigh",
    "calf_plate": "calf",
  }
  for pc in pieces:
    if pc.kind in body_of_kind:
      part = body_of_kind[pc.kind]
      pc.body = "trunk" if part == "trunk" else f"{leg_name(pc.centre)}_{part}"
  # Output discs turn with what the motor drives.
  for pc in (p for p in pieces if p.kind == "disc"):
    leg = leg_name(pc.centre)
    flat_in_x = pc.size[0] < 0.002
    if flat_in_x:  # Hip roll output, faces along the body.
      pc.body = f"{leg}_hip"
    elif pc.centre[2] > -0.03:
      pc.body = f"{leg}_thigh"
    else:
      pc.body = f"{leg}_calf"
  # Everything else goes with the nearest recognised part.
  major = [p for p in pieces if p.body]
  for pc in (p for p in pieces if not p.body):

    def gap(q: Piece, pc: Piece = pc) -> float:
      d = np.abs(pc.centre - q.centre) - q.size / 2
      return float(np.linalg.norm(np.clip(d, 0, None)))

    pc.body = min(major, key=gap).body

  # Body origins in the world (all legs straight down at joint angles 0).
  origin = {"trunk": np.zeros(3)}
  for lg in legs.values():
    origin[f"{lg.name}_hip"] = lg.hip
    origin[f"{lg.name}_thigh"] = lg.thigh
    origin[f"{lg.name}_calf"] = lg.calf

  # Meshes, in each body's frame.
  (OUT / "assets").mkdir(parents=True, exist_ok=True)
  for body, o in origin.items():
    group = [p.mesh for p in pieces if p.body == body]
    mesh = trimesh.util.concatenate(group)
    mesh.vertices -= o
    target = args.trunk_faces if body == "trunk" else args.faces
    if len(mesh.faces) > target:
      mesh = mesh.simplify_quadric_decimation(face_count=target)
    mesh.export(OUT / "assets" / f"{body}.stl")
    print(f"  {body:9s} {len(group):3d} pieces -> {len(mesh.faces):6d} triangles")

  (OUT / "rs_dog.xml").write_text(make_xml(pieces, legs, origin))
  print(f"wrote {OUT / 'rs_dog.xml'}")
  for lg in legs.values():
    print(
      f"  {lg.name}: hip {np.round(lg.hip, 4)}  thigh {lg.calf[2] * -1000:.1f} mm, "
      f"calf {(lg.calf[2] - lg.foot[2]) * 1000:.1f} mm to the foot tip"
    )


def fmt(v) -> str:
  return " ".join(f"{x:.4g}" if abs(x) > 1e-9 else "0" for x in np.ravel(v))


def make_xml(pieces: list[Piece], legs: dict[str, Leg], origin) -> str:
  def first(kind: str, body: str) -> Piece:
    return next(p for p in pieces if p.kind == kind and p.body == body)

  trunk = []
  for p in pieces:
    if p.body != "trunk":
      continue
    c = fmt(p.centre)
    if p.kind == "abd_motor":
      trunk.append(
        f'<geom class="motor" pos="{c}" quat="0.7071 0 0.7071 0" mass="{MOTOR_MASS}"/>'
      )
    elif p.kind == "rod":
      trunk.append(
        f'<geom class="mass" type="cylinder" size="0.0125 {p.size[0] / 2:.4g}" '
        f'pos="{c}" quat="0.7071 0 0.7071 0" mass="{ROD_MASS}"/>'
      )
    elif p.kind == "cross_plate":
      trunk.append(
        f'<geom class="mass" type="box" size="{fmt(p.size / 2)}" pos="{c}" '
        f'mass="{CROSS_PLATE_MASS}"/>'
      )
  body_pieces = [p for p in pieces if p.body == "trunk" and p.kind != "small"]
  lo = np.min([p.centre - p.size / 2 for p in body_pieces], axis=0)
  hi = np.max([p.centre - p.size / 2 + p.size for p in body_pieces], axis=0)
  # Collision box: the rods and cross plates (not the hip roll motors, which
  # the upper legs swing past).
  frame = [p for p in body_pieces if p.kind in ("rod", "cross_plate")]
  flo = np.min([p.centre - p.size / 2 for p in frame], axis=0)
  fhi = np.max([p.centre + p.size / 2 for p in frame], axis=0)
  box_c, box_h = (flo + fhi) / 2, (fhi - flo) / 2
  del lo, hi

  leg_xml = []
  for lg in legs.values():
    n = lg.name
    hip_b, thigh_b, calf_b = f"{n}_hip", f"{n}_thigh", f"{n}_calf"
    bracket = first("bracket", hip_b)
    pitch = first("pitch_motor", hip_b)
    tplate = first("thigh_plate", thigh_b)
    knee = first("knee_motor", thigh_b)
    cplate = first("calf_plate", calf_b)
    rel = lambda p, b: fmt(p.centre - origin[b])  # noqa: E731
    foot_c = lg.foot + np.array([0, 0, FOOT_RADIUS]) - lg.calf
    knee_z = lg.calf[2] - lg.thigh[2]
    leg_xml.append(f"""
      <body name="{hip_b}" pos="{fmt(lg.hip)}">
        <joint name="{n}_hip_joint" class="abduction"/>
        <geom class="visual" mesh="{hip_b}"/>
        <geom class="mass" type="box" size="{fmt(bracket.size / 2)}" pos="{rel(bracket, hip_b)}" mass="{BRACKET_MASS}"/>
        <geom class="motor" pos="{rel(pitch, hip_b)}" mass="{MOTOR_MASS}"/>
        <body name="{thigh_b}" pos="{fmt(lg.thigh - lg.hip)}">
          <joint name="{n}_thigh_joint" class="hip_pitch"/>
          <geom class="visual" mesh="{thigh_b}"/>
          <geom class="mass" type="box" size="{fmt(tplate.size / 2)}" pos="{rel(tplate, thigh_b)}" mass="{THIGH_PLATE_MASS}"/>
          <geom name="{n}_thigh_collision" class="collision" type="capsule" fromto="0 0 0 0 0 {knee_z:.4g}" size="0.012"/>
          <!-- Knee motor at the knee; its housing moves with the upper leg. -->
          <geom name="{n}_knee_motor_collision" class="motor_collision" pos="{rel(knee, thigh_b)}" mass="{MOTOR_MASS}"/>
          <body name="{calf_b}" pos="{fmt(lg.calf - lg.thigh)}">
            <joint name="{n}_calf_joint" class="knee"/>
            <geom class="visual" mesh="{calf_b}"/>
            <geom class="mass" type="box" size="{fmt(cplate.size / 2)}" pos="{rel(cplate, calf_b)}" mass="{CALF_PLATE_MASS}"/>
            <geom name="{n}_calf_collision" class="collision" type="capsule" fromto="0 {lg.calf_y - lg.calf[1]:.4g} 0 0 {foot_c[1]:.4g} {foot_c[2]:.4g}" size="0.008"/>
            <geom name="{n}_foot_collision" class="foot" pos="{fmt(foot_c)}"/>
            <site name="{n}" pos="{fmt(foot_c)}" type="sphere" size="{FOOT_RADIUS}" group="5"/>
          </body>
        </body>
      </body>""")

  stand = -min(lg.foot[2] for lg in legs.values())
  return f"""<mujoco model="rs_dog">
  <!-- RS00 dog, built from the one-piece CAD STL by
       scripts/tools/build_rs_dog_from_stl.py (re-run it after design changes).
       +x forward, +y left, z up; origin between the four hips at hip height.
       Joint names follow Go1 so mjlab's quadruped tasks carry over:
         XX_hip_joint   hip roll (abduction), axis x
         XX_thigh_joint hip pitch, axis y
         XX_calf_joint  knee, axis y
       At all joints = 0 the legs hang straight down, as in the CAD.
       Meshes are for looks only. Physics uses the mass and collision shapes;
       masses marked ESTIMATE in the build script should be weighed.
       Joint ranges are Go1's (the knee always stays bent, Go1-style). -->
  <compiler angle="radian" meshdir="assets" autolimits="true"/>

  <default>
    <default class="rs_dog">
      <joint damping="0.0014"/>
      <default class="abduction">
        <joint axis="1 0 0" range="-0.863 0.863"/>
      </default>
      <default class="hip_pitch">
        <joint axis="0 1 0" range="-0.686 4.501"/>
      </default>
      <default class="knee">
        <joint axis="0 1 0" range="-2.818 -0.888"/>
      </default>
      <default class="visual">
        <geom type="mesh" contype="0" conaffinity="0" group="2" density="0" material="pla"/>
      </default>
      <!-- Invisible shapes that carry mass and inertia. -->
      <default class="mass">
        <geom contype="0" conaffinity="0" group="4"/>
      </default>
      <!-- RS00 housing (57 mm across, 51 mm long), axis along the joint axis. -->
      <default class="motor">
        <geom type="cylinder" size="0.0285 0.0255" quat="0.7071 0.7071 0 0" contype="0"
              conaffinity="0" group="4"/>
      </default>
      <default class="collision">
        <!-- Contact shapes only: no mass unless given (the mass shapes carry it). -->
        <geom group="3" contype="1" conaffinity="1" density="0"/>
        <default class="motor_collision">
          <geom type="cylinder" size="0.0285 0.0255" quat="0.7071 0.7071 0 0"/>
        </default>
        <default class="foot">
          <geom type="sphere" size="{FOOT_RADIUS}" mass="0.005"/>
        </default>
      </default>
    </default>
  </default>

  <asset>
    <material name="pla" rgba="0.85 0.85 0.88 1"/>
    <mesh file="trunk.stl"/>
{chr(10).join(f'    <mesh file="{n}_{b}.stl"/>' for n in LEGS for b in ("hip", "thigh", "calf"))}
  </asset>

  <worldbody>
    <body name="trunk" pos="0 0 {stand + 0.02:.3f}" childclass="rs_dog">
      <freejoint name="floating_base_joint"/>
      <camera name="tracking" pos="0.6 -0.9 0.3" xyaxes="0.83 0.55 0 -0.17 0.26 0.95"
              mode="trackcom"/>
      <geom class="visual" mesh="trunk"/>
      <geom name="trunk_collision" class="collision" type="box" size="{fmt(box_h)}"
            pos="{fmt(box_c)}"/>
      {(chr(10) + "      ").join(trunk)}
      <!-- Battery (1 kg), controller, IMU and wiring. -->
      <geom class="mass" type="box" size="0.08 0.04 0.02" pos="0 0 0" mass="{ELECTRONICS_MASS}"/>
      <site name="imu" pos="0 0 0" group="5"/>
{"".join(leg_xml)}
    </body>
  </worldbody>

  <sensor>
    <gyro name="imu_ang_vel" site="imu"/>
    <velocimeter name="imu_lin_vel" site="imu"/>
    <accelerometer name="imu_lin_acc" site="imu"/>
    <framezaxis name="imu_upvector" objtype="body" objname="world" reftype="site" refname="imu"/>
    <subtreeangmom name="root_angmom" body="trunk"/>
  </sensor>
</mujoco>
"""


if __name__ == "__main__":
  main()
