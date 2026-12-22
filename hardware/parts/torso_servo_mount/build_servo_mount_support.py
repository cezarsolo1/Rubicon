"""Torso servo mount with a second support for the servo shaft.
Generates torso_servo_mount_supported.stl (this folder) from torso_servo_mount.stl.

The original mount is kept and gets:
- a shelf under the part of the servo that sticks out of its holder;
- a post on the right-hand end of the saddle, for the far end of the shaft (below);
- a foot under the holder and one under the post, resting on the two front hip-roll motors
  (their housings are fixed to the body) on a 1 mm rubber pad. Each foot has two tunnels for
  zip ties round the motor.

The post holds an M6
bolt in line with the servo shaft, on the far side of the bar, for the pivot arm of
star_bar_cradle/star_bar_yoke.stl. The opening in the post is larger than the bolt, so the
bolt is lined up with the real shaft and then clamped between two large washers.

Coordinates are torso_servo_mount.stl's, mm: x right, y forward, z up. The servo's size is not
in the project: SHAFT_Y, SHAFT_Z and STAR_X are estimates from the holder's opening. Measure
them on the robot before printing.

.venv/bin/python hardware/parts/torso_servo_mount/build_servo_mount_support.py [OUT_DIR]
"""

import struct
import sys
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, Manifold, Mesh

HERE = Path(__file__).parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
OUT.mkdir(parents=True, exist_ok=True)

SHAFT_Y = 139.0  # 21 mm behind the front of the holder
SHAFT_Z = 62.0  # middle of the holder's opening
STAR_X = -23.0  # servo horn's face, where the star sits: 28 mm out of the holder
YOKE_W = 59.0  # star's servo face to the pivot arm's outer face (star_bar_yoke)
BOLT_GAP = 9.5  # yoke to post: washer, nut, washer
POST_T = 9.0
POST_R = 17.0
ADJUST_Y, ADJUST_Z = 8.0, 3.0  # bolt adjustment, +/-
BOLT_D = 6.5
SADDLE_X1, SADDLE_Y0, SADDLE_Y1, SADDLE_TOP = 42.6, 55.0, 95.0, 42.7
ROOT_Z = 14.0  # above the saddle's zip-tie slots
CLEAR_Z = 35.0  # the dog's body is below this in front of the saddle
MOTOR_X, MOTOR_Z, MOTOR_R = 75.0, 0.0, 28.5  # front hip-roll motors, axis along y
PAD = 1.0  # rubber between foot and motor
FOOT_IN, FOOT_OUT = 15.0, 12.0  # foot width either side of the motor's top; 174 mm in all, for a 180 mm bed
FOOT_Y0, FOOT_Y1 = 121.0, 150.0  # the motor housings run from y = 120 to 171
FOOT_TIE_YS = (128.0, 143.0)
FOOT_TIE_Z, TIE_H, TIE_W = 32.3, 2.6, 6.0  # tunnel bottom, height, width (ties up to 5 mm)
HOLDER_X0, HOLDER_X1, HOLDER_Z0 = -81.0, -51.0, 37.7  # holder walls, slab underside
SHELF_X1, SHELF_TOP = -31.0, 46.7  # shelf: to just behind the servo's face, level with the box floor
SHELF_Y0, SHELF_Y1 = 98.0, 156.3  # starts in front of the camera mount's lip
RIGHT_FOOT_TOP = 41.0  # clear of the pivot bolt's washer
CAMERA_Y1 = 99.0  # nothing above the saddle behind this: the camera mount sits there

x0 = STAR_X + YOKE_W + BOLT_GAP
x1 = x0 + POST_T


def load_stl(path) -> Manifold:
  data = path.read_bytes()
  n = struct.unpack_from("<I", data, 80)[0]
  rec = np.frombuffer(data, dtype=np.dtype([("f", "<f4", 12), ("a", "<u2")]), count=n, offset=84)
  verts, idx = np.unique(rec["f"][:, 3:].reshape(-1, 3), axis=0, return_inverse=True)
  m = Manifold(Mesh(verts.astype(np.float32), idx.reshape(-1, 3).astype(np.uint32)))
  assert m.status().name == "NoError" and not m.is_empty(), m.status()
  return m


def save_stl(m: Manifold, path):
  mesh = m.to_mesh()
  tri = np.asarray(mesh.vert_properties)[:, :3][np.asarray(mesh.tri_verts)]
  nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
  nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
  rec = np.zeros(len(tri), dtype=np.dtype([("f", "<f4", 12), ("a", "<u2")]))
  rec["f"] = np.concatenate([nrm[:, None], tri], axis=1).reshape(-1, 12)
  path.write_bytes(b"\0" * 80 + struct.pack("<I", len(tri)) + rec.tobytes())


def along_x(section: CrossSection, a, b) -> Manifold:
  """Extrude a (y, z) section from x = a to b."""
  return section.extrude(b - a).transform([[0, 0, 1, a], [1, 0, 0, 0], [0, 1, 0, 0]])


root = CrossSection([[
  (SADDLE_Y0, ROOT_Z), (SADDLE_Y1, ROOT_Z), (SADDLE_Y1, SADDLE_TOP), (SADDLE_Y0, SADDLE_TOP)]])
slope_y = SADDLE_Y1 + CLEAR_Z - ROOT_Z
head = CrossSection.circle(POST_R, 128).translate((SHAFT_Y, SHAFT_Z))
arm = CrossSection([[
  (SADDLE_Y1 - 0.01, ROOT_Z), (slope_y, CLEAR_Z), (SHAFT_Y + 8, CLEAR_Z), (SHAFT_Y + 8, SHAFT_Z),
  (SHAFT_Y - 8, SHAFT_Z + POST_R - 2), (CAMERA_Y1, SADDLE_TOP + 4), (CAMERA_Y1, SADDLE_TOP),
  (SADDLE_Y1 - 0.01, SADDLE_TOP)]])
hole = CrossSection.batch_hull([
  CrossSection.circle(BOLT_D / 2 + ADJUST_Z, 64).translate((SHAFT_Y + s * (ADJUST_Y - ADJUST_Z), SHAFT_Z))
  for s in (-1, 1)])
post = along_x(root, SADDLE_X1 - 0.5, x1) + along_x(root + arm + head - hole, x0, x1)



def box(lo, hi) -> Manifold:
  return Manifold.cube(tuple(np.subtract(hi, lo))).translate(lo)


def along_y(section: CrossSection, a, b) -> Manifold:
  """Extrude an (x, z) section from y = a to b."""
  return section.extrude(b - a).rotate((90, 0, 0)).translate((0, b, 0))


def foot(section: CrossSection, side) -> Manifold:
  """(x, z) section cut to the motor's round housing, with the tie tunnels."""
  f = along_y(section, FOOT_Y0, FOOT_Y1)
  motor = CrossSection.circle(MOTOR_R + PAD, 256).translate((side * MOTOR_X, MOTOR_Z))
  f -= along_y(motor, FOOT_Y0 - 1, FOOT_Y1 + 1)
  for y in FOOT_TIE_YS:
    f -= box((min(side * 40, side * 110), y - TIE_W / 2, FOOT_TIE_Z),
             (max(side * 40, side * 110), y + TIE_W / 2, FOOT_TIE_Z + TIE_H))
  return f


out, inn = MOTOR_X + FOOT_OUT, MOTOR_X - FOOT_IN
bevel = out + HOLDER_X0  # how far the left foot sticks out past the holder's wall
left_foot = foot(CrossSection([[
  (-out, 0), (-inn, 0), (-inn, HOLDER_Z0 + 1), (HOLDER_X0 + 1, HOLDER_Z0 + 1),
  (HOLDER_X0 + 1, HOLDER_Z0 + bevel), (HOLDER_X0, HOLDER_Z0 + bevel), (-out, HOLDER_Z0)]]), -1)
right_foot = foot(CrossSection([[
  (inn, 0), (out, 0), (out, RIGHT_FOOT_TOP), (x1 + 8, RIGHT_FOOT_TOP), (x1, RIGHT_FOOT_TOP + 8),
  (x0, RIGHT_FOOT_TOP + 8), (x0, CLEAR_Z), (inn, CLEAR_Z)]]), 1)
shelf = box((HOLDER_X1 - 1, SHELF_Y0, HOLDER_Z0), (SHELF_X1, SHELF_Y1, SHELF_TOP))

assert left_foot.volume() > 5000 and right_foot.volume() > 5000
mount = load_stl(HERE / "torso_servo_mount.stl") + post + left_foot + right_foot + shelf
assert len(mount.decompose()) == 1
save_stl(mount, OUT / "torso_servo_mount_supported.stl")
lo, hi = np.array(mount.bounding_box()).reshape(2, 3)
print("size", (hi - lo).round(1), "mm,", round(mount.volume() / 1000, 1), "cm3")
print(f"post x {x0:.1f}..{x1:.1f}; star face to post {x0 - STAR_X:.1f} mm")
