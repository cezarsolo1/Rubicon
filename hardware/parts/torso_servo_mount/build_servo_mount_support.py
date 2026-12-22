"""Torso servo mount with a second support for the servo shaft.
Generates torso_servo_mount_supported.stl (this folder) from torso_servo_mount.stl.

The mount is unchanged; a post is added on the right-hand end of the saddle. It holds an M6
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

mount = load_stl(HERE / "torso_servo_mount.stl") + post
assert len(mount.decompose()) == 1
save_stl(mount, OUT / "torso_servo_mount_supported.stl")
lo, hi = np.array(mount.bounding_box()).reshape(2, 3)
print("size", (hi - lo).round(1), "mm,", round(mount.volume() / 1000, 1), "cm3")
print(f"post x {x0:.1f}..{x1:.1f}; star face to post {x0 - STAR_X:.1f} mm")
