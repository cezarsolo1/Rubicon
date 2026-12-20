"""OAK-D Lite camera mount on top of the torso servo mount's saddle, camera tilted
20 deg up, fixed with zip ties only. Generates oak_mount.stl (this folder).

Coordinates are the mjlab trunk frame (as in software/sim/models/view_full_build.py), mm: x forward from the body centre, y left, z up. The servo mount's
saddle top is flat at z = 43 over x 30..70, y -43..43; under its top bridge a tunnel
(y about -11..+9, z 7..35) runs front to back. Two zip ties at y = -5 and +3 go over
this mount's base plate, down the saddle's front face, back through the tunnel and up
its back face (the battery is 5 mm behind it), so they wrap only the saddle's bridge.
Camera: shelf + front lip + two back posts, one tie each side at y = +-22 between the
lenses, as in oak_mount.py.

The camera sits USB-C edge up (cable out of the top). Camera size from Luxonis'
official enclosure model (DM9095_enclosure.stp, 91 x 28 x 17.45 mm).
Print: PLA, tree supports, 3 walls, 25 % infill (~57 g, 2.5 h on an A1 mini);
oak_mount_A1mini_PLA.3mf is the ready Bambu Studio project.

.venv/bin/python hardware/parts/oak_mount/build_oak_mount.py [OUT_DIR]
"""

import sys
from pathlib import Path

import numpy as np
from manifold3d import Manifold

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
OUT.mkdir(parents=True, exist_ok=True)
TILT = np.radians(20.0)
CAM_W, CAM_H, CAM_D = 91.0, 28.0, 17.45
TIE_W, TIE_L = 2.6, 5.6
SADDLE_X0, SADDLE_X1, SADDLE_TOP, SADDLE_HALF_W = 30.0, 70.0, 43.0, 43.0
PLATE_T = 3.0
LOOP_YS = (-5.0, 3.0)  # ties around the saddle bridge (through its tunnel)
LOOP_W = 5.5  # groove width for those ties
SHELF_T = 3.0
TIE_B = 22.0
POST_W = 10.0
RIBS = (-34.0, -16.0, 16.0, 34.0)  # clear of the saddle ties at y -8..+6
RIB_W = 7.0

U = np.array([np.cos(TILT), 0.0, np.sin(TILT)])
W = np.array([-np.sin(TILT), 0.0, np.cos(TILT)])
EY = np.array([0.0, 1.0, 0.0])


def box(lo, hi) -> Manifold:
  lo, hi = np.asarray(lo, float), np.asarray(hi, float)
  return Manifold.cube((hi - lo).tolist()).translate(lo.tolist())


def hull(pts) -> Manifold:
  return Manifold.hull_points([list(map(float, p)) for p in pts])


def cam_pt(p0, a, b, c):
  return p0 + a * U + b * EY + c * W


def cam_box(p0, a0, a1, b0, b1, c0, c1) -> Manifold:
  return hull([cam_pt(p0, a, b, c) for a in (a0, a1) for b in (b0, b1) for c in (c0, c1)])


def mount(p0) -> Manifold:
  z0, z1 = SADDLE_TOP, SADDLE_TOP + PLATE_T
  part = box((SADDLE_X0, -SADDLE_HALF_W, z0), (SADDLE_X1, SADDLE_HALF_W, z1))
  # Lips 4 mm down the saddle's front and back faces: it cannot slide along x.
  part += box((SADDLE_X0 - 2.0, -30, z0 - 4.0), (SADDLE_X0, 30, z1))
  part += box((SADDLE_X1, -30, z0 - 4.0), (SADDLE_X1 + 2.0, 30, z1))
  part += cam_box(p0, -7.0, CAM_D + 5.0, -40, 40, -SHELF_T, 0.0)  # shelf
  part += cam_box(p0, CAM_D, CAM_D + 2.0, -40, 40, 0.0, 3.0)  # front lip
  for s in (-1, 1):
    b = s * TIE_B
    part += cam_box(p0, -4.0, 0.0, b - POST_W / 2, b + POST_W / 2, -SHELF_T, 22.0)
  for b in RIBS:
    b0, b1 = b - RIB_W / 2, b + RIB_W / 2
    top = [cam_pt(p0, a, bb, -SHELF_T) for a in (-7.0, CAM_D + 5.0) for bb in (b0, b1)]
    foot = [np.array([x, bb, z1 - 0.01]) for x in (SADDLE_X0 + 1, SADDLE_X1 - 1)
            for bb in (b0, b1)]
    part += hull(top + foot)
  # Camera ties: slots through the shelf in front of the camera and behind the posts.
  for s in (-1, 1):
    b = s * TIE_B
    for a0 in (CAM_D + 2.2, -7.0 + 0.4):
      part -= cam_box(p0, a0, a0 + TIE_W, b - TIE_L / 2, b + TIE_L / 2, -SHELF_T - 1, 4.0)
  # Saddle ties: grooves through the lips and 1 mm into the plate, so they lie flat.
  for y in LOOP_YS:
    part -= box((SADDLE_X0 - 3, y - LOOP_W / 2, z0 - 5), (SADDLE_X0 + 0.01, y + LOOP_W / 2, z1 + 1))
    part -= box((SADDLE_X1 - 0.01, y - LOOP_W / 2, z0 - 5), (SADDLE_X1 + 3, y + LOOP_W / 2, z1 + 1))
  return part


def write_stl(path: Path, tris: np.ndarray):
  tris = np.asarray(tris, np.float32).reshape(-1, 3, 3)
  n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
  n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
  rec = np.zeros(len(tris), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
  rec["n"], rec["v"] = n, tris
  with open(path, "wb") as f:
    f.write(b"oak saddle mount".ljust(80, b" "))
    f.write(np.uint32(len(tris)).tobytes())
    f.write(rec.tobytes())


def tris(m: Manifold) -> np.ndarray:
  mesh = m.to_mesh()
  return np.asarray(mesh.vert_properties)[:, :3][np.asarray(mesh.tri_verts)]


P0 = np.array([40.0, 0.0, 86.0])  # camera bottom-rear-centre, above the servo holder
part = mount(P0)
write_stl(OUT / "oak_mount.stl", tris(part))
lens = [cam_pt(P0, CAM_D, b, 14.0).round(1).tolist() for b in (37.5, 0.0, -37.5)]
print(f"oak_mount.stl: {part.volume() / 1000:.1f} cm3, genus {part.genus()}, "
      f"bbox {np.round(part.bounding_box(), 1)}, lenses L/RGB/R {lens}")
