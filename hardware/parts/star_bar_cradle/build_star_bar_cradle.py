"""Half-round cradle for a 37 mm bar on a servo star horn, bar held by two zip ties.
Generates (this folder):
- star_bar_cradle.stl: bar in line with the star disc, open side up.
- star_bar_clamp_base.stl + star_bar_clamp_cap.stl: bolted clamp for the servo in
  torso_servo_mount (front left, shaft pointing to the dog's right). The star stands upright
  beside the bar, its axis across the bar; both ends are open and the bar slides past it.
  Four M4 x 20 bolts from the cap into nuts pushed in from the sides of the base; a 2 mm gap
  is left between the halves so they squeeze the bar. Star screws go in from the bar side,
  before the bar. x forward along the bar from the star, servo on the +y side, z up.

The servo star end is taken unchanged from star_hub_bar_enclosure.stl, the
earlier version with a closed tube for a 25 mm bar. Coordinates are that file's, mm:
star centre at the origin, x along the bar, z = 0 the flat underside.

The cradle covers only the lower half of the bar, so the bar drops in from above. Each
tie goes all the way round, in a groove under the cradle and over the bare top of the bar.
The underside has 45 deg flanks down to a flat foot. All parts
print on that foot; the upright disc of the clamp base needs a little support.

.venv/bin/python hardware/parts/star_bar_cradle/build_star_bar_cradle.py [OUT_DIR]
"""

import struct
import sys
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, Manifold, Mesh

HERE = Path(__file__).parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
OUT.mkdir(parents=True, exist_ok=True)

BAR_D = 37.0
CLEARANCE = 0.6  # on the diameter, same as the 25 mm version
WALL = 5.0
LENGTH = 70.0  # bar length supported by the cradle
STAR_X1 = 23.0  # the original part is kept up to here
END_T = 4.0  # end wall the bar butts against
TIE_W, TIE_DEPTH = 6.0, 1.5  # grooves, for ties up to 4.8 mm wide
TIE_XS = (15.0, 55.0)  # groove centres along the cradle
DISC_X1, DISC_R, DISC_T = 17.5, 21.0, 6.0  # star disc: kept up to DISC_X1, radius, thickness
# Clamp
CLAMP_X = 26.0  # star centre to the clamp's end, clear of a 10 mm screwdriver
SCREW_GAP = 5.0  # disc face to the bar, room for the star's screw heads
ARM_X = 21.5  # from here the arm is as thick as the bar allows
JOINT = 26.0  # length along the clamp that is joined to the disc's plate
CLAMP_CLEARANCE = 0.2  # on the diameter
SPLIT = 2.0  # gap between the halves, taken up by tightening
BOLT_XS, BOLT_Y = (7.5, 62.5), 25.5
BOLT_D, NUT_W, NUT_H = 4.5, 7.3, 3.5  # M4
BOLT_DEPTH, NUT_DEPTH = 15.0, 5.0  # below the base's rim
SEAT, HEAD_D = 7.0, 9.5  # cap thickness under the bolt head, counterbore (fits a washer)
BOSS_W, BOSS_Y, BOSS_T = 15.0, 32.0, 10.0
SEG = 256

R_IN = (BAR_D + CLEARANCE) / 2
R_OUT = R_IN + WALL
AXIS_Z = R_OUT
X0 = STAR_X1 + END_T
X1 = X0 + LENGTH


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


def along_x(section: CrossSection, x0, x1) -> Manifold:
  """Extrude a (y, z) section from x0 to x1."""
  return section.extrude(x1 - x0).transform([[0, 0, 1, x0], [1, 0, 0, 0], [0, 1, 0, 0]])


def disc(r) -> CrossSection:
  return CrossSection.circle(r, SEG).translate((0, AXIS_Z))


lower_half = CrossSection.square((200, AXIS_Z)).translate((-100, 0))
foot = R_OUT * np.tan(np.radians(22.5))  # where the 45 deg tangents meet z = 0
outer = CrossSection.batch_hull(
  [disc(R_OUT) ^ lower_half, CrossSection([[(-foot, 0), (foot, 0), (0, 1)]])]
)

original = load_stl(HERE / "star_hub_bar_enclosure.stl")
star = original.trim_by_plane((-1, 0, 0), -STAR_X1)
band = CrossSection.square((200, 200), True) - disc(R_OUT - TIE_DEPTH)


def cradle(x0, x1, bore_x0) -> Manifold:
  """Cradle along x from x0 to x1, bored from bore_x0; grooves measured from x1 - LENGTH."""
  c = along_x(outer, x0, x1) - along_x(disc(R_IN), bore_x0, x1 + 1)
  for x in TIE_XS:
    x += x1 - LENGTH
    c -= along_x(band, x - TIE_W / 2, x + TIE_W / 2)
  return c


def finish(part, name):
  assert len(part.decompose()) == 1
  save_stl(part, OUT / name)
  lo, hi = np.array(part.bounding_box()).reshape(2, 3)
  print(name, (hi - lo).round(1), "mm,", round(part.volume() / 1000, 1), "cm3")


EPS = 0.01  # overlap so the halves fuse
finish(star + cradle(STAR_X1 - EPS, X1, X0), "star_bar_cradle.stl")

# --- Clamp, built with the servo on -y and mirrored at the end ---
r_in = (BAR_D + CLAMP_CLEARANCE) / 2
rim_z = AXIS_Z - SPLIT / 2
clamp_x1 = CLAMP_X + LENGTH


def box(lo, hi) -> Manifold:
  return Manifold.cube(tuple(np.subtract(hi, lo))).translate(lo)


def rod(d, h) -> Manifold:
  return CrossSection.circle(d / 2, 64).extrude(h)


def half_shell() -> Manifold:
  """Lower half without its bore: shell plus a boss for each bolt, 45 deg underneath."""
  h = along_x(outer, CLAMP_X, clamp_x1)
  boss = CrossSection(
    [[(-BOSS_Y, rim_z), (-BOSS_Y, BOSS_T), (-BOSS_Y + BOSS_T, 0), (BOSS_Y - BOSS_T, 0),
      (BOSS_Y, BOSS_T), (BOSS_Y, rim_z)]]
  )
  for x in BOLT_XS:
    h += along_x(boss, CLAMP_X + x - BOSS_W / 2, CLAMP_X + x + BOSS_W / 2)
  return h.trim_by_plane((0, 0, -1), -rim_z)


def bolts():
  return [(CLAMP_X + x, s * BOLT_Y, s) for x in BOLT_XS for s in (-1, 1)]


clamp_bore = along_x(CrossSection.circle(r_in, SEG).translate((0, AXIS_Z)), 0, 200)

# star disc upright (its y -> -z, thickness z -> y) resting on z = 0
inner_y = -(BAR_D / 2 + SCREW_GAP)  # disc face towards the bar
outer_y = inner_y - DISC_T
half_h = np.sqrt(DISC_R**2 - DISC_X1**2)  # disc half height where the arm starts
low, high = DISC_R - half_h, DISC_R + half_h
disc_up = original.trim_by_plane((-1, 0, 0), -DISC_X1).transform(
  [[1, 0, 0, 0], [0, 0, 1, outer_y], [0, -1, 0, DISC_R]]
)
nx, joint_x = DISC_X1 - EPS, CLAMP_X + JOINT
side = CrossSection(
  [[(nx, low), (nx + low, 0), (joint_x, 0), (joint_x, rim_z), (CLAMP_X, rim_z), (nx, high)]]
)  # (x, z)
arm_y = -(BAR_D / 2 + 1.0)  # 1 mm clear of the bar
top = CrossSection(
  [[(nx, outer_y), (joint_x, outer_y), (joint_x, 0), (CLAMP_X, 0), (CLAMP_X, arm_y),
    (ARM_X, arm_y), (ARM_X, inner_y), (nx, inner_y)]]
)  # (x, y)
arm = side.extrude(200).rotate((90, 0, 0)).translate((0, 100, 0)) ^ top.extrude(200)

base = half_shell() + arm - clamp_bore
for x, y, s in bolts():
  base -= rod(BOLT_D, BOLT_DEPTH + 1).translate(
    (x, y, rim_z - BOLT_DEPTH))
  z1 = rim_z - NUT_DEPTH
  y_in, y_out = y - s * (NUT_W / 2 / np.cos(np.radians(30))), s * 60
  base -= box((x - NUT_W / 2, min(y_in, y_out), z1 - NUT_H), (x + NUT_W / 2, max(y_in, y_out), z1))
base += disc_up
finish(base.mirror((0, 1, 0)), "star_bar_clamp_base.stl")

cap = half_shell() - clamp_bore
for x, y, _ in bolts():
  cap -= rod(BOLT_D, 60).translate((x, y, -10))
  cap -= rod(HEAD_D, rim_z - SEAT + 10).translate((x, y, -10))
finish(cap.translate((-CLAMP_X, 0, 0)), "star_bar_clamp_cap.stl")
print("bar axis to the star's servo face", round(-outer_y, 1), "mm")
