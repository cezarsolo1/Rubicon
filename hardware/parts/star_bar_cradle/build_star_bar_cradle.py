"""Half-round cradle for a 37 mm bar on a servo star horn, bar held by two zip ties.
Generates (this folder):
- star_bar_cradle.stl: bar in line with the star disc, open side up.
- star_bar_yoke.stl: for the servo in torso_servo_mount (front left, shaft pointing to the
  dog's right). Two arms straddle the bar: the star on the servo side, a pivot disc on the
  other side, in line with the shaft, so the shaft is held at both ends. The pivot is the
  printed pin (pivot_pin.stl) through the post of torso_servo_mount_supported.stl. Both ends are open and the bar
  slides between the arms. It is fitted upside down: the half circle sits on top of the bar
  and the zip ties carry the bar. Star screws and pivot pin go in from the bar side, before the
  bar. As printed: x along the bar from the star, servo on the -y side, open side up.

The servo star end is taken unchanged from star_hub_bar_enclosure.stl, the
earlier version with a closed tube for a 25 mm bar. Coordinates are that file's, mm:
star centre at the origin, x along the bar, z = 0 the flat underside.

The cradle covers only the lower half of the bar, so the bar drops in from above. Each
tie goes all the way round, in a groove under the cradle and over the bare top of the bar.
The underside has 45 deg flanks down to a flat foot. All parts
print on that foot; the upright disc of the yoke needs a little support.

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
# Yoke
CRADLE_X = 26.0  # star centre to the cradle's end, clear of a 10 mm screwdriver
SCREW_GAP = 5.0  # arms to the bar, room for the star's screw heads and the pin's head
ARM_X = 21.5  # from here the arms are as thick as the bar allows
JOINT = 26.0  # length along the cradle that is joined to the arms
YOKE_TIE_XS = (31.0, 60.0)  # past the joint
SHAFT_OFFSET = 2.8  # fitted, the bar axis is this far above the shaft: its tail clears the mount
PIVOT_D, PIVOT_R = 12.4, 13.0  # hole for the 12 mm printed pin, radius of the pivot disc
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


def cradle(x0, x1, bore_x0, tie_xs=TIE_XS) -> Manifold:
  """Cradle along x from x0 to x1, bored from bore_x0; grooves measured from x1 - LENGTH."""
  c = along_x(outer, x0, x1) - along_x(disc(R_IN), bore_x0, x1 + 1)
  for x in tie_xs:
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

# --- Yoke ---
shaft_z = AXIS_Z + SHAFT_OFFSET
# star disc upright (its y -> -z, thickness z -> y)
inner_y = -(BAR_D / 2 + SCREW_GAP)  # disc face towards the bar
outer_y = inner_y - DISC_T
half_h = np.sqrt(DISC_R**2 - DISC_X1**2)  # disc half height where the arm starts
low, high = shaft_z - half_h, shaft_z + half_h
disc_up = original.trim_by_plane((-1, 0, 0), -DISC_X1).transform(
  [[1, 0, 0, 0], [0, 0, 1, outer_y], [0, -1, 0, shaft_z]]
)
nx, joint_x = DISC_X1 - EPS, CRADLE_X + JOINT
arm_y = -(BAR_D / 2 + 1.0)  # 1 mm clear of the bar


def arm(side, x0) -> Manifold:
  """Arm on -y from an (x, z) outline, thickened towards the bar past the screws."""
  top = CrossSection(
    [[(x0, outer_y), (joint_x, outer_y), (joint_x, 0), (CRADLE_X, 0), (CRADLE_X, arm_y),
      (ARM_X, arm_y), (ARM_X, inner_y), (x0, inner_y)]]
  )  # (x, y)
  return side.extrude(200).rotate((90, 0, 0)).translate((0, 100, 0)) ^ top.extrude(200)


star_arm = arm(CrossSection(
  [[(nx, low), (nx + low, 0), (joint_x, 0), (joint_x, AXIS_Z), (CRADLE_X, AXIS_Z), (nx, high)]]
), nx)
pivot_side = CrossSection.batch_hull([
  CrossSection.circle(PIVOT_R, SEG).translate((0, shaft_z)),
  CrossSection([[(-8, 0), (CRADLE_X, 0), (CRADLE_X, AXIS_Z)]]),
]) + CrossSection([[(CRADLE_X - EPS, 0), (joint_x, 0), (joint_x, AXIS_Z), (CRADLE_X - EPS, AXIS_Z)]])
pivot_side -= CrossSection.circle(PIVOT_D / 2, 64).translate((0, shaft_z))
pivot_arm = arm(pivot_side, -50).mirror((0, 1, 0))

yoke = cradle(CRADLE_X, CRADLE_X + LENGTH, CRADLE_X - 1, YOKE_TIE_XS)
yoke += (star_arm + pivot_arm) - along_x(disc(R_IN), -100, 200)
finish(yoke + disc_up, "star_bar_yoke.stl")
print("star's servo face to the pivot arm's outer face", round(-2 * outer_y, 1), "mm")
