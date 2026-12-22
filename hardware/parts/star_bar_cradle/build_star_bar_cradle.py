"""Half-round cradle for a 37 mm bar on a servo star horn, bar held by two zip ties.
Generates two versions (this folder):
- star_bar_cradle.stl: bar in line with the star disc, open side up.
- star_bar_cradle_sideways.stl: the star disc stands upright below the cradle, parallel to
  the bar, so its screws go in horizontally under the bar and stay reachable with the bar
  fitted. Both cradle ends are open. Own coordinates: star centre at the origin, x along
  the servo axis (servo side x < 0), y along the bar, z up.

The servo star end is taken unchanged from star_hub_bar_enclosure.stl, the
earlier version with a closed tube for a 25 mm bar. Coordinates are that file's, mm:
star centre at the origin, x along the bar, z = 0 the flat underside.

The cradle covers only the lower half of the bar, so the bar drops in from above. Each
tie goes all the way round, in a groove under the cradle and over the bare top of the bar.
The underside has 45 deg flanks down to a flat foot. The
in-line version prints star-down without supports; the sideways one prints upside down on
the cradle rims, with supports inside the half circle.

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
NECK_W = 24.0  # neck between the star disc and the sideways cradle
DISC_X1, DISC_T = 17.5, 6.0  # star disc: kept up to DISC_X1, thickness
FLARE_Z = 24.0  # neck stays flat up to here, so a 10 mm screwdriver reaches the top slot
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

# sideways: disc turned upright (its x -> z, thickness z -> x), the neck widening at 45 deg
# away from the servo until it is as wide as the cradle's foot
base_z = FLARE_Z + 2 * foot - DISC_T
disc_up = original.trim_by_plane((-1, 0, 0), -DISC_X1).transform(
  [[0, 0, 1, 0], [0, -1, 0, 0], [1, 0, 0, 0]]
)
neck = CrossSection(
  [[
    (0, DISC_X1 - EPS),
    (DISC_T, DISC_X1 - EPS),
    (DISC_T, FLARE_Z),
    (2 * foot, base_z),
    (2 * foot, base_z + EPS),
    (0, base_z + EPS),
  ]]
)  # (x, z)
neck = neck.extrude(NECK_W).rotate((90, 0, 0)).translate((0, NECK_W / 2, 0))
sideways = cradle(-LENGTH / 2, LENGTH / 2, -LENGTH / 2 - 1).rotate((0, 0, 90))
finish(disc_up + neck + sideways.translate((foot, 0, base_z)), "star_bar_cradle_sideways.stl")
print("bar axis", round(base_z + AXIS_Z, 1), "mm above the star centre")
