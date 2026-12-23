"""Torso servo mount with a second support for the servo shaft.
Generates (this folder), from torso_servo_mount.stl:
- torso_servo_mount_supported.stl
- pivot_pin.stl: 12 mm threaded pin, printed lying on its flat (layers along the pin)
- pivot_nut.stl: print two
- pivot_m6_adapter.stl: instead of the pin and nuts, a sleeve and two wide washers for an
  M6 x 40 button-head bolt, 1 large washer, 1 nut and 1 lock nut
- print_plate_all.stl: these plus star_bar_yoke.stl, laid out on a 180 mm bed

The original mount is kept and gets:
- a shelf under the part of the servo that sticks out of its holder;
- a post on the right-hand end of the saddle, for the far end of the shaft (below);
- a foot under the holder and one under the post, resting on the two front hip-roll motors
  (their housings are fixed to the body) on a 1 mm rubber pad. Each foot has two tunnels for
  zip ties round the motor.
The two ribs that stuck into the left tube groove are cut back, so that it is round over its
full length and sits on the tube.

The post holds the
pin in line with the servo shaft, on the far side of the bar, for the pivot arm of
star_bar_cradle/star_bar_yoke.stl. The opening in the post is larger than the pin, so the
pin is lined up with the real shaft and then clamped between the two nuts.

Coordinates are torso_servo_mount.stl's, mm: x right, y forward, z up. The servo's size is not
in the project: SHAFT_Y, SHAFT_Z and STAR_X are estimates from the holder's opening. Measure
them on the robot before printing.

.venv/bin/python hardware/parts/torso_servo_mount/build_servo_mount_support.py [OUT_DIR]
"""

import struct
import sys
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, Manifold, Mesh, OpType

HERE = Path(__file__).parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
OUT.mkdir(parents=True, exist_ok=True)

SHAFT_Y = 139.0  # 21 mm behind the front of the holder
SHAFT_Z = 62.0  # middle of the holder's opening
STAR_X = -23.0  # servo horn's face, where the star sits: 28 mm out of the holder
YOKE_W = 59.0  # star's servo face to the pivot arm's outer face (star_bar_yoke)
PIN_GAP = 9.5  # yoke to post: inner nut and play
POST_T = 9.0
POST_R = 20.0
ADJUST_Y, ADJUST_Z = 6.0, 3.0  # pin adjustment, +/-
PIN_D, PIN_ROOT, PITCH = 12.0, 9.4, 3.0
PIN_FLAT = 4.6  # flat this far below the pin's axis, to print it lying down
HEAD_D, HEAD_T = 20.0, 3.5  # head between the yoke and the bar (5 mm there)
YOKE_T = 6.0  # thickness of the yoke's pivot arm
NUT_AF, NUT_T, THREAD_PLAY = 30.0, 8.0, 0.35  # across flats, thickness, radial play
SADDLE_X1, SADDLE_Y0, SADDLE_Y1, SADDLE_TOP = 42.6, 55.0, 95.0, 42.7
TUBE_X, TUBE_Z, GROOVE_R = 26.1, -8.69, 12.8  # grooves for the two body tubes (25 mm)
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
RIGHT_FOOT_TOP = 41.0  # clear of the pivot nut
CAMERA_Y1 = 99.0  # nothing above the saddle behind this: the camera mount sits there

EPS = 0.01
x0 = STAR_X + YOKE_W + PIN_GAP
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
  CrossSection.circle(PIN_D / 2 + ADJUST_Z, 64).translate((SHAFT_Y + s * (ADJUST_Y - ADJUST_Z), SHAFT_Z))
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
  (inn, 0), (out, 0), (out, RIGHT_FOOT_TOP), (x1 + 1, RIGHT_FOOT_TOP), (x1, RIGHT_FOOT_TOP + 1),
  (x0, RIGHT_FOOT_TOP + 1), (x0, CLEAR_Z), (inn, CLEAR_Z)]]), 1)
shelf = box((HOLDER_X1 - 1, SHELF_Y0, HOLDER_Z0), (SHELF_X1, SHELF_Y1, SHELF_TOP))

assert left_foot.volume() > 5000 and right_foot.volume() > 5000
mount = load_stl(HERE / "torso_servo_mount.stl")
for side in (-1, 1):
  groove = CrossSection.circle(GROOVE_R, 256).translate((side * TUBE_X, TUBE_Z))
  mount -= along_y(groove, SADDLE_Y0 - 5, SADDLE_Y1 + 5)
mount += post + left_foot + right_foot + shelf
assert len(mount.decompose()) == 1
save_stl(mount, OUT / "torso_servo_mount_supported.stl")
lo, hi = np.array(mount.bounding_box()).reshape(2, 3)
print("size", (hi - lo).round(1), "mm,", round(mount.volume() / 1000, 1), "cm3")
print(f"post x {x0:.1f}..{x1:.1f}; star face to post {x0 - STAR_X:.1f} mm")


# --- Pivot pin and nut ---
def thread(length, play=0.0) -> Manifold:
  """One-start thread along z: a cam-shaped section twisted once per pitch."""
  a = np.linspace(0, 2 * np.pi, 96, endpoint=False)
  rad = PIN_ROOT / 2 + (PIN_D - PIN_ROOT) / 2 * (1 - np.abs(a / np.pi - 1)) + play
  section = CrossSection([np.c_[rad * np.cos(a), rad * np.sin(a)]])
  return section.extrude(length, int(length / PITCH * 48), 360 * length / PITCH)


shoulder = YOKE_T + 0.5
grip = PIN_GAP - 0.5 + POST_T + NUT_T + 1.5  # thread: gap, post, outer nut, a little over
rod = CrossSection.circle(PIN_D / 2, 96)
pin = CrossSection.circle(HEAD_D / 2, 96).extrude(HEAD_T)
pin += rod.extrude(shoulder + EPS).translate((0, 0, HEAD_T - EPS))
pin += thread(grip).translate((0, 0, HEAD_T + shoulder - EPS))
tip = rod.extrude(HEAD_T + shoulder + grip - 2) + Manifold.hull(
  rod.extrude(0.01).translate((0, 0, HEAD_T + shoulder + grip - 2.01))
  + CrossSection.circle(PIN_ROOT / 2 - 0.8, 96).extrude(0.01).translate((0, 0, HEAD_T + shoulder + grip - 0.01)))
pin ^= tip + CrossSection.circle(HEAD_D / 2, 96).extrude(HEAD_T)
pin = pin.trim_by_plane((0, 1, 0), -PIN_FLAT)  # flat at y = -PIN_FLAT
pin_flat = pin.rotate((90, 0, 0)).translate((0, 0, PIN_FLAT))  # lying on the flat

a = np.radians(np.arange(30, 390, 60))
hexagon = CrossSection([np.c_[np.cos(a), np.sin(a)] * NUT_AF / 2 / np.cos(np.pi / 6)])
nut = hexagon.extrude(NUT_T) - thread(NUT_T + 2 * PITCH, THREAD_PLAY).translate((0, 0, -PITCH))
for z, r0, r1 in ((-EPS, PIN_D / 2 + 1, PIN_ROOT / 2), (NUT_T - 1.8, PIN_ROOT / 2, PIN_D / 2 + 1)):
  nut -= Manifold.cylinder(1.8 + EPS, r0, r1)  # lead-in both sides

assert len(pin.decompose()) == 1 and len(nut.decompose()) == 1
save_stl(pin_flat, OUT / "pivot_pin.stl")
save_stl(nut, OUT / "pivot_nut.stl")
print("pin length", round(HEAD_T + shoulder + grip, 1), "mm")

# --- Adapter for a metal M6 bolt ---
# From the bar outwards: bolt head, sleeve flange, yoke turning on the sleeve, M6 washer,
# nut, wide washer, post, wide washer, lock nut.
m6 = CrossSection.circle(6.4 / 2, 64)
sleeve = (CrossSection.circle(18 / 2, 96) - m6).extrude(1.0)
sleeve += (CrossSection.circle(12.1 / 2, 96) - m6).extrude(1.0 + YOKE_T + 0.2)
wide = (CrossSection.circle(NUT_AF / 2, 96) - m6).extrude(2.5)
save_stl(sleeve + wide.translate((26, 0, 0)) + wide.translate((58, 0, 0)), OUT / "pivot_m6_adapter.stl")

# --- Everything on one plate ---
def at(m: Manifold, x, y) -> Manifold:
  b = m.bounding_box()
  return m.translate((x - b[0], y - b[1], -b[2]))


yoke = load_stl(HERE.parent / "star_bar_cradle/star_bar_yoke.stl")
turned = nut.rotate((0, 0, 90))
plate = [at(mount, 3, 70), at(yoke, 2, 5), at(turned, 122, 4), at(turned, 122, 37), at(pin_flat, 158, 15)]
for i, p in enumerate(plate):
  for q in plate[:i]:
    assert (p ^ q).is_empty(), "parts overlap on the plate"
whole = Manifold.batch_boolean(plate, OpType.Add)
b = np.round(whole.bounding_box(), 1)
assert b[0] >= 0 and b[1] >= 0 and b[3] <= 180 and b[4] <= 180, b
save_stl(whole, OUT / "print_plate_all.stl")
print("plate", b)
