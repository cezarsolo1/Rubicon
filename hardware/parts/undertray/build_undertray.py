"""Generate the under-body cable tray (undertray.stl).

A flat plate that hangs under the two body tubes on zip ties. Underneath it carries the
CAN hub case (hardware/parts/canhub_case/, lid facing the ground) and the hub
module that merges the motor cables; zip-tie slots along the edges hold the cable runs.
Everything is held with zip ties, no screws:
  - tubes: one tie round each tube at each saddle (4 ties, >= 150 mm, up to 5 mm wide);
  - case ears: one tie per ear, down through the slot on one side of the ear, across the
    ear's face and up through the slot on the other side, clamping it to the plate
    (4 ties, up to 5 mm wide; the ear's own hole is not used);
  - case straps (optional): across the case and lid, through the slot pairs either
    side of the case (2 ties).
The 8 mm gap between the plate and the tubes is a covered channel for cables.

Run:  .venv/bin/python hardware/parts/undertray/build_undertray.py
Out:  hardware/parts/undertray/undertray.stl          (print frame: plate on the bed, saddles up)
      hardware/parts/undertray/undertray_assembly.stl (tray + case + lid in the body-n.stl frame, for checking)

Tray frame: x = across the body (as body-n.stl x), y = along the body, z = up,
origin at the plate centre, plate bottom at z = 0. The tray is symmetric across x and
can be mounted either way round, so the case end can face the front or the back.
"""

import struct
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold

HERE = Path(__file__).resolve().parent
PARTS = HERE.parent
CASE_DIR = PARTS / "canhub_case"
SEG = 96

# --- Body (measured from hardware/parts/body_frame/body-n.stl) ------------------------------------------
TUBE_X = 26.1          # tube centres at x = +/-26.1
TUBE_R = 12.5          # tubes are 25 mm across
TUBE_Z_BODY = -8.7     # tube centre height in the body frame
BODY_Y_CENTRE = 751.35  # middle of body-n.stl along y

# --- Tray -------------------------------------------------------------------------------
W, L, T = 92.0, 175.0, 4.0   # width (x), length (y), plate thickness. Half-width 46 stays
                             # inside the knee motors (inner edge 50.6 mm from centre).
CORNER_R = 6.0
GAP = 8.0                    # plate top to tube bottom: cable channel
SADDLE_Y = 78.0              # saddle / tube-tie positions along y (+/-)
SADDLE_LEN = 14.0
SADDLE_HALF_W = 11.0
SADDLE_TOP = T + GAP + 6.0   # cradle wraps 6 mm up the tube
CRADLE_R = TUBE_R + 0.25
TUBE_Z = T + GAP + TUBE_R    # tube centre in the tray frame

TIE_W, TIE_L = 2.6, 5.6      # zip-tie slot (fits ties up to ~5 mm wide, ~1.5 mm thick)
TUBE_TIE_DX = TUBE_R + 3.0   # tube tie slots this far either side of the tube centre

# --- CAN hub case (measured from canhub_case_base_snap.stl) --------------------------------
# Ear holes 81.4 x 43.0 mm, case 69.8 x 59.8 mm, ears 3 mm thick. On the tray the long
# (ear) direction runs along y.
CASE_Y = -27.0               # case centre along y
CASE_HOLE_DY = 81.41 / 2
CASE_HOLE_DX = 43.0 / 2
EAR_HALF_W = 4.5             # ears are 9 mm across the tray (x) around the hole;
                             # along y they run 10 mm out from the case, hole in the middle
EAR_SLOT_GAP = 3.0           # tie slots this far outside each side of the ear
CASE_HALF_W = 29.9           # case body half-width across the tray
STRAP_DX = CASE_HALF_W + 3.6  # strap slots just outside the case sides
STRAP_DYS = (-18.0, 18.0)    # two straps across the case, either side of its middle
CASE_CENTRE_IN_STL = (32.49, 27.49)  # ear-hole pattern centre in the base STL frame

# --- Cable features ------------------------------------------------------------------------
EDGE_TIE_X = 40.0                         # edge slots: tie goes through and round the edge
EDGE_TIE_YS = [-60, -40, -20, 0, 20, 40, 60]
HUB_TIE_XS = [-28, -14, 0, 14, 28]        # hub zone grid (ties strap the hub module)
HUB_TIE_YS = [32, 48, 64]
PASS_Y, PASS_W, PASS_H = 22.0, 26.0, 9.0  # cable pass-through between channel and underside
END_NOTCH_W, END_NOTCH_D = 22.0, 7.0      # notches at both ends for cables coming from the legs


def rounded_rect(w, h, r):
    return CrossSection.square((w - 2 * r, h - 2 * r), center=True).offset(r, JoinType.Round, quality=SEG)


def slot(cx, cy, w=TIE_W, l=TIE_L, along_y=True, z0=-1.0, h=T + 2.0):
    sw, sl = (w, l) if along_y else (l, w)
    cs = rounded_rect(sw, sl, w / 2 - 0.01)
    return cs.extrude(h).translate((cx, cy, z0))


def build_tray():
    plate = rounded_rect(W, L, CORNER_R).extrude(T)

    # Saddles: blocks with a cradle cut to the tube.
    for sx in (-TUBE_X, TUBE_X):
        for sy in (-SADDLE_Y, SADDLE_Y):
            block = Manifold.cube((2 * SADDLE_HALF_W, SADDLE_LEN, SADDLE_TOP - T + 0.01), center=False)
            block = block.translate((sx - SADDLE_HALF_W, sy - SADDLE_LEN / 2, T - 0.01))
            cradle = Manifold.cylinder(SADDLE_LEN + 2, CRADLE_R, CRADLE_R, SEG, center=True)
            cradle = cradle.rotate((90, 0, 0)).translate((sx, sy, TUBE_Z))
            plate = plate + (block - cradle)

    cuts = []
    # Tube ties: one slot either side of each tube, at each saddle.
    for sx in (-TUBE_X, TUBE_X):
        for sy in (-SADDLE_Y, SADDLE_Y):
            for d in (-TUBE_TIE_DX, TUBE_TIE_DX):
                cuts.append(slot(sx + d, sy))
    # Case ears: a slot either side of each ear; the tie crosses the ear and clamps it.
    for sx in (-1, 1):
        for dy in (-CASE_HOLE_DY, CASE_HOLE_DY):
            y = CASE_Y + dy
            for side in (-1, 1):
                cuts.append(slot(sx * (CASE_HOLE_DX + side * (EAR_HALF_W + EAR_SLOT_GAP)), y))
    # Case straps: slot pairs either side of the case body.
    for sx in (-STRAP_DX, STRAP_DX):
        for dy in STRAP_DYS:
            cuts.append(slot(sx, CASE_Y + dy))
    # Edge slots, hub grid, pass-through, end notches.
    for x in (-EDGE_TIE_X, EDGE_TIE_X):
        for y in EDGE_TIE_YS:
            cuts.append(slot(x, y))
    for x in HUB_TIE_XS:
        for y in HUB_TIE_YS:
            cuts.append(slot(x, y))
    cuts.append(rounded_rect(PASS_W, PASS_H, PASS_H / 2 - 0.01).extrude(T + 2).translate((0, PASS_Y, -1)))
    for sy in (-1, 1):
        notch = rounded_rect(END_NOTCH_W, 2 * END_NOTCH_D, 4).extrude(T + 2)
        cuts.append(notch.translate((0, sy * L / 2, -1)))

    for c in cuts:
        plate = plate - c
    return plate


# --- STL io ----------------------------------------------------------------------------------
def load_stl(path):
    d = Path(path).read_bytes()
    n = struct.unpack("<I", d[80:84])[0]
    a = np.frombuffer(d[84:84 + n * 50], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    return a["v"].reshape(-1, 3, 3).astype(float)


def tris_of(m):
    mesh = m.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3]
    return v[np.asarray(mesh.tri_verts)]


def write_stl(path, tris):
    tris = np.asarray(tris, dtype=np.float32)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(tris), dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    rec["n"], rec["v"] = n, tris.reshape(-1, 9)
    with open(path, "wb") as f:
        f.write(b"Rubicon undertray".ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        f.write(rec.tobytes())


def to_body_frame(tris):
    """Tray frame -> body-n.stl frame (tray hung under the tubes, centred on the body)."""
    out = tris.copy()
    out[..., 1] += BODY_Y_CENTRE
    out[..., 2] += TUBE_Z_BODY - TUBE_Z
    return out


def case_in_tray_frame(tris):
    """Case base STL -> tray frame: floor on the plate underside, hanging down, ears along y."""
    p = tris - np.array([*CASE_CENTRE_IN_STL, 0.0])
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    # case x (ear direction) -> tray y; case y -> tray x; case z -> down from the plate
    return np.stack([y, x + CASE_Y, -z], axis=-1)  # a proper rotation: winding is kept


def lid_in_tray_frame(tris, lid_height=19.7):
    """Lid STL (printed face down, y mirrored to the base) -> snapped on the base, tray frame.

    Flipping the lid over (180 deg about x) lines it up with the base; its outer face then
    sits lid_height below the base floor (base walls 17.2 mm + lid plate 2.5 mm).
    """
    t = tris * np.array([1.0, -1.0, -1.0]) + np.array([0.0, 0.0, lid_height])
    return case_in_tray_frame(t)


def main():
    tray = build_tray()
    assert tray.status().name == "NoError", tray.status()
    tt = tris_of(tray)
    write_stl(HERE / "undertray.stl", tt)

    base = case_in_tray_frame(load_stl(CASE_DIR / "canhub_case_base_snap.stl"))
    lid = lid_in_tray_frame(load_stl(CASE_DIR / "canhub_case_lid_snap.stl"))
    write_stl(HERE / "undertray_assembly.stl", to_body_frame(np.concatenate([tt, base, lid])))

    lo, hi = tt.reshape(-1, 3).min(0), tt.reshape(-1, 3).max(0)
    print(f"undertray.stl: {len(tt)} triangles, {hi[0]-lo[0]:.1f} x {hi[1]-lo[1]:.1f} x {hi[2]-lo[2]:.1f} mm, "
          f"{tray.volume()/1000:.1f} cm^3")
    print(f"plate bottom at body z = {TUBE_Z_BODY - TUBE_Z:.1f} mm; lid face at {TUBE_Z_BODY - TUBE_Z - 19.7:.1f} mm")


if __name__ == "__main__":
    main()
