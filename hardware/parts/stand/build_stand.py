"""Generate the parking stand: two towers that cradle the body tubes, tied to two floor bars.

The robot rests on both tubes at each end, in the short straight stretch between the
under-body tray (hardware/parts/undertray) and the tube flares at the end plates. Each tower's
U-cradles hold the tubes 52 mm apart and the 170 mm wide feet stop it rolling sideways;
two bars join the feet so the towers stay square. Everything is held with zip ties.

Run:  .venv/bin/python hardware/parts/stand/build_stand.py
Out:  stand_tower.stl  (print 2, upright: foot on the bed, cradles up)
      stand_bar.stl    (print 2, flat; turn it diagonal on a 180 mm bed)
      stand_assembly.stl (towers + bars in the stand frame, for checking)

Zip ties (3.6 mm): 4 round the tubes (one per tube per tower, through the tunnel under
the tube) and 4 for the bars (one per bar end, through the foot slots, over the bar).

Stand frame: x = across the robot (as body-n.stl x), y = along the robot, z = up from the
floor, origin on the floor under the robot's centre. The towers sit at y = +/-TOWER_Y.
"""

import sys
from pathlib import Path

import numpy as np
from manifold3d import Manifold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "undertray"))
from build_undertray import TUBE_R, TUBE_X, rounded_rect, slot, tris_of, write_stl  # noqa: E402

SEG = 96

# --- Where the robot lets us be (measured from body-n.stl and the sim trunk) -------------
# Tubes are straight from the tray end (y = 87.5) to ~124, where they flare into the end
# plates; the hip motors are >= 48 mm to the side there. Knee motors stay >= 50 mm to the
# side, so everything taller than the gussets keeps |x| <= 42.6.
TOWER_Y = 107.0          # cradle centre along y
CRADLE_LEN = 26.0        # 94 .. 120
WALL = 4.0
HALF_W = TUBE_X + TUBE_R + WALL   # 42.6: column and cradle half-width
CRADLE_R = TUBE_R + 0.25
TUBE_Z = 136.0           # tube centre above the floor = tower height. 136 (was 178): standing up
                         # into the walking stance lifts the tubes ~46 mm off the cradles and the CAN
                         # hub case 15 mm above the towers. Walking off still needs narrower tops:
                         # the knee motors pass only ~8 mm beside the +/-42.6 mm cradle block.
GAP_HALF = TUBE_X - TUBE_R - WALL  # 9.6: open slot between the two saddles (ties, cables)

TIE_WIDTH_CLEAR = 5.0    # tunnel width along y for 3.6 mm ties
TUNNEL_H = 3.0
TUNNEL_TOP = TUBE_Z - CRADLE_R - 3.0  # 3 mm of plastic between the tube and the tunnel

# --- Foot and gussets ------------------------------------------------------------------------
FOOT_W, FOOT_L, FOOT_T = 170.0, 64.0, 6.0

# --- Column: I-beam, to keep print time down ----------------------------------------------
# A thin web across the robot with a full-depth rib at each side edge; full depth (the
# cradle length) only in the block at the top, reached by a 45 deg chamfer (no supports).
WEB_T = 12.0             # web depth along y
FLANGE_W = 6.0           # side ribs, full CRADLE_LEN deep
TOP_BLOCK_H = 6.0        # solid below the tie tunnels before the chamfer starts
GUSSET_Y_X = (-30.0, 0.0, 30.0)  # gussets in front of / behind the column
GUSSET_Y_T, GUSSET_Y_H = 6.0, 60.0
GUSSET_X_T, GUSSET_X_H, GUSSET_X_REACH = 8.0, 40.0, 80.0  # side gussets, at the column centre

# --- Bars ------------------------------------------------------------------------------------
BAR_X = 62.0             # bar centre line, both sides
BAR_W, BAR_T = 20.0, 8.0
BAR_END = TOWER_Y - 9.0  # bars stop short of the side gussets
PEG_Y, PEG_D, PEG_H = TOWER_Y - 15.0, 6.0, 6.0
PEG_CLEAR = 0.4
TIE_Y = TOWER_Y - 25.0   # bar tie position along y
TIE_CHANNEL_D = 1.6      # recess under the foot so the tie doesn't rock the tower


def triangle(pts):
    """CrossSection from 2D points (convex polygon), wound counter-clockwise.

    manifold3d needs numpy arrays here: a list of tuples crashes it.
    """
    from manifold3d import CrossSection
    a = np.asarray(pts, dtype=float)
    area = 0.5 * np.sum(a[:, 0] * np.roll(a[:, 1], -1) - np.roll(a[:, 0], -1) * a[:, 1])
    if area < 0:
        a = a[::-1].copy()
    return CrossSection([a])


def wedge_yz(y0, y1, h, thickness, cx):
    """Triangle in the y-z plane: height h at y0, zero at y1, extruded thickness along x."""
    m = triangle([(y0, 0.0), (y1, 0.0), (y0, h)]).extrude(thickness)
    m = m.rotate((90, 0, 90))                   # (u, v, w) -> (x=w, y=u, z=v)
    return m.translate((cx - thickness / 2, 0, 0))


def wedge_xz(x0, x1, h, thickness, cy):
    """Triangle in the x-z plane: height h at x0, zero at x1, extruded thickness along y."""
    m = triangle([(x0, 0.0), (x1, 0.0), (x0, h)]).extrude(thickness)
    m = m.rotate((90, 0, 0))                    # (u, v, w) -> (x=u, y=-w, z=v)
    return m.translate((0, cy + thickness / 2, 0))


def build_tower():
    """One tower, in the stand frame at y = +TOWER_Y (the other is this turned 180 deg)."""
    y0, y1 = TOWER_Y - CRADLE_LEN / 2, TOWER_Y + CRADLE_LEN / 2
    foot = rounded_rect(FOOT_W, FOOT_L, 8.0).extrude(FOOT_T).translate((0, TOWER_Y, 0))
    block_z0 = TUNNEL_TOP - TUNNEL_H - TOP_BLOCK_H
    chamfer = (CRADLE_LEN - WEB_T) / 2
    top = Manifold.cube((2 * HALF_W, CRADLE_LEN, TUBE_Z - block_z0), center=False).translate((-HALF_W, y0, block_z0))
    # 45 deg chamfer from the web out to the block, in the y-z plane, across the full width
    trap = triangle([(TOWER_Y - WEB_T / 2, block_z0 - chamfer), (TOWER_Y + WEB_T / 2, block_z0 - chamfer),
                     (y1, block_z0 + 0.01), (y0, block_z0 + 0.01)])
    trap = trap.extrude(2 * HALF_W).rotate((90, 0, 90)).translate((-HALF_W, 0, 0))
    web = Manifold.cube((2 * HALF_W, WEB_T, block_z0), center=False).translate((-HALF_W, TOWER_Y - WEB_T / 2, 0))
    ribs = [Manifold.cube((FLANGE_W, CRADLE_LEN, block_z0 + 0.01), center=False)
            .translate((sx * HALF_W - (FLANGE_W if sx > 0 else 0), y0, 0)) for sx in (-1, 1)]
    tower = foot + web + trap + top + ribs[0] + ribs[1]

    for gx in GUSSET_Y_X:
        w0, w1 = TOWER_Y - WEB_T / 2, TOWER_Y + WEB_T / 2
        tower = tower + wedge_yz(w0 + 0.01, TOWER_Y - FOOT_L / 2 + 2, GUSSET_Y_H, GUSSET_Y_T, gx)
        tower = tower + wedge_yz(w1 - 0.01, TOWER_Y + FOOT_L / 2 - 2, GUSSET_Y_H, GUSSET_Y_T, gx)
    for sx in (-1, 1):
        tower = tower + wedge_xz(sx * (HALF_W - 0.01), sx * GUSSET_X_REACH, GUSSET_X_H, GUSSET_X_T, TOWER_Y)

    cuts = []
    for sx in (-TUBE_X, TUBE_X):
        cradle = Manifold.cylinder(CRADLE_LEN + 2, CRADLE_R, CRADLE_R, SEG, center=True)
        cuts.append(cradle.rotate((90, 0, 0)).translate((sx, TOWER_Y, TUBE_Z)))
        # open the cradle straight up above the tube centre
        cuts.append(Manifold.cube((2 * CRADLE_R, CRADLE_LEN + 2, 20), center=False)
                    .translate((sx - CRADLE_R, y0 - 1, TUBE_Z)))
    # gap between the saddles, down to the tunnel floor
    cuts.append(Manifold.cube((2 * GAP_HALF, CRADLE_LEN + 2, 40), center=False)
                .translate((-GAP_HALF, y0 - 1, TUNNEL_TOP - TUNNEL_H)))
    # tie tunnel under each tube: outer face -> centre gap
    for sx in (-1, 1):
        x_in, x_out = sx * (GAP_HALF - 1), sx * (HALF_W + 1)
        xa, xb = min(x_in, x_out), max(x_in, x_out)
        cuts.append(Manifold.cube((xb - xa, TIE_WIDTH_CLEAR, TUNNEL_H), center=False)
                    .translate((xa, TOWER_Y - TIE_WIDTH_CLEAR / 2, TUNNEL_TOP - TUNNEL_H)))
    # bar fixings on the inner half of the foot: tie slots either side of the bar + channel
    for sx in (-1, 1):
        for d in (-1, 1):
            cuts.append(slot(sx * BAR_X + d * (BAR_W / 2 + 2.5), TIE_Y, z0=-1, h=FOOT_T + 2))
        cuts.append(Manifold.cube((BAR_W + 10, 6.0, TIE_CHANNEL_D + 1), center=False)
                    .translate((sx * BAR_X - (BAR_W + 10) / 2, TIE_Y - 3.0, -1)))
    for c in cuts:
        tower = tower - c

    # pegs that locate the bars
    for sx in (-1, 1):
        peg = Manifold.cylinder(PEG_H + 0.01, PEG_D / 2, PEG_D / 2, 48).translate((sx * BAR_X, PEG_Y, FOOT_T - 0.01))
        tower = tower + peg
    return tower


def build_bar():
    """One bar, in the stand frame at x = +BAR_X, lying on the feet."""
    length = 2 * BAR_END
    bar = rounded_rect(BAR_W, length, 4.0).extrude(BAR_T)
    for sy in (-1, 1):
        hole = Manifold.cylinder(BAR_T + 2, PEG_D / 2 + PEG_CLEAR, PEG_D / 2 + PEG_CLEAR, 48)
        bar = bar - hole.translate((0, sy * PEG_Y, -1))
        # shallow saddle on top where the tie crosses
        bar = bar - Manifold.cube((BAR_W + 2, 6.0, 1.0), center=False).translate((-BAR_W / 2 - 1, sy * TIE_Y - 3.0, BAR_T - 1.0))
    return bar.translate((BAR_X, 0, FOOT_T))


def assembly():
    t = build_tower()
    other = t.rotate((0, 0, 180))
    b = build_bar()
    return [t, other, b, b.mirror((1, 0, 0))]


def main():
    tower, bar = build_tower(), build_bar()
    for m in (tower, bar):
        assert m.status().name == "NoError", m.status()
    tt = tris_of(tower)
    tt[..., 1] -= TOWER_Y          # print file centred on the origin
    write_stl(HERE / "stand_tower.stl", tt)
    bt = tris_of(bar)
    bt[..., 0] -= BAR_X
    bt[..., 2] -= FOOT_T
    write_stl(HERE / "stand_bar.stl", bt)
    write_stl(HERE / "stand_assembly.stl", np.concatenate([tris_of(m) for m in assembly()]))
    for name, t in (("stand_tower", tt), ("stand_bar", bt)):
        lo, hi = t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)
        print(f"{name}.stl: {hi[0]-lo[0]:.1f} x {hi[1]-lo[1]:.1f} x {hi[2]-lo[2]:.1f} mm")
    print(f"tower {tower.volume()/1000:.0f} cm^3, bar {bar.volume()/1000:.0f} cm^3; "
          f"tube centre {TUBE_Z:.0f} mm above the floor")


if __name__ == "__main__":
    main()
