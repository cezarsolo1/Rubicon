"""Spray version of the wall plotter: a nozzle instead of the pen, for murals.

Only the nozzle with its valve is at the tip. The paint pot and compressor stand on the ground
behind the dog; an air hose and a paint hose are clamped on its back, then go up the bar. Next to
the piston they hang in a loop, which gets shorter as the piston goes out.

The spray is a soft round spot, strongest in the middle, wider with more distance. Line width,
paint flow, distance and all weights are GUESSES until tried by hand on cardboard. No drips, no
wind, no paint mist; the hoses have weight but do not pull.
"""
import mujoco
import numpy as np

import view_plotter
from view_plotter import MOUNT, WALL_GAP, arm

DISTANCE = 0.10                    # m, nozzle to wall
SPOT = 0.0035 / DISTANCE           # spread of the spot (sigma) per metre of distance: 3.5 mm here
FLOW = 3.0                         # paint in the middle of one line at SPEED: 1 - exp(-3) = 95 % cover
SPEED = 0.08                       # m/s, nozzle speed
LINE = 0.012                       # m, width of one sprayed line (where it covers half)
NOZZLE_KG, HOSE_KG_M = 0.20, 0.12  # nozzle with valve; both hoses full, per metre
HOSE = 0.64                        # m of hose in the loop
TILES = 110                        # paint patches per side
MARGIN = 0.02                      # m painted area round the picture, for soft edges
WALL = [0.88, 0.87, 0.83]
EVERY = 5                          # simulation steps between two bits of spray


def _tool(area):
    def add(spec, axis):
        look = dict(contype=0, conaffinity=0, density=0)
        cyl, box = mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX
        world, trunk, bar, rod = (spec.worldbody, spec.body("trunk"), spec.body("bar"), spec.body("piston_rod"))
        steel, dark = [0.7, 0.72, 0.75, 1], [0.2, 0.2, 0.22, 1]
        tip = -(WALL_GAP - DISTANCE)          # bar frame: x up the bar, -y to the wall
        rod.add_geom(name="valve", type=box, size=[0.013, 0.018, 0.013], pos=[0, -0.02, 0], rgba=dark,
                     mass=NOZZLE_KG, contype=0, conaffinity=0)
        rod.add_geom(name="nozzle", type=cyl, size=[0.006, 0, 0], fromto=[0, -0.038, 0, 0, tip, 0],
                     rgba=steel, **look)
        rod.add_geom(name="jet", type=cyl, size=[0.004, 0, 0], fromto=[0, tip, 0, 0, tip - DISTANCE, 0],
                     rgba=[1, 1, 1, 0], **look)
        rod.add_site(name="nozzle", pos=[0, tip, 0])

        # Hoses. The loop is two strands beside the bar; its bottom moves half as far as the piston.
        side = 0.030
        bottom = (arm.BAR_END + arm.SHORTEST - HOSE) / 2
        loop = bar.add_body(name="hose_loop", pos=[bottom, 0, side])
        loop.add_joint(name="hose_loop", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0])
        loop.add_geom(name="loop_mass", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005, 0, 0],
                      mass=HOSE * HOSE_KG_M, group=4, contype=0, conaffinity=0)
        spec.add_equality(name="hose_loop", type=mujoco.mjtEq.mjEQ_JOINT, name1="hose_loop", name2="piston",
                          objtype=mujoco.mjtObj.mjOBJ_JOINT, data=[0, 0.5] + [0] * 10)
        bar.add_geom(name="bar_hose", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005, 0, 0],
                     pos=[arm.BAR_END / 2, 0, side], mass=arm.BAR_END * HOSE_KG_M, group=4,
                     contype=0, conaffinity=0)
        back = -0.60                          # m, pot and compressor behind the dog
        world.add_geom(name="pot", type=cyl, size=[0.07, 0.10, 0], pos=[back, -0.16, 0.10], rgba=steel, **look)
        world.add_geom(name="pot_lid", type=cyl, size=[0.075, 0.008, 0], pos=[back, -0.16, 0.208], rgba=dark,
                       **look)
        world.add_geom(name="pot_label", type=cyl, size=[0.0715, 0.035, 0], pos=[back, -0.16, 0.10],
                       rgba=WALL + [1], **look)
        world.add_geom(name="compressor", type=box, size=[0.12, 0.08, 0.07], pos=[back, 0.12, 0.09],
                       rgba=[0.15, 0.35, 0.8, 1], **look)
        for name, y, start, colour in (("paint", -0.007, [back + 0.07, -0.16, 0.17], WALL + [1]),
                                       ("air", 0.007, [back + 0.12, 0.12, 0.09], [0.1, 0.3, 0.9, 1])):
            hose = spec.add_tendon(name=f"{name}_hose", rgba=colour, width=0.004)
            top = [[arm.BAR_END - 0.01, y, side]]
            for i, (body, pos) in enumerate((
                    (world, start), (world, [-0.42, start[1] * 0.7, 0.006]), (world, [-0.30, y * 3, 0.006]),
                    (trunk, [-0.135, y, 0.034]),                       # clamp on the dog's back
                    (trunk, [-0.105, y - 0.050, 0.05]), (trunk, [0.03, y - 0.050, 0.05]),
                    (bar, [0.06, y, side]), (bar, top[0]),
                    (bar, [arm.BAR_END - 0.005, y, side + 0.012]),
                    (loop, [0, y, 0.012]), (loop, [-0.018, y, 0.022]), (loop, [0, y, 0.032]),
                    (rod, [-0.02, y, side + 0.032]), (rod, [0.0, -0.02 + y, 0.013]))):
                body.add_site(name=f"{name}{i}", pos=pos, size=[0.001] * 3, group=5)
                hose.wrap_site(f"{name}{i}")

        x, z, size = area
        tile = (size + 2 * MARGIN) / TILES
        for i in range(TILES * TILES):        # hidden until painted; row by row from bottom left
            world.add_geom(name=f"tile{i}", type=box, size=[0.0003, tile / 2, tile / 2], rgba=WALL + [0],
                           pos=[axis[0] + WALL_GAP, -(x + (i % TILES - (TILES - 1) / 2) * tile),
                                axis[2] + z + (i // TILES - (TILES - 1) / 2) * tile], **look)
    return add


def build(area):
    """area: (x, z, size) of the square to paint, metres from the servo axis."""
    return view_plotter.build(_tool(area))


def rgb(colour):
    return np.array([int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)])


class Spray:
    """Control callback part: puts paint on the wall in front of the open nozzle."""

    def __init__(self, m, nozzle, area):
        self.nozzle, self.site = nozzle, m.site("nozzle").id
        self.first, self.jet = m.geom("tile0").id, m.geom("jet").id
        self.show = [m.geom("pot_label").id, m.tendon("paint_hose").id]
        self.axis = m.body("trunk").pos + MOUNT
        x, z, size = area
        self.tile = (size + 2 * MARGIN) / TILES
        steps = (np.arange(TILES) - (TILES - 1) / 2) * self.tile
        self.x, self.z = x + steps, z + steps     # tile centres
        self.last_t = 0.0
        self.clear(m)

    def clear(self, m):
        self.colours = np.tile(np.array(WALL), (TILES, TILES, 1))      # [row, column]
        self.amount = np.zeros((TILES, TILES))                         # 1 = middle of one line
        self.next_t = 0.0
        m.geom_rgba[self.first:self.first + TILES**2, 3] = 0

    def __call__(self, m, d):
        if d.time < self.last_t:                  # simulation was reset: clean wall
            self.clear(m)
        self.last_t = d.time
        on = self.nozzle.is_down and self.nozzle.colour
        m.geom_rgba[self.jet, 3] = 0.45 if on else 0
        if self.nozzle.colour:
            paint = rgb(self.nozzle.colour)
            for table, i in ((m.geom_rgba, self.show[0]), (m.tendon_rgba, self.show[1]), (m.geom_rgba, self.jet)):
                table[i, :3] = paint
        if not on or d.time < self.next_t:
            return
        dt = EVERY * m.opt.timestep
        self.next_t = d.time + dt - m.opt.timestep / 2
        # Where the jet meets the wall (the nozzle may be tilted), and how wide it is there.
        p, way = d.site_xpos[self.site], -d.site_xmat[self.site].reshape(3, 3)[:, 1]
        far = (self.axis[0] + WALL_GAP - p[0]) / way[0]
        hit, s = p + far * way - self.axis, SPOT * far
        c = np.flatnonzero(abs(self.x + hit[1]) < 4 * s)
        r = np.flatnonzero(abs(self.z - hit[2]) < 4 * s)
        if not len(c) or not len(r):
            return
        spot = np.exp(-((self.x[c][None] + hit[1])**2 + (self.z[r][:, None] - hit[2])**2) / (2 * s * s))
        # Scaled so that a line at SPEED gets FLOW in its middle; the same paint per second always.
        dose = spot * dt * SPEED / (np.sqrt(2 * np.pi) * s) * (SPOT * DISTANCE / s)
        at = np.ix_(r, c)
        self.amount[at] += dose
        self.colours[at] += (paint - self.colours[at]) * (1 - np.exp(-FLOW * dose))[..., None]
        ids = self.first + (r[:, None] * TILES + c[None]).ravel()
        m.geom_rgba[ids, :3] = self.colours[at].reshape(-1, 3)
        m.geom_rgba[ids, 3] = 1
