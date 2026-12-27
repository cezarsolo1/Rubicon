"""Distance to the wall from the OAK-D Lite depth image.

The camera sits on its own mount (hardware/parts/oak_mount) on top of the servo mount, tilted
20 deg up: the same place on the bench and on the dog.

    camera.wall.distance       # m, servo axis to wall, straight ahead of the bar
    camera.wall.angle          # deg, 0 = facing the wall squarely
    camera.wall                # None if no wall is seen

HOW A TILTED CAMERA GIVES THE HORIZONTAL DISTANCE

Seen from the side, T = tilt (20 deg):

                          . '|  wall
        depth z       . '    |
                  . '        |
              . '  T         |
      camera +---------------+
               horizontal X

1. Middle of the picture. The camera looks along the sloped line, so it measures z, which is
   longer than the horizontal distance X. They form a right triangle:

       X = z * cos(T)          horizontal distance
       H = z * sin(T)          how far above the camera that spot is

   Example: z = 0.898 m  ->  X = 0.898 * cos(20) = 0.844 m,  H = 0.307 m

2. Any other pixel. A pixel v rows BELOW the middle looks lower than the middle one. With f =
   focal length in pixels (466 here), its point is z * v / f below the camera's centre line,
   measured square to that line. Turning the picture back by T gives:

       X = z * (cos(T) + v / f * sin(T))
       H = z * (sin(T) - v / f * cos(T))

   Example: v = 100, z = 0.833 m  ->  X = 0.833 * (0.940 + 0.215 * 0.342) = 0.844 m
   A different depth, but the same X: the wall is upright, so every pixel on it agrees.
   (z is the depth along the camera's centre line, which is what the OAK-D gives, not the
   length of the slanted line to that pixel.)

3. Sideways. A pixel u columns right of the middle is Y = z * u / f to the right.

4. The whole wall. Step 2 and 3 give (X, Y) for thousands of pixels: the wall seen from above.
   `fit_wall` draws the best straight line through them, X = a + b * Y (its Y counts to the
   left). That averages the noise, ignores the bar, and gives the wall's angle: atan(b).

5. From the servo instead of the camera. The lens is 0.069 m behind the servo axis, so

       distance = X - 0.069    ->  0.844 - 0.069 = 0.775 m

T is the camera's tilt from HORIZONTAL. If the dog itself leans nose up by P degrees, use
T = 20 + P, with P from the IMU. This code assumes P = 0. At this distance, 1 deg of lean that
is not corrected gives about 5 mm of error in step 1.

`fit_wall` only needs numpy and a depth image in metres, so it can run on the Jetson as it is.
SIMULATION ONLY so far: the picture comes from drivers/simulation.py. On the robot it has to
come from software/control/camera/oak_depth_stream.py.
"""
from dataclasses import dataclass

import numpy as np

WIDTH, HEIGHT = 640, 360
FOV_H = 69.0                          # deg, colour camera (depth is lined up with it)
FOCAL = WIDTH / 2 / np.tan(np.radians(FOV_H / 2))        # pixels
FOV_V = float(np.degrees(2 * np.arctan(HEIGHT / 2 / FOCAL)))
BASELINE = 0.075                      # m, between the two depth cameras
NEAR, FAR = 0.30, 4.0                 # m, usable depth range
TILT = np.radians(20.0)
# Body centre frame (x forward, y left, z up), m. Values from build_oak_mount.py: P0 and lens.
_U = np.array([np.cos(TILT), 0, np.sin(TILT)])           # where the camera looks
_W = np.array([-np.sin(TILT), 0, np.cos(TILT)])          # up in the picture
SEAT = np.array([0.040, 0.0, 0.086])                     # camera bottom, rear, centre
LENS = SEAT + 0.01845 * _U + 0.014 * _W
SERVO_AXIS = np.array([0.1218, 0.0617, 0.0620])          # same frame, see view_full_build.py


@dataclass
class Wall:
    distance: float      # m, servo axis to wall, along the bar's direction seen from above
    from_camera: float   # m, lens to wall, straight ahead
    angle: float         # deg, wall turned away from square
    points: float        # share of the usable pixels that lie on the wall


def add_noise(depth, rng):
    """Make perfect depth look like stereo depth: 0.15 pixel noise, 1/8 pixel steps."""
    shift = FOCAL * BASELINE / np.maximum(depth, 1e-3)
    shift = np.round((shift + rng.normal(0, 0.15, depth.shape)) * 8) / 8
    return FOCAL * BASELINE / np.maximum(shift, 1e-3)


def fit_wall(depth, rng=None):
    """Find the biggest upright flat surface in a depth image (m). Returns a Wall or None.

    The bar and roller also show up in the picture; they are ignored because the wall has far
    more points on one line when seen from above.
    """
    rng = rng or np.random.default_rng(0)
    rows, cols = np.nonzero((depth > NEAR) & (depth < FAR))
    if len(rows) < 500:
        return None
    pick = rng.choice(len(rows), min(4000, len(rows)), replace=False)
    rows, cols = rows[pick], cols[pick]
    z = depth[rows, cols]
    right = (cols + 0.5 - depth.shape[1] / 2) / FOCAL * z
    up = -(rows + 0.5 - depth.shape[0] / 2) / FOCAL * z
    # Step 2 above: _U[0] = cos(T), _W[0] = -sin(T), and up = -z * v / f
    x = LENS[0] + z * _U[0] + up * _W[0]
    y = LENS[1] - right
    # line x = a + b * y seen from above: try 200 pairs of points, keep the one most agree with
    i, j = rng.integers(0, len(x), (2, 200))
    good = np.abs(y[i] - y[j]) > 0.05
    i, j = i[good], j[good]
    if not len(i):
        return None
    b = (x[i] - x[j]) / (y[i] - y[j])
    a = x[i] - b * y[i]
    near = np.abs(x - a[:, None] - b[:, None] * y) < 0.02
    near[np.abs(b) > 1.0] = False                  # more than 45 deg off: a side wall
    on = near[near.sum(1).argmax()]
    if on.mean() < 0.2:
        return None
    b, a = np.polyfit(y[on], x[on], 1)
    return Wall(distance=float(a + b * SERVO_AXIS[1] - SERVO_AXIS[0]),
                from_camera=float(a + b * LENS[1] - LENS[0]),
                angle=float(np.degrees(np.arctan(b))), points=float(on.mean()))


class Camera:
    """Latest reading. Something else (the simulation, later the OAK-D) calls update()."""

    def __init__(self, real=False, error=0.0):
        if real:
            raise NotImplementedError("real camera not connected here yet, see drivers/camera.py")
        self.wall = None
        self.error = error        # m, added to every distance, to try out a wrong camera
        self.picture = None       # colour picture, HEIGHT x WIDTH x 3
        self.depth = None         # m
        self.count = 0

    def update(self, picture, depth):
        wall = fit_wall(depth)
        if wall:
            wall.distance += self.error
            wall.from_camera += self.error
        self.picture, self.depth, self.wall = picture, depth, wall
        self.count += 1
