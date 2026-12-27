"""Where the roller is, and how to get it somewhere: cartesian (x, z) <-> polar (angle, length).

Everything is measured from the servo axis, seen from the side: x = forward, z = up (m).

                      o roller (x, z)          wall
                  . ' |                          |
        R     . '     | z                        |
          . '  angle  |                          |
        +-------------+                          |
      servo     x                                |
        |<------------ wall distance ----------->|   (from the camera)

1. FROM THE WALL TO x. The camera gives the wall distance. The roller's axle must stay one roller
   radius, plus any gap you want, in front of it:

       x = wall distance - roller radius - gap

2. FROM (x, z) TO SERVO AND PISTON (polar):

       R      = sqrt(x^2 + z^2)            how far the roller is from the servo
       angle  = atan2(z, x)                -> servo
       length = R - 0.731                  -> piston (0.731 m = servo to roller, piston fully in)

   Example: wall 0.775 m, gap 1.5 cm, z = 0.50 m
       x = 0.775 - 0.024 - 0.015 = 0.736 m
       R = sqrt(0.736^2 + 0.500^2) = 0.890 m
       angle = atan2(0.500, 0.736) = 34.2 deg,  length = 0.890 - 0.731 = 0.159 m

3. SMALL CORRECTION. The bar's centre line runs 2.8 mm above the servo axis, not through it. The
   functions below include that; it changes the example by 0.2 deg.
"""
import math

SHORTEST = 0.731          # m, servo axis to roller axle with the piston fully in
BAR_OFFSET = 0.0028       # m, bar centre line above the servo axis
ROLLER_R = 0.024          # m


def to_cartesian(deg, length):
    """Bar angle and piston length -> (x, z) of the roller axle."""
    a, r = math.radians(deg), SHORTEST + length
    return (r * math.cos(a) - BAR_OFFSET * math.sin(a),
            r * math.sin(a) + BAR_OFFSET * math.cos(a))


def to_polar(x, z):
    """(x, z) of the roller axle -> bar angle (deg) and piston length (m)."""
    r = math.hypot(x, z)
    angle = math.atan2(z, x) - math.asin(BAR_OFFSET / r)
    return math.degrees(angle), math.sqrt(r**2 - BAR_OFFSET**2) - SHORTEST


def wall_x(distance, gap=0.0):
    """x of the roller axle that leaves this gap (m) to a wall at this distance."""
    return distance - ROLLER_R - gap


def wall_length(deg, touch_x):
    """Piston length that puts the roller axle at x = touch_x at this bar angle."""
    a = math.radians(deg)
    return (touch_x + BAR_OFFSET * math.sin(a)) / math.cos(a) - SHORTEST
