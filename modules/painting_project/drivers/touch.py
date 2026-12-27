"""Touch feedback: how hard the roller presses on the wall.

    touch.force        # N, 0 = in the air
    touch.touching     # True from 1 N

SIMULATION ONLY so far (drivers/simulation.py fills in `force`). On the robot this needs a small
force sensor between piston and roller, for example a load cell with an HX711 board on the ESP32.
"""
TOUCH_N = 1.0


class Touch:
    def __init__(self):
        self.force = 0.0

    @property
    def touching(self):
        return bool(self.force > TOUCH_N)
