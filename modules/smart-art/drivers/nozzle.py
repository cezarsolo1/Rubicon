"""Spray nozzle: a valve at the tip. Paint pot and compressor stay on the ground, hoses go up the bar.

    nozzle.load("#ff7a00")   # rinse the hose and connect the next colour
    nozzle.down()            # valve open  (same names as the pen, so plotter.py can use either)
    nozzle.up()              # valve closed
    nozzle.is_down

SIMULATION ONLY: no valve chosen yet, so real=True stops with an error.
"""
import time

from drivers.pen import Pen


class Nozzle(Pen):
    MOVE_S = 0.05          # s, time the valve needs (guess)
    RINSE_S = 2.0          # s, only in the simulation; by hand it takes minutes

    def __init__(self, real=False):
        super().__init__(real)
        self.colour = None

    def load(self, colour):
        self.up()
        self.colour = colour
        if self.wait:
            time.sleep(self.RINSE_S)
