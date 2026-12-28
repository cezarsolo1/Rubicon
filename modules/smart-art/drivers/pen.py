"""Pen lift: a tiny servo at the tip that pulls the pen off the wall; a soft spring presses it on.

    pen.down()         # on the wall, returns when it is there
    pen.up()
    pen.is_down

SIMULATION ONLY: no lift servo chosen yet, so real=True stops with an error.
"""
import time


class Pen:
    MOVE_S = 0.3           # s, time the lift needs

    def __init__(self, real=False):
        if real:
            raise NotImplementedError("no real pen lift yet, see drivers/pen.py")
        self.is_down = False
        self.wait = False      # the simulation switches this on

    def _set(self, down):
        if down != self.is_down:
            self.is_down = down
            if self.wait:
                time.sleep(self.MOVE_S)

    def down(self):
        self._set(True)

    def up(self):
        self._set(False)
