"""Linear piston that slides the roller out of the bar.

    piston.out(0.05)           # 5 cm further out
    piston.back(0.05)          # 5 cm back in
    piston.move_to(0.3)        # smoothly to 0.3 m, returns when there
    piston.length              # current length (commanded), 0 = fully in
    piston.step_to(0.3, dt)    # one small step, for a control loop that runs every dt seconds

SIMULATION ONLY: no real piston has been chosen, and the ESP32 sketch only drives the servo, so
real=True stops with an error. To finish it, add the piston's commands to the ESP32 sketch and
send them from `step_to`.
"""
import time

MIN_M, MAX_M = 0.0, 0.5    # travel
MAX_SPEED = 0.10           # m/s, guess


class Piston:
    def __init__(self, real=False):
        if real:
            raise NotImplementedError("no real piston yet, see drivers/piston.py")
        self.length = 0.0
        self.wait = False      # move_to takes real time; the simulation switches this on

    def step_to(self, metres, dt):
        """Move towards `metres` for one control step of `dt` s, no faster than MAX_SPEED."""
        metres = min(max(metres, MIN_M), MAX_M)
        most = MAX_SPEED * dt
        self.length += min(max(metres - self.length, -most), most)
        return self.length

    def move_to(self, metres, dt=0.02):
        """Move smoothly to `metres` and return when there."""
        before = None
        while self.step_to(metres, dt) != before:
            before = self.length
            if self.wait:
                time.sleep(dt)
        return self.length

    def out(self, metres=0.05):
        return self.move_to(self.length + metres)

    def back(self, metres=0.05):
        return self.move_to(self.length - metres)
