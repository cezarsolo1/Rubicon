"""Bar servo, through the ESP32 on USB serial.

Speaks the protocol of the sketch in modules/sketch_jun11a_copy_20261222184150/ (servo on
pin 13, 115200 baud): `u<us>` sets the pulse width, and the ESP32 replies `Pulse: ...`.

Opening the port resets the ESP32, and the sketch then sends the servo to 1500 us at full
speed. So keep the bar clear when connecting.

    servo = Servo(real=True)
    servo.up(5)            # 5 deg up from where it is
    servo.down(5)
    servo.move_to(20)      # smoothly to 20 deg, returns when there
    servo.angle            # current angle (commanded)
    servo.step_to(20, dt)  # one small step, for a control loop that runs every dt seconds

Angles are bar angles: 0 = level, + = up. CHECK LEVEL_US, US_PER_DEG and DIRECTION on the real
servo before trusting them.
"""
import glob
import time

BAUD = 115200
LEVEL_US = 1500            # pulse with the bar level (also where the ESP32 starts)
US_PER_DEG = 2000 / 180    # 500-2500 us over 180 deg; a 270 deg servo needs 2000 / 270
DIRECTION = 1              # -1 if + moves the bar down
MIN_DEG, MAX_DEG = -10.0, 60.0   # below -10 the bar hits the front-left hip motor on the dog
MAX_SPEED = 20.0           # deg/s


def find_port():
    ports = sorted(glob.glob("/dev/cu.usbserial-*") + glob.glob("/dev/ttyUSB*"))
    if len(ports) != 1:
        raise RuntimeError(f"expected one ESP32 serial port, found {ports or 'none'}; "
                           "plug it in, or pass the port")
    return ports[0]


class Servo:
    """real=False only keeps track of the position and sends nothing (the simulation reads it)."""

    def __init__(self, real=False, port=None, low=MIN_DEG, high=MAX_DEG):
        self.angle = 0.0
        self.low, self.high = low, high
        self.serial = None
        self.wait = real       # move_to takes real time; the simulation switches this on too
        if real:
            import serial
            self.serial = serial.Serial(port or find_port(), BAUD, timeout=0.5)
            time.sleep(2)                      # ESP32 boots
            self.serial.reset_input_buffer()
            self._send(LEVEL_US)
            if not self.serial.readline().startswith(b"Pulse:"):
                self.close()
                raise RuntimeError("the ESP32 did not answer; is the servo sketch on it?")

    def _send(self, us):
        self.serial.write(f"u{round(us)}\n".encode())

    def step_to(self, deg, dt):
        """Move towards `deg` for one control step of `dt` s, no faster than MAX_SPEED."""
        deg = min(max(deg, self.low), self.high)
        most = MAX_SPEED * dt
        self.angle += min(max(deg - self.angle, -most), most)
        if self.serial:
            self._send(LEVEL_US + DIRECTION * self.angle * US_PER_DEG)
            self.serial.reset_input_buffer()   # drop the replies
        return self.angle                      # commanded: this servo reports no position

    def move_to(self, deg, dt=0.02):
        """Move smoothly to `deg` and return when there. Ctrl+C stops the bar where it is."""
        before = None
        while self.step_to(deg, dt) != before:
            before = self.angle
            if self.wait:
                time.sleep(dt)
        return self.angle

    def up(self, deg=5.0):
        return self.move_to(self.angle + deg)

    def down(self, deg=5.0):
        return self.move_to(self.angle - deg)

    def close(self):
        if self.serial:
            self.serial.close()
