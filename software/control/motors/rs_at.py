#!/usr/bin/env python3
"""
rs_at.py: control RobStride RS00 motors through the RobStride USB-CAN module
(AT mode, CH340 serial port) using pyserial. Works on Linux and Windows.
NOT TESTED ON REAL HARDWARE.
    python3 rs_at.py scan
    python3 rs_at.py status --ids 1 2
    python3 rs_at.py spin --ids 1 --speed 1.0 --seconds 3
    python3 rs_at.py move --ids 1 2 --delta 0.5
    python3 rs_at.py stop --ids 1 2          (emergency stop)
Add --debug before the command to print every frame.
"""
import argparse
import math
import struct
import sys
import time

HOST_ID = 0xFD

T_PING = 0
T_CONTROL = 1
T_FEEDBACK = 2
T_ENABLE = 3
T_STOP = 4
T_READ = 17
T_WRITE = 18

P_RUN_MODE = 0x7005
P_SPD_REF = 0x700A
P_LOC_REF = 0x7016
P_LIMIT_SPD = 0x7017
P_LIMIT_CUR = 0x7018
P_MECH_POS = 0x7019
P_MECH_VEL = 0x701B
P_VBUS = 0x701C

MODE_MIT = 0
MODE_VELOCITY = 2
MODE_POSITION_CSP = 5

POS_RANGE = 4 * math.pi
VEL_RANGE = 33.0
TQ_RANGE = 14.0
KP_RANGE = 500.0        # MIT frame kp scale (RS00)
KD_RANGE = 5.0          # MIT frame kd scale (RS00)
MAX_KP = 20.0           # safety caps for the mit command
MAX_KD = 2.0
MAX_MIT_DELTA = 1.0     # rad
MAX_MISSES = 5          # stop if this many MIT frames in a row get no feedback

MAX_SPEED = 5.0
MAX_SECONDS = 10.0
CURRENT_LIMIT = 3.0
CSP_SPEED_LIMIT = 1.0
MOVE_SPEED = 0.5
MAX_DELTA = 3.2


def ext(ctype, data2, target):
    return ((ctype & 0x1F) << 24) | ((data2 & 0xFFFF) << 8) | (target & 0xFF)


def at_frame(ext_id, data):
    data = bytes(data)
    if len(data) > 8:
        raise ValueError("CAN data is at most 8 bytes")
    id_field = ((ext_id << 3) | 0x04) & 0xFFFFFFFF
    return b"AT" + struct.pack(">I", id_field) + bytes([len(data)]) + data + b"\r\n"


def u2f(raw, lo, hi):
    return lo + (raw / 65535.0) * (hi - lo)


def decode_feedback(ext_id, data):
    if len(data) < 8:
        return None
    return {
        "motor": (ext_id >> 8) & 0xFF,
        "fault": (ext_id >> 16) & 0x3F,
        "mode": (ext_id >> 22) & 0x03,
        "pos": u2f(int.from_bytes(data[0:2], "big"), -POS_RANGE, POS_RANGE),
        "vel": u2f(int.from_bytes(data[2:4], "big"), -VEL_RANGE, VEL_RANGE),
        "tq": u2f(int.from_bytes(data[4:6], "big"), -TQ_RANGE, TQ_RANGE),
        "temp": int.from_bytes(data[6:8], "big") / 10.0,
    }


def show(fb):
    text = "id %d: pos %+.3f rad  vel %+.2f rad/s  torque %+.2f Nm  temp %.1f C" % (
        fb["motor"], fb["pos"], fb["vel"], fb["tq"], fb["temp"])
    if fb["fault"]:
        text += "  FAULT 0x%02x" % fb["fault"]
    return text


class AtBus:
    def __init__(self, port, baud=921600, debug=False):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0.02)
        self.buf = bytearray()
        self.debug = debug

    def close(self):
        self.ser.close()

    def flush(self):
        self.ser.reset_input_buffer()
        self.buf.clear()

    def send(self, ext_id, data=bytes(8)):
        frame = at_frame(ext_id, data)
        if self.debug:
            print("TX", frame.hex(" "))
        self.ser.write(frame)

    def poll(self):
        chunk = self.ser.read(4096)
        if chunk:
            self.buf += chunk
        out = []
        while True:
            i = self.buf.find(b"AT")
            if i == -1:
                del self.buf[:-1]
                break
            if i > 0:
                del self.buf[:i]
            if len(self.buf) < 7:
                break
            dlc = self.buf[6]
            if dlc > 8:
                del self.buf[:2]
                continue
            need = 7 + dlc + 2
            if len(self.buf) < need:
                break
            if bytes(self.buf[need - 2:need]) != b"\r\n":
                del self.buf[:2]
                continue
            id_field = struct.unpack(">I", bytes(self.buf[2:6]))[0]
            data = bytes(self.buf[7:7 + dlc])
            del self.buf[:need]
            if self.debug:
                print("RX", hex(id_field >> 3), data.hex(" "))
            out.append((id_field >> 3, data))
        return out

    def wait(self, match, timeout=0.5):
        end = time.time() + timeout
        while time.time() < end:
            for e, d in self.poll():
                if match(e, d):
                    return e, d
        return None


def send_cmd(bus, ctype, motor, data=bytes(8)):
    bus.send(ext(ctype, HOST_ID, motor), data)


def is_feedback(motor):
    return lambda e, d: ((e >> 24) & 0x1F) == T_FEEDBACK and ((e >> 8) & 0xFF) == motor


def get_fb(reply):
    if reply is None:
        return None
    return decode_feedback(*reply)


def read_param(bus, motor, index, fmt="<f"):
    key = struct.pack("<H", index)
    bus.send(ext(T_READ, HOST_ID, motor), key + bytes(6))
    r = bus.wait(lambda e, d: ((e >> 24) & 0x1F) == T_READ and d[:2] == key
                 and motor in ((e >> 8) & 0xFF, e & 0xFF))
    if r is None or len(r[1]) < 8:
        return None
    return struct.unpack_from(fmt, r[1], 4)[0]


def write_param(bus, motor, index, value, kind):
    if kind == "u8":
        payload = struct.pack("<B", value) + bytes(3)
    else:
        payload = struct.pack("<f", value)
    bus.send(ext(T_WRITE, HOST_ID, motor), struct.pack("<H", index) + bytes(2) + payload)
    return bus.wait(is_feedback(motor), 0.3)


def stop(bus, motor):
    send_cmd(bus, T_STOP, motor)


def shutdown(bus, ids):
    for m in ids:
        for _ in range(2):
            try:
                stop(bus, m)
            except Exception as exc:
                print("stop failed for motor", m, exc)
            time.sleep(0.02)
    print("motors stopped")


def prepare(bus, motor, mode, presets):
    stop(bus, motor)
    time.sleep(0.1)
    bus.flush()
    write_param(bus, motor, P_RUN_MODE, mode, "u8")
    for index, value in presets:
        write_param(bus, motor, index, value, "f")
    send_cmd(bus, T_ENABLE, motor)
    fb = get_fb(bus.wait(is_feedback(motor), 0.5))
    if fb is None:
        raise RuntimeError("no reply from motor %d after enable (power, ID, CAN wiring?)" % motor)
    if fb["fault"]:
        raise RuntimeError("motor %d reports fault 0x%02x" % (motor, fb["fault"]))
    print(show(fb))
    return fb


def confirm(text):
    print(text)
    if input("Shafts free and clear of cables? Type yes to go: ").strip().lower() != "yes":
        sys.exit("cancelled")


def cmd_scan(bus, max_id):
    found = []
    for m in range(1, max_id + 1):
        bus.flush()
        send_cmd(bus, T_PING, m)
        r = bus.wait(lambda e, d, m=m: ((e >> 8) & 0xFF) == m, 0.15)
        if r:
            print("motor %d answered (frame data %s)" % (m, r[1].hex(" ")))
            found.append(m)
    if not found:
        print("no motor answered. Check: battery on, CAN_H/CAN_L/GND, 1 Mbps, run again with --debug")
    return found


def cmd_status(bus, ids):
    for m in ids:
        vbus = read_param(bus, m, P_VBUS)
        pos = read_param(bus, m, P_MECH_POS)
        vel = read_param(bus, m, P_MECH_VEL)
        if vbus is None and pos is None:
            print("motor %d: no reply" % m)
            continue
        print("motor %d: vbus %s V  position %s rad  velocity %s rad/s" % (
            m,
            "?" if vbus is None else "%.1f" % vbus,
            "?" if pos is None else "%+.3f" % pos,
            "?" if vel is None else "%+.2f" % vel))


def to_u16(value, lo, hi):
    """Scale value in [lo, hi] to 0..65535 (clamped), same as KScale normalize_value."""
    value = min(max(value, lo), hi)
    return int((value - lo) * 65535.0 / (hi - lo))


def mit_frame(bus, motor, pos, vel, kp, kd, torque):
    """Send one MIT operation-control frame (type 1), same layout as KScale's ControlCommand.
    torque goes in the CAN id data area, the rest in the 8 data bytes (big endian u16 each)."""
    data = (to_u16(pos, -POS_RANGE, POS_RANGE).to_bytes(2, "big")
            + to_u16(vel, -VEL_RANGE, VEL_RANGE).to_bytes(2, "big")
            + to_u16(kp, 0.0, KP_RANGE).to_bytes(2, "big")
            + to_u16(kd, 0.0, KD_RANGE).to_bytes(2, "big"))
    bus.send(ext(T_CONTROL, to_u16(torque, -TQ_RANGE, TQ_RANGE), motor), data)
    return bus.wait(is_feedback(motor), 0.3)


def cmd_mit(bus, ids, kp, kd, delta, seconds):
    if not 0 <= kp <= MAX_KP or not 0 <= kd <= MAX_KD:
        sys.exit("kp must be 0..%.0f and kd 0..%.1f (safety caps)" % (MAX_KP, MAX_KD))
    if abs(delta) > MAX_MIT_DELTA:
        sys.exit("delta above the safety cap of %.1f rad" % MAX_MIT_DELTA)
    if not 0 < seconds <= MAX_SECONDS:
        sys.exit("seconds must be between 0 and %.0f" % MAX_SECONDS)
    starts = {}
    for m in ids:
        p = read_param(bus, m, P_MECH_POS)
        if p is None:
            sys.exit("cannot read the position of motor %d, run status first" % m)
        starts[m] = p
    confirm("MIT mode (KScale style frame): motors %s hold their position with kp %.1f kd %.2f, "
            "moving %+.2f rad over %.1f s." % (ids, kp, kd, delta, seconds))
    try:
        for m in ids:
            prepare(bus, m, MODE_MIT, [])
        t0 = time.time()
        misses = 0
        while time.time() - t0 < seconds:
            frac = min(1.0, (time.time() - t0) / max(seconds * 0.5, 0.1))
            for m in ids:
                fb = get_fb(mit_frame(bus, m, starts[m] + delta * frac, 0.0, kp, kd, 0.0))
                if fb is None:
                    misses += 1
                    if misses >= MAX_MISSES:
                        raise RuntimeError("no feedback for %d frames in a row, stopping" % misses)
                    continue
                misses = 0
                if fb["fault"]:
                    raise RuntimeError("motor %d fault 0x%02x" % (m, fb["fault"]))
                print(show(fb))
            time.sleep(0.02)
    finally:
        shutdown(bus, ids)


def cmd_spin(bus, ids, speed, seconds):
    if abs(speed) > MAX_SPEED:
        sys.exit("speed above the safety cap of %.1f rad/s" % MAX_SPEED)
    if not 0 < seconds <= MAX_SECONDS:
        sys.exit("seconds must be between 0 and %.0f" % MAX_SECONDS)
    confirm("Motors %s will spin at %.2f rad/s for %.1f s (1 s ramp up)." % (ids, speed, seconds))
    try:
        for m in ids:
            prepare(bus, m, MODE_VELOCITY, [(P_LIMIT_CUR, CURRENT_LIMIT), (P_SPD_REF, 0.0)])
        t0 = time.time()
        while time.time() - t0 < seconds:
            cmd = speed * min(1.0, (time.time() - t0) / 1.0)
            for m in ids:
                fb = get_fb(write_param(bus, m, P_SPD_REF, cmd, "f"))
                if fb:
                    if fb["fault"]:
                        raise RuntimeError("motor %d fault 0x%02x" % (m, fb["fault"]))
                    print(show(fb))
            time.sleep(0.05)
    finally:
        for m in ids:
            try:
                write_param(bus, m, P_SPD_REF, 0.0, "f")
            except Exception:
                pass
        shutdown(bus, ids)


def cmd_move(bus, ids, delta):
    if abs(delta) > MAX_DELTA:
        sys.exit("delta above the safety cap of %.1f rad" % MAX_DELTA)
    starts = {}
    for m in ids:
        p = read_param(bus, m, P_MECH_POS)
        if p is None:
            sys.exit("cannot read the position of motor %d, run status first" % m)
        starts[m] = p
    confirm("Motors %s will move %+.2f rad from where they are now, then hold for 1 s." % (ids, delta))
    try:
        for m in ids:
            prepare(bus, m, MODE_POSITION_CSP,
                    [(P_LIMIT_SPD, CSP_SPEED_LIMIT), (P_LOC_REF, starts[m])])
        duration = max(abs(delta) / MOVE_SPEED, 0.1)
        t0 = time.time()
        while time.time() - t0 < duration + 1.0:
            frac = min(1.0, (time.time() - t0) / duration)
            for m in ids:
                fb = get_fb(write_param(bus, m, P_LOC_REF, starts[m] + delta * frac, "f"))
                if fb:
                    if fb["fault"]:
                        raise RuntimeError("motor %d fault 0x%02x" % (m, fb["fault"]))
                    print(show(fb))
            time.sleep(0.05)
    finally:
        shutdown(bus, ids)


def main():
    p = argparse.ArgumentParser(description="RobStride RS00 over the AT-mode USB-CAN module")
    p.add_argument("--port", default="/dev/ttyUSB0", help="serial port, for example COM3 on Windows")
    p.add_argument("--baud", type=int, default=921600)
    p.add_argument("--debug", action="store_true", help="print every frame")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--max-id", type=int, default=10)
    s = sub.add_parser("status")
    s.add_argument("--ids", type=int, nargs="+", default=[1, 2])
    s = sub.add_parser("spin")
    s.add_argument("--ids", type=int, nargs="+", default=[1])
    s.add_argument("--speed", type=float, default=1.0)
    s.add_argument("--seconds", type=float, default=3.0)
    s = sub.add_parser("move")
    s.add_argument("--ids", type=int, nargs="+", default=[1])
    s.add_argument("--delta", type=float, default=0.5)
    s = sub.add_parser("mit", help="KScale style MIT frame: hold position, optional small move")
    s.add_argument("--ids", type=int, nargs="+", default=[1])
    s.add_argument("--kp", type=float, default=5.0)
    s.add_argument("--kd", type=float, default=0.5)
    s.add_argument("--delta", type=float, default=0.0)
    s.add_argument("--seconds", type=float, default=3.0)
    s = sub.add_parser("stop")
    s.add_argument("--ids", type=int, nargs="+", default=[1, 2])
    a = p.parse_args()

    bus = AtBus(a.port, a.baud, a.debug)
    try:
        if a.cmd == "scan":
            cmd_scan(bus, a.max_id)
        elif a.cmd == "status":
            cmd_status(bus, a.ids)
        elif a.cmd == "spin":
            cmd_spin(bus, a.ids, a.speed, a.seconds)
        elif a.cmd == "move":
            cmd_move(bus, a.ids, a.delta)
        elif a.cmd == "mit":
            cmd_mit(bus, a.ids, a.kp, a.kd, a.delta, a.seconds)
        elif a.cmd == "stop":
            shutdown(bus, a.ids)
    except KeyboardInterrupt:
        print("interrupted")
    except RuntimeError as exc:
        print("error:", exc)
        sys.exit(1)
    finally:
        bus.close()


if __name__ == "__main__":
    main()
