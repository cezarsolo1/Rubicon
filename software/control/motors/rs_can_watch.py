#!/usr/bin/env python3
"""rs_can_watch.py: read-only view of RobStride motors over SocketCAN (can0, can1, ...).

For CAN adapters that Linux sees as network interfaces (gs_usb / candleLight,
e.g. the multi-channel USB-C adapter), instead of the serial AT adapter that
rs_watch.py uses. Only sends read-parameter requests, so the motors stay
disabled and the shafts turn freely by hand. Python standard library only.

Bring the interfaces up first (RobStride default bitrate is 1 Mbit/s):
    for i in 0 1 2 3 4; do sudo ip link set can$i up type can bitrate 1000000; done

    python3 rs_can_watch.py --scan                 find motors on every channel
    python3 rs_can_watch.py --bus can0 --ids 2 3   live view, Ctrl+C to quit
    python3 rs_can_watch.py --bus can0 --ids 2 3 --csv log.csv
Frame layout and parameter numbers are the same as in rs_at.py.
"""
import argparse
import math
import os
import socket
import struct
import time

HOST_ID = 0xFD
T_READ = 17
P_MECH_POS = 0x7019
P_MECH_VEL = 0x701B
P_VBUS = 0x701C
CAN_EFF_FLAG = 0x80000000
CAN_EFF_MASK = 0x1FFFFFFF
FRAME = struct.Struct("=IB3x8s")  # struct can_frame


def ext(ctype, data2, target):
    return ((ctype & 0x1F) << 24) | ((data2 & 0xFFFF) << 8) | (target & 0xFF)


def interfaces():
    """CAN interfaces that are up, e.g. ['can0', 'can1']."""
    out = []
    for name in sorted(os.listdir("/sys/class/net")):
        try:
            kind = open(f"/sys/class/net/{name}/type").read().strip()
            state = open(f"/sys/class/net/{name}/operstate").read().strip()
            flags = int(open(f"/sys/class/net/{name}/flags").read(), 16)
        except OSError:
            continue
        if kind == "280" and (state == "up" or flags & 1):  # ARPHRD_CAN, IFF_UP
            out.append(name)
    return out


class CanBus:
    def __init__(self, name):
        self.name = name
        self.sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        self.sock.bind((name,))
        self.sock.settimeout(0.005)

    def send(self, ext_id, data):
        """False if the frame could not be queued: nothing on this channel acks
        frames (no motor plugged in, or wiring/termination), so they pile up."""
        data = bytes(data).ljust(8, b"\0")
        try:
            self.sock.send(FRAME.pack(ext_id | CAN_EFF_FLAG, 8, data))
            return True
        except OSError:
            return False

    def wait(self, match, timeout=0.02):
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            try:
                raw = self.sock.recv(16)
            except socket.timeout:
                continue
            can_id, dlc, data = FRAME.unpack(raw)
            if not can_id & CAN_EFF_FLAG:
                continue
            e, d = can_id & CAN_EFF_MASK, data[:dlc]
            if match(e, d):
                return e, d
        return None

    def read_param(self, motor, index, timeout=0.02):
        key = struct.pack("<H", index)
        if not self.send(ext(T_READ, HOST_ID, motor), key + bytes(6)):
            return None
        r = self.wait(
            lambda e, d: ((e >> 24) & 0x1F) == T_READ and d[:2] == key
            and motor in ((e >> 8) & 0xFF, e & 0xFF),
            timeout,
        )
        if r is None or len(r[1]) < 8:
            return None
        return struct.unpack_from("<f", r[1], 4)[0]

    def close(self):
        self.sock.close()


def scan(buses, ids):
    found = []
    for bus in buses:
        for m in ids:
            if not bus.send(ext(T_READ, HOST_ID, m), struct.pack("<H", P_MECH_POS)):
                print(f"  {bus.name}: frames not acknowledged, nothing connected? skipped")
                break
            pos = bus.read_param(m, P_MECH_POS, timeout=0.01)
            if pos is not None:
                v = bus.read_param(m, P_VBUS) or float("nan")
                print(f"  {bus.name}: motor id {m:3d}  pos {pos:+.3f} rad  bus {v:.1f} V")
                found.append((bus.name, m))
    return found


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scan", action="store_true", help="look for motors on every channel")
    p.add_argument("--bus", help="interface for the live view, e.g. can0")
    p.add_argument("--ids", type=int, nargs="+", default=[1])
    p.add_argument("--max-id", type=int, default=20, help="highest id tried by --scan")
    p.add_argument("--csv", help="optional file to log t,bus,id,pos,vel,vbus")
    a = p.parse_args()

    up = interfaces()
    if not up:
        raise SystemExit("no CAN interface is up; run the 'sudo ip link set ...' line first")
    if a.scan:
        print(f"scanning ids 1..{a.max_id} on {', '.join(up)} (read-only)")
        buses = [CanBus(n) for n in up]
        found = scan(buses, range(1, a.max_id + 1))
        print(f"found {len(found)} motor(s)" if found else "no motors answered")
        for b in buses:
            b.close()
        return

    bus = CanBus(a.bus or up[0])
    log = open(a.csv, "w") if a.csv else None
    if log:
        log.write("t,bus,id,pos_rad,vel_rad_s,vbus_v\n")
    print(f"{bus.name}, read-only: motors stay disabled. Ctrl+C to quit.")
    head = "".join(f" | id{m} {'pos[rad]':>9} {'pos[deg]':>9} {'vel':>7} {'V':>5}" for m in a.ids)
    print(f"{'t[s]':>7}{head} | {'rate[Hz]':>8}")
    t0 = last = time.time()
    vbus = {m: None for m in a.ids}
    n = 0
    try:
        while True:
            cols = []
            for m in a.ids:
                pos = bus.read_param(m, P_MECH_POS)
                vel = bus.read_param(m, P_MECH_VEL)
                if n % 20 == 0:
                    vbus[m] = bus.read_param(m, P_VBUS)
                if pos is None or vel is None:
                    cols.append(f" | id{m} {'no reply':>32}")
                    continue
                v = vbus[m] if vbus[m] is not None else float("nan")
                cols.append(f" | id{m} {pos:+9.3f} {math.degrees(pos):+9.1f} {vel:+7.2f} {v:5.1f}")
                if log:
                    log.write(f"{time.time() - t0:.4f},{bus.name},{m},{pos:.5f},{vel:.5f},{vbus[m] or ''}\n")
            now = time.time()
            rate = 1.0 / max(now - last, 1e-6)
            last = now
            n += 1
            print(f"{now - t0:7.2f}{''.join(cols)} | {rate:8.1f}")
    except KeyboardInterrupt:
        print("\nstopped (motors were never enabled)")
    finally:
        if log:
            log.close()
        bus.close()


if __name__ == "__main__":
    main()
