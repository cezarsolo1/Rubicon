# Motors and CAN

12 × RobStride RS00, CAN IDs 1–12, 1 Mbit/s, extended (29-bit) frames.

## Files

- `rs_at.py`: frame code (ping, parameter read/write, enable, MIT frame, stop) and a
  small CLI for RobStride's own USB-CAN module (serial, "AT" framing, `/dev/ttyUSB0`).
- `rs_can_watch.py`: read-only live view over SocketCAN (`can0`, `can1`, ...). Only sends
  parameter reads, so the motors stay disabled. Standard library only.
- `rs_dog_motors.json`: motor map. Which IDs form each leg, the sign of each joint and its
  encoder "home" angle (leg straight down). `joint angle = sign * (encoder - home)`.

## Motor map

| Leg | Hip (roll) | Thigh | Knee |
|---|---|---|---|
| FR | 1 | 2 | 3 |
| FL | 4 | 5 | 6 |
| RL | 7 | 8 | 9 |
| RR | 10 | 11 | 12 |

Thigh and knee signs are +1 on the right legs and −1 on the left (mirrored mounting); hip
roll is −1 at the front and +1 at the rear. Signs and homes come from a motors-off hand
test (legs moved by hand while recording).

## Adapters

| Adapter | Linux device | One request/reply | 12 motors, read + command |
|---|---|---|---|
| 5-channel USB-C gs_usb / candleLight | `can0` … `can4` | ≈ 0.55 ms | ≈ 13 ms on one bus, ≈ 3.3 ms with one leg per channel |
| RobStride USB-CAN (serial AT) | `/dev/ttyUSB0` | ≈ 3.2 ms | ≈ 77 ms: too slow for 50 Hz, use for checks only |

Bring the SocketCAN channels up after every boot or replug:

```sh
for i in 0 1 2 3 4; do sudo ip link set can$i up type can bitrate 1000000; done
python3 software/control/motors/rs_can_watch.py --scan
```

Linux numbers the channels in the order they appear, which can change after a replug. The
deploy scripts find each leg by its motor IDs, so the `bus` entries in the motor map are
only a first guess.

The current wiring goes through a hub, so all 12 motors share one channel. That works (one
50 Hz step ≈ 13 ms of the 20 ms budget), but a fault anywhere on the shared bus takes down
all four legs, and there is no headroom for 100 Hz.

## Troubleshooting

- **Nothing answers, every channel `ERROR-PASSIVE`, `send()` fails with "No buffer space
  available":** no device acknowledges the frames. Unacknowledged frames fill the 10-frame
  transmit queue. Causes seen so far: CAN_H and CAN_L swapped (harmless to the hardware, it
  just doesn't communicate), motor supply off, loose connector.
- `ip -details -statistics link show can1` shows the controller state and error counters;
  `candump -t a any` shows all traffic.
- Every motor needs a unique ID. Set it with only that motor connected.
- Two programs cannot share the serial adapter. Read and command from one process.

## Supply

Each motor reports its supply voltage (`P_VBUS`, 0x701C); there is no current or charge
reading. On the 10S pack: ≈ 40 V when nearly full (42 V full). Earlier tests ran at
24 V (bench supply) and ≈ 31 V.
