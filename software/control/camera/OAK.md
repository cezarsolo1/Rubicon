# OAK-D Lite camera

Luxonis OAK-D Lite on USB to the Jetson: a colour camera in the middle and two
black-and-white cameras either side that measure depth (stereo), 0.3 to ~4 m.

## Live view in a browser

`oak_depth_stream.py` serves a page with the live colour video, the live depth map
(red = near, blue = far, black = no reading), a cross in the middle and the live
distance at the cross. Any phone or computer on the same network can open it.

```bash
cd /mnt/ssd/oak
/mnt/ssd/oak-venv/bin/python oak_depth_stream.py 8090
```

Open `http://<jetson-ip>:8090` (at home: http://192.168.88.199:8090).

- `/` the page, `/stream` the video (MJPEG), `/data` the distance as JSON
  (`{"dist": metres or null, "t": unix time}`), `/snapshot.jpg` one frame.
- `FLIP = True` at the top rotates both views 180 deg (camera mounted upside down).
- If the camera is unplugged or not ready, the script keeps retrying.
- Port 8080 is the phone remote/launcher, so the camera uses 8090.
- It does not start on boot yet.

## Jetson setup (done on 2026-12-18)

Install on the NVMe SSD (`/mnt/ssd`), not the SD card (the SD card is ~85 % full).

```bash
python3 -m venv /mnt/ssd/oak-venv
/mnt/ssd/oak-venv/bin/pip install --no-cache-dir "depthai<3" numpy opencv-python-headless
mkdir -p /mnt/ssd/oak && cp software/control/camera/oak_depth_stream.py /mnt/ssd/oak/
```

USB permission (once, needs sudo), then unplug and replug the camera:

```bash
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | sudo tee /etc/udev/rules.d/80-movidius.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

Without it depthai says `Insufficient permissions to communicate with X_LINK_UNBOOTED
device`. `lsusb` shows the camera as `03e7:2485 Intel Movidius MyriadX` before it boots.

Downloads and caches on the Jetson also live on the SSD: `~/Downloads` and
`~/.cache/{pip,uv,huggingface,torch,whisper}` are links into `/mnt/ssd/jetson-home/`.

## Mount

`hardware/parts/oak_mount/build_oak_mount.py` makes `oak_mount.stl`: a zip-tie mount on top of
the torso servo mount's saddle, camera raised above the servo holder and tilted 20 deg
up. Two ties go round the saddle's bridge, one tie each side of the camera between the
lenses. `oak_mount_A1mini_PLA.3mf` is the ready Bambu Studio project (A1 mini, PLA).

## Next

3D mapping: RTAB-Map (quick start) or NVIDIA Isaac ROS cuVSLAM + nvblox + Nav2 (the
production route on Jetson; Docker images ~20-30 GB, keep them on the SSD).
