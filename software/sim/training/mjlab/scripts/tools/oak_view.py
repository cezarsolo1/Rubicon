"""Live view of the OAK-D Lite: colour image and stereo depth side by side.

Depth is coloured from near (red) to far (blue), black = no depth. The
distance at the centre of the image (the cross) is shown on screen, so it can
be checked against a tape measure. Keys (in the window): s = save a snapshot
(PNG + raw depth .npy), q = quit.

Needs depthai 2.x and OpenCV (kept out of the mjlab env):
  uv venv oak/.venv --python 3.12
  uv pip install --python oak/.venv/bin/python depthai==2.28.0.0 opencv-python
  oak/.venv/bin/python scripts/tools/oak_view.py
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import depthai as dai
import numpy as np


def build_pipeline(extended: bool) -> dai.Pipeline:
  pipeline = dai.Pipeline()
  rgb = pipeline.create(dai.node.ColorCamera)
  rgb.setBoardSocket(dai.CameraBoardSocket.CAM_A)
  rgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
  rgb.setPreviewSize(640, 360)
  rgb.setInterleaved(False)
  rgb.setFps(15)

  left = pipeline.create(dai.node.MonoCamera)
  right = pipeline.create(dai.node.MonoCamera)
  for cam, socket in (
    (left, dai.CameraBoardSocket.CAM_B),
    (right, dai.CameraBoardSocket.CAM_C),
  ):
    cam.setBoardSocket(socket)
    cam.setResolution(dai.MonoCameraProperties.SensorResolution.THE_480_P)
    cam.setFps(15)

  stereo = pipeline.create(dai.node.StereoDepth)
  stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_DENSITY)
  stereo.setLeftRightCheck(True)
  # Extended disparity lets it measure closer (useful on a small robot).
  stereo.setExtendedDisparity(extended)
  left.out.link(stereo.left)
  right.out.link(stereo.right)

  for name, out in (("rgb", rgb.preview), ("depth", stereo.depth)):
    xout = pipeline.create(dai.node.XLinkOut)
    xout.setStreamName(name)
    out.link(xout.input)
  return pipeline


def colour_depth(depth_mm: np.ndarray, max_mm: float) -> np.ndarray:
  valid = depth_mm > 0
  scaled = np.clip(depth_mm / max_mm, 0, 1)
  img = cv2.applyColorMap((255 - scaled * 255).astype(np.uint8), cv2.COLORMAP_JET)
  img[~valid] = 0
  return img


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--max-m", type=float, default=2.0, help="depth colour range")
  parser.add_argument("--no-extended", action="store_true")
  parser.add_argument("--out", default="oak_snapshots")
  parser.add_argument(
    "--usb3",
    action="store_true",
    help="allow USB 3 (crashed at start-up on the laptop's cable/port; USB 2 works)",
  )
  args = parser.parse_args()

  out_dir = Path(args.out)
  speed = dai.UsbSpeed.SUPER if args.usb3 else dai.UsbSpeed.HIGH
  with dai.Device(build_pipeline(not args.no_extended), maxUsbSpeed=speed) as device:
    print("connected:", device.getDeviceName(), "USB", device.getUsbSpeed().name)
    q_rgb = device.getOutputQueue("rgb", maxSize=4, blocking=False)
    q_depth = device.getOutputQueue("depth", maxSize=4, blocking=False)
    rgb_img = np.zeros((360, 640, 3), np.uint8)
    depth = np.zeros((480, 640), np.uint16)
    while True:
      if (m := q_rgb.tryGet()) is not None:
        rgb_img = m.getCvFrame()
      if (m := q_depth.tryGet()) is not None:
        depth = m.getFrame()
      h, w = depth.shape
      patch = depth[h // 2 - 10 : h // 2 + 10, w // 2 - 10 : w // 2 + 10]
      good = patch[patch > 0]
      centre = f"{np.median(good) / 10:.1f} cm" if good.size else "no depth"
      d_img = colour_depth(depth.astype(np.float32), args.max_m * 1000)
      d_img = cv2.resize(d_img, (640, 360))
      for img in (rgb_img, d_img):
        cv2.drawMarker(img, (320, 180), (255, 255, 255), cv2.MARKER_CROSS, 20, 2)
      cv2.putText(
        d_img,
        f"centre: {centre}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
      )
      cv2.imshow(
        "OAK-D Lite: colour | depth (q quit, s save)", np.hstack([rgb_img, d_img])
      )
      key = cv2.waitKey(1) & 0xFF
      if key == ord("q"):
        break
      if key == ord("s"):
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%H%M%S")
        cv2.imwrite(str(out_dir / f"oak_{stamp}.png"), np.hstack([rgb_img, d_img]))
        np.save(out_dir / f"oak_{stamp}_depth_mm.npy", depth)
        print("saved", out_dir / f"oak_{stamp}.png")
  cv2.destroyAllWindows()


if __name__ == "__main__":
  main()
