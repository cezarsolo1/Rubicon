"""Live OAK-D Lite view in a web browser: colour image + depth (distance) map.

Run on the Jetson:  /mnt/ssd/oak-venv/bin/python oak_depth_stream.py [PORT]
Open from any computer/phone on the network:  http://<jetson-ip>:PORT  (default 8090)

Depth colours: red = near, blue = far, black = no reading. The number in the
middle is the distance at the crosshair; the bar on the right is the scale.
"""

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import depthai as dai
import numpy as np

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8090
MAX_MM = 4000  # colour scale 0..4 m
FLIP = True  # camera mounted upside down: rotate both views 180 deg
W, H = 640, 400

latest = {"jpg": None, "dist": None, "t": 0.0}
cond = threading.Condition()


def build_pipeline() -> dai.Pipeline:
  p = dai.Pipeline()
  rgb = p.create(dai.node.ColorCamera)
  rgb.setBoardSocket(dai.CameraBoardSocket.CAM_A)
  rgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
  rgb.setPreviewSize(W, H)
  rgb.setPreviewKeepAspectRatio(False)
  rgb.setInterleaved(False)
  rgb.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
  rgb.setFps(15)

  left = p.create(dai.node.MonoCamera)
  right = p.create(dai.node.MonoCamera)
  for cam, sock in ((left, dai.CameraBoardSocket.CAM_B), (right, dai.CameraBoardSocket.CAM_C)):
    cam.setBoardSocket(sock)
    cam.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
    cam.setFps(15)

  stereo = p.create(dai.node.StereoDepth)
  stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_DENSITY)
  stereo.setLeftRightCheck(True)
  stereo.setSubpixel(True)
  stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)  # depth pixels line up with colour
  stereo.setOutputSize(W, H)
  left.out.link(stereo.left)
  right.out.link(stereo.right)

  for name, src in (("rgb", rgb.preview), ("depth", stereo.depth)):
    out = p.create(dai.node.XLinkOut)
    out.setStreamName(name)
    src.link(out.input)
  return p


def colour_depth(depth_mm: np.ndarray) -> np.ndarray:
  d = np.clip(depth_mm, 0, MAX_MM).astype(np.float32) / MAX_MM
  img = cv2.applyColorMap((255 - d * 255).astype(np.uint8), cv2.COLORMAP_JET)
  img[depth_mm == 0] = 0
  return img


def scale_bar(h: int) -> np.ndarray:
  ramp = np.linspace(255, 0, h).astype(np.uint8)[:, None].repeat(40, 1)
  bar = cv2.applyColorMap(ramp, cv2.COLORMAP_JET)
  for m in range(0, MAX_MM // 1000 + 1):
    y = int(m * 1000 / MAX_MM * (h - 1))
    cv2.putText(bar, f"{m}m", (2, max(12, y)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
  return bar


def camera_loop():
  bar = scale_bar(H)
  with dai.Device(build_pipeline()) as dev:
    q_rgb = dev.getOutputQueue("rgb", 4, False)
    q_depth = dev.getOutputQueue("depth", 4, False)
    rgb = None
    while True:
      r = q_rgb.tryGet()
      if r is not None:
        rgb = r.getCvFrame()
        if FLIP:
          rgb = cv2.rotate(rgb, cv2.ROTATE_180)
      dmsg = q_depth.get()
      depth = dmsg.getFrame()
      if FLIP:
        depth = cv2.rotate(depth, cv2.ROTATE_180)
      if rgb is None:
        continue
      vis = colour_depth(depth)
      cy, cx = H // 2, W // 2
      patch = depth[cy - 5:cy + 5, cx - 5:cx + 5]
      valid = patch[patch > 0]
      txt = f"{np.median(valid) / 1000:.2f} m" if valid.size else "--"
      left = rgb.copy()
      for img in (left, vis):
        cv2.drawMarker(img, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 24, 2)
        cv2.putText(img, txt, (cx + 14, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(img, txt, (cx + 14, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
      frame = np.hstack([left, vis, bar])
      ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
      if ok:
        with cond:
          latest["jpg"] = jpg.tobytes()
          latest["dist"] = float(np.median(valid)) / 1000 if valid.size else None
          latest["t"] = time.time()
          cond.notify_all()


PAGE = b"""<!doctype html><html><head><meta name=viewport content="width=device-width">
<title>OAK-D Lite live</title><style>body{margin:0;background:#111;color:#ddd;
font-family:sans-serif;text-align:center}img{max-width:100%}</style></head><body>
<h3>OAK-D Lite: colour | distance (red near, blue far)</h3>
<div style="font-size:64px;font-weight:bold;margin:8px" id=d>--</div>
<div id=s style="color:#888">waiting for camera...</div>
<img src="/stream"><p><a href="/snapshot.jpg" style="color:#8cf">save a picture</a></p>
<script>
async function tick(){try{const r=await fetch('/data');const j=await r.json();
const old=Date.now()/1000-j.t>2;
document.getElementById('d').textContent=j.dist==null?'--':j.dist.toFixed(2)+' m';
document.getElementById('s').textContent=old?'no camera data':'distance at the cross, live';
}catch(e){document.getElementById('s').textContent='server not reachable'}
setTimeout(tick,100)}tick()</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
  def log_message(self, *a):
    pass

  def do_GET(self):
    if self.path == "/":
      self.send_response(200)
      self.send_header("Content-Type", "text/html")
      self.end_headers()
      self.wfile.write(PAGE)
    elif self.path == "/data":
      body = json.dumps({"dist": latest["dist"], "t": latest["t"]}).encode()
      self.send_response(200)
      self.send_header("Content-Type", "application/json")
      self.end_headers()
      self.wfile.write(body)
    elif self.path.startswith("/snapshot"):
      with cond:
        cond.wait_for(lambda: latest["jpg"] is not None, timeout=5)
        jpg = latest["jpg"]
      if jpg is None:
        self.send_error(503, "camera not ready")
        return
      self.send_response(200)
      self.send_header("Content-Type", "image/jpeg")
      self.end_headers()
      self.wfile.write(jpg)
    elif self.path == "/stream":
      self.send_response(200)
      self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
      self.end_headers()
      try:
        while True:
          with cond:
            cond.wait(timeout=2)
            jpg = latest["jpg"]
          if jpg is None:
            continue
          self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
      except (BrokenPipeError, ConnectionResetError):
        pass
    else:
      self.send_error(404)


def main():
  def run_camera():
    while True:
      try:
        camera_loop()
      except Exception as e:  # camera unplugged / not ready: retry
        print("camera:", e, flush=True)
        time.sleep(3)

  threading.Thread(target=run_camera, daemon=True).start()
  print(f"open http://<jetson-ip>:{PORT}", flush=True)
  ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
  main()
