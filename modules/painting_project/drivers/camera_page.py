"""Live camera page in the browser: colour, depth (red = near, blue = far) and wall distance.

Only on this computer: http://localhost:8090
"""
import json
import struct
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from drivers.camera import NEAR

SHOW_FAR = 1.5     # m, end of the depth colour scale
PAGE = b"""<!doctype html><title>Painting camera</title>
<style>body{background:#111;color:#eee;font:18px sans-serif;text-align:center;margin:16px}
img{width:100%;max-width:1280px}b{font-size:32px}</style>
<div id=t>waiting for the camera...</div><p><img id=i>
<script>
async function go(){
 try{
  const d=await(await fetch('/data')).json(), t=document.getElementById('t');
  t.innerHTML=d.distance===null?'<b>no wall seen</b>':'Servo to wall <b>'+d.distance.toFixed(3)+
   ' m</b> &nbsp; camera to wall '+d.from_camera.toFixed(3)+' m &nbsp; wall angle '+d.angle.toFixed(1)+' deg';
  t.innerHTML+='<br>Roller: <b>'+(d.touching?'TOUCHING '+d.force.toFixed(1)+' N':'in the air')+'</b>';
  const i=document.getElementById('i'); i.onload=i.onerror=()=>setTimeout(go,150); i.src='/image.png?'+d.count;
 }catch(e){document.getElementById('t').textContent='simulation closed';setTimeout(go,1000)}
}
go()</script>"""


def png(a):
    h, w = a.shape[:2]
    rows = np.hstack([np.zeros((h, 1), np.uint8), a.reshape(h, -1)]).tobytes()

    def part(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + part(b"IDAT", zlib.compress(rows, 1)) + part(b"IEND", b""))


def colour(depth):
    t = np.clip((depth - NEAR) / (SHOW_FAR - NEAR), 0, 1)[..., None]
    img = 255 * np.clip(1.5 - np.abs(4 * (1 - t) - np.array([3, 2, 1])), 0, 1)
    img[(depth < NEAR) | (depth > 4)] = 0
    return img.astype(np.uint8)


def serve(camera, touch, port=8090):
    """Start the page in the background. Returns its address, or None if the port is taken."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                kind, body = "text/html", PAGE
            elif path == "/data":
                w = camera.wall
                kind = "application/json"
                body = json.dumps({"count": camera.count, "distance": w and w.distance,
                                   "from_camera": w and w.from_camera, "angle": w and w.angle,
                                   "touching": touch.touching, "force": float(touch.force)}).encode()
            elif path == "/image.png" and camera.picture is not None:
                kind, body = "image/png", png(np.hstack([camera.picture, colour(camera.depth)]))
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError:
        return None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://localhost:{port}"
