"""Phone remote for the deploy scripts: a small web server on the robot.

The phone opens http://<jetson-ip>:8080 on the same Wi-Fi. The page (software/app/web/
index.html) posts to /api/tick about 10 times a second: the joystick speed, a
mode request when a button was pressed, and a client id. Every reply carries the
robot's status, so the same request is command, heartbeat and status poll.

Safety rules here (the control loop adds its own):
  - dead man: no tick from the driving phone for LINK_TIMEOUT s -> speed 0
  - one driver: the first phone to send drives; another phone can only take
    over after the driver has been silent for OWNER_TIMEOUT s
  - E-STOP is accepted from any phone, driver or not
  - speeds are clamped to the same limits as the keyboard (w/s/a/d)

Only the Python standard library is used, so nothing needs installing.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).resolve().parents[2] / "app" / "web" / "index.html"

VX_MIN, VX_MAX = -0.6, 0.8  # m/s, same as the keyboard limits
YAW_MAX = 0.9  # rad/s
LINK_TIMEOUT = 0.3  # s without a tick from the driver -> speed 0
OWNER_TIMEOUT = 1.5  # s before another phone can take over driving
MODES = ("approve", "stand", "walk", "sit", "estop")


def _num(x: object, lo: float, hi: float) -> float:
  try:
    v = float(x)  # type: ignore[arg-type]
  except (TypeError, ValueError):
    return 0.0
  if v != v:  # NaN
    return 0.0
  return min(max(v, lo), hi)


class Remote:
  """Shared state between the web server threads and the control loop."""

  def __init__(self) -> None:
    self._lock = threading.Lock()
    self._owner: str | None = None
    self._last_owner_tick = 0.0
    self._vx = self._yaw = 0.0
    self._mode: str | None = None  # one pending request, taken by the loop
    self._estop = False
    self._status: dict = {"phase": "starting"}

  # --- called by the web server -------------------------------------------
  def tick(self, msg: dict) -> dict:
    now = time.monotonic()
    client = str(msg.get("client", ""))[:64]
    mode = msg.get("mode")
    with self._lock:
      if mode == "estop":
        self._estop = True  # from anyone
      owner_stale = now - self._last_owner_tick > OWNER_TIMEOUT
      if client and (self._owner in (None, client) or owner_stale):
        if self._owner != client:
          self._vx = self._yaw = 0.0
        self._owner = client
        self._last_owner_tick = now
        self._vx = _num(msg.get("vx", 0.0), VX_MIN, VX_MAX)
        self._yaw = _num(msg.get("yaw", 0.0), -YAW_MAX, YAW_MAX)
        if mode in MODES and mode != "estop":
          self._mode = mode
      is_driver = client == self._owner
      status = dict(self._status)
    status["driver"] = is_driver
    return status

  # --- called by the control loop -----------------------------------------
  def command(self) -> tuple[float, float, bool]:
    """(vx, yaw, link ok). Speed is 0 once the driver has gone quiet."""
    with self._lock:
      ok = time.monotonic() - self._last_owner_tick <= LINK_TIMEOUT
      if not ok:
        self._vx = self._yaw = 0.0
      return self._vx, self._yaw, ok

  def take_mode(self) -> str | None:
    with self._lock:
      if self._estop:
        self._estop = False
        self._mode = None
        return "estop"
      mode, self._mode = self._mode, None
      return mode

  def publish(self, status: dict) -> None:
    with self._lock:
      self._status = status


def _handler(remote: Remote) -> type[BaseHTTPRequestHandler]:
  class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:  # keep the terminal clean
      pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
      self.send_response(code)
      self.send_header("Content-Type", ctype)
      self.send_header("Content-Length", str(len(body)))
      self.send_header("Cache-Control", "no-store")
      self.end_headers()
      self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
      if self.path in ("/", "/index.html"):
        self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
      else:
        self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
      if self.path != "/api/tick":
        self._send(404, b"not found", "text/plain")
        return
      try:
        n = min(int(self.headers.get("Content-Length", 0)), 4096)
        msg = json.loads(self.rfile.read(n) or b"{}")
        if not isinstance(msg, dict):
          raise ValueError
      except (ValueError, json.JSONDecodeError):
        self._send(400, b"bad json", "text/plain")
        return
      out = json.dumps(remote.tick(msg)).encode()
      self._send(200, out, "application/json")

  return Handler


def start_server(remote: Remote, port: int, host: str = "0.0.0.0") -> ThreadingHTTPServer:
  server = ThreadingHTTPServer((host, port), _handler(remote))
  server.daemon_threads = True
  threading.Thread(target=server.serve_forever, daemon=True).start()
  return server


def local_ips() -> list[str]:
  import socket  # noqa: PLC0415

  ips = set()
  try:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.connect(("10.255.255.255", 1))  # no packet is sent
    ips.add(s.getsockname()[0])
    s.close()
  except OSError:
    pass
  return sorted(ips) or ["<jetson-ip>"]
