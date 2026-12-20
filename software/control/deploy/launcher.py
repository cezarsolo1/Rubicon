"""Launcher: an always-on web page on the robot to start and stop the robot program.

Runs at boot (systemd, see install_jetson.sh). The phone opens
http://<jetson-ip>:8080, picks a policy and presses START; the launcher runs
deploy_rs_dog_air_walk.py --web on ROBOT_PORT and the page moves there (the
pre-flight checks, then the controls). STOP sends SIGTERM: the robot program
fades the motors out over 3 s and exits, as with q in the terminal.

Also shows whether the CAN channels are up, the robot program's last output
lines, and the logs (logs/*.csv) for download.

  python3 software/control/deploy/launcher.py                 # on the Jetson
  python3 software/control/deploy/launcher.py --sim           # test anywhere: MuJoCo floor, no viewer

Python standard library only.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAGE = ROOT / "software" / "app" / "web" / "launcher.html"
WALK = ROOT / "software" / "control" / "deploy" / "deploy_rs_dog_air_walk.py"
POLICIES = ROOT / "software" / "control" / "policy"
LOGS = ROOT / "logs"
STATE = LOGS / "launcher_state.json"
ROBOT_PORT = 8081
STOP_GRACE = 10.0  # s after SIGTERM before SIGINT (motors limp), then SIGKILL
LOG_NAME = re.compile(r"^[\w.-]+\.csv$")


def policies() -> list[str]:
  return sorted(
    p.parent.name for p in POLICIES.glob("*/rs_dog_policy.onnx")
    if p.with_suffix(".json").exists()
  )


def can_up() -> list[str]:
  net = Path("/sys/class/net")
  if not net.exists():
    return []
  up = []
  for p in sorted(net.iterdir()):
    if p.name.startswith("can"):
      try:
        if int((p / "flags").read_text(), 16) & 1:
          up.append(p.name)
      except (OSError, ValueError):
        pass
  return up


def port_busy(port: int) -> bool:
  with socket.socket() as s:
    s.settimeout(0.2)
    return s.connect_ex(("127.0.0.1", port)) == 0


class Robot:
  """The robot program as a child process, its output kept in a ring buffer."""

  def __init__(self, python: str, sim: bool, launcher_port: int):
    self.python = python
    self.sim = sim
    self.launcher_port = launcher_port
    self.lock = threading.Lock()
    self.proc: subprocess.Popen | None = None
    self.policy = ""
    self.started = 0.0
    self.ready = False  # its web page is up
    self.exit_code: int | None = None
    self.out: collections.deque[str] = collections.deque(maxlen=40)
    self.error = ""
    try:
      self.choice = json.loads(STATE.read_text()).get("policy", "")
    except (OSError, ValueError):
      self.choice = ""
    if self.choice not in policies():
      self.choice = "round1" if "round1" in policies() else (policies() or [""])[0]

  def running(self) -> bool:
    return self.proc is not None and self.proc.poll() is None

  def start(self, policy: str) -> str:
    with self.lock:
      if self.running():
        return "the robot program is already running"
      if policy not in policies():
        return f"unknown policy {policy!r}"
      if port_busy(ROBOT_PORT):
        return (f"port {ROBOT_PORT} is in use: another robot program is running "
                "(started from a terminal?). Stop it first.")
      LOGS.mkdir(exist_ok=True)
      self.choice = policy
      STATE.write_text(json.dumps({"policy": policy}))
      cmd = [
        self.python, "-u", str(WALK), "--web", str(ROBOT_PORT),
        "--policy", str(POLICIES / policy / "rs_dog_policy.onnx"),
        "--log", str(LOGS / f"floor_{policy}.csv"),
      ]
      if self.sim:
        cmd += ["--sim", "--floor", "--no-viewer"]
      env = dict(os.environ, RUBICON_LAUNCHER_PORT=str(self.launcher_port))
      self.out.clear()
      self.out.append("$ " + " ".join(cmd[1:]))
      self.proc = subprocess.Popen(
        cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        start_new_session=True,  # its own process group: signals reach only it
      )
      self.policy, self.started = policy, time.time()
      self.ready, self.exit_code, self.error = False, None, ""
      threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()
      return ""

  def _read(self, proc: subprocess.Popen) -> None:
    assert proc.stdout is not None
    buf = b""
    while True:
      chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(1)
      if not chunk:
        break
      buf += chunk
      # The status line is redrawn with \r: keep only its latest version.
      *lines, buf = re.split(rb"\r\n|\n|\r", buf)
      for raw in lines:
        line = raw.decode(errors="replace").rstrip()
        if not line:
          continue
        if "phone remote: open" in line:
          self.ready = True
        if line.startswith("error:"):
          self.error = line[6:].strip()
        if self.out and re.match(r"^\s*\d+\.\d+s ", line) and re.match(r"^\s*\d+\.\d+s ", self.out[-1]):
          self.out[-1] = line
        else:
          self.out.append(line)
    if buf.strip():
      self.out.append(buf.decode(errors="replace").rstrip())
    self.exit_code = proc.wait()

  def stop(self) -> str:
    with self.lock:
      if not self.running():
        return "the robot program is not running"
      proc = self.proc
    proc.send_signal(signal.SIGTERM)  # fade out over 3 s, then exit

    def escalate() -> None:
      try:
        proc.wait(STOP_GRACE)
      except subprocess.TimeoutExpired:
        proc.send_signal(signal.SIGINT)  # motors limp
        try:
          proc.wait(5.0)
        except subprocess.TimeoutExpired:
          proc.kill()

    threading.Thread(target=escalate, daemon=True).start()
    return ""

  def state(self) -> dict:
    logs = sorted(LOGS.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True) \
      if LOGS.exists() else []
    return {
      "running": self.running(),
      "ready": self.ready and self.running(),
      "policy": self.policy,
      "choice": self.choice,
      "policies": policies(),
      "uptime": round(time.time() - self.started) if self.running() else None,
      "exit_code": self.exit_code,
      "last_error": self.error,
      "can": can_up(),
      "sim": self.sim,
      "robot_port": ROBOT_PORT,
      "output": list(self.out),
      "logs": [
        {"name": p.name, "kb": round(p.stat().st_size / 1024),
         "time": time.strftime("%d %b %H:%M", time.localtime(p.stat().st_mtime))}
        for p in logs[:15]
      ],
    }


def handler(robot: Robot) -> type[BaseHTTPRequestHandler]:
  class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
      pass

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
      self.send_response(code)
      self.send_header("Content-Type", ctype)
      self.send_header("Content-Length", str(len(body)))
      self.send_header("Cache-Control", "no-store")
      for k, v in (extra or {}).items():
        self.send_header(k, v)
      self.end_headers()
      self.wfile.write(body)

    def _json(self, obj: dict, code: int = 200) -> None:
      self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802
      if self.path in ("/", "/index.html"):
        self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
      elif self.path == "/api/state":
        self._json(robot.state())
      elif self.path.startswith("/logs/"):
        name = self.path[len("/logs/"):]
        f = LOGS / name
        if not LOG_NAME.match(name) or not f.is_file():
          self._send(404, b"not found", "text/plain")
          return
        self._send(200, f.read_bytes(), "text/csv",
                   {"Content-Disposition": f'attachment; filename="{name}"'})
      else:
        self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
      try:
        n = min(int(self.headers.get("Content-Length", 0)), 4096)
        msg = json.loads(self.rfile.read(n) or b"{}")
        if not isinstance(msg, dict):
          raise ValueError
      except (ValueError, json.JSONDecodeError):
        self._send(400, b"bad json", "text/plain")
        return
      if self.path == "/api/start":
        err = robot.start(str(msg.get("policy", "")))
      elif self.path == "/api/stop":
        err = robot.stop()
      else:
        self._send(404, b"not found", "text/plain")
        return
      self._json({"error": err, **robot.state()}, 409 if err else 200)

  return Handler


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--port", type=int, default=8080)
  ap.add_argument("--sim", action="store_true", help="start the robot program in the MuJoCo floor sim")
  ap.add_argument("--python", default=sys.executable, help="Python for the robot program")
  args = ap.parse_args()

  robot = Robot(args.python, args.sim, args.port)
  server = ThreadingHTTPServer(("0.0.0.0", args.port), handler(robot))
  server.daemon_threads = True

  def shutdown(*_: object) -> None:
    # Service stopped (e.g. shutdown): let the robot program fade out first.
    if robot.running():
      robot.stop()
      assert robot.proc is not None
      try:
        robot.proc.wait(STOP_GRACE + 6)
      except subprocess.TimeoutExpired:
        pass
    threading.Thread(target=server.shutdown, daemon=True).start()

  signal.signal(signal.SIGTERM, shutdown)
  signal.signal(signal.SIGINT, shutdown)
  print(f"launcher on http://0.0.0.0:{args.port} (robot program on {ROBOT_PORT})"
        + (" [sim]" if args.sim else ""), flush=True)
  server.serve_forever()


if __name__ == "__main__":
  main()
