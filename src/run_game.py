"""
The simulator as a game, in the browser.

    python3 run.py simulator            opens the game
    python3 run.py simulator --no-open  only starts it and prints the address

This program is the real simulator (sim/simulator.py) with the real driver (lane_detection.py and
controller.py). It runs 25 times a second and sends the place of the car to the page in game/.
The page only draws: the 3D world, the menus and the sounds never change how the car drives.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import mimetypes
import os
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

import cv2
import numpy as np

from controller import Controller, ControllerConfig
from hand_drive import HandDrive
from lane_detection import LaneDetector
from overlay import draw_overlay
from sim.simulator import EffectsConfig, SimConfig, Simulator
from sim.track import Track, TrackConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGES = os.path.join(ROOT, "game")
RECORDS = os.path.join(ROOT, "recordings", "game_records.json")
FPS = 25.0
RACE_S = 60.0

# world -> (track, fixed board style or None). None = the board colour chosen in the garage.
WORLDS = {
    "jade": ("kidney", None),
    "neon": ("serpentine", None),
    "canyon": ("speedway", None),
    "frost": ("grand_prix", None),
    "babel": ("chicane", "mat"),
    "sakura": ("oval", "pink"),
}
STYLES = {"White": "paper", "Pink": "pink", "Black": "mat"}
DEFAULTS = {"board": "White", "delay": 120, "noise": 4, "blur": True, "real": True, "save": True, "level": "normal"}


def track_info(world: str) -> dict:
    """The middle line of a world's track, for drawing it on the page."""
    name, style = WORLDS[world]
    t = Track(TrackConfig(name=name, style=style or "paper"))
    mean = t.center.mean(0)
    step = max(1, len(t.center) // 90)
    return {"points": np.round(t.center[::step] - mean, 4).tolist(), "mean": mean.tolist(),
            "length": round(float(t.length), 2)}


def clean_settings(s: dict | None) -> dict:
    out = dict(DEFAULTS)
    for k, v in (s or {}).items():
        if k in ("delay", "noise"):
            out[k] = float(min(max(float(v), 0), 300 if k == "delay" else 20))
        elif k in ("blur", "real", "save"):
            out[k] = bool(v)
        elif k == "level" and v in ("easy", "normal", "hard"):
            out[k] = v
        elif k == "board" and v in STYLES:
            out[k] = v
    return out


class Game:
    """One race at a time. The loop thread owns the simulator; the page sends commands."""

    def __init__(self, race_s: float = RACE_S, records: str = RECORDS, out: str | None = None):
        self.race_s, self.records_file = race_s, records
        self.out = out or os.path.join(ROOT, "recordings")
        self.lock = threading.RLock()
        self.news = threading.Condition()
        self.seq = 0
        self.phase = "idle"                    # idle -> ready -> countdown -> race -> finish
        self.state: dict = {"phase": "idle", "seq": 0}
        self.picture = b""
        self.keys: set[str] = set()
        self.manual = self.paused = False
        self.count = 0.0
        self.sim: Simulator | None = None
        self.result: dict | None = None
        self.files: dict = {}
        self.running = True
        self.records = self._load_records()

    # ------------------------------------------------------------------ records
    def _load_records(self) -> dict:
        try:
            with open(self.records_file) as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_result(self) -> None:
        old = self.records.get(self.world, {})
        best = self.result["best"]
        if best and (not old.get("best") or best < old["best"]):
            old["best"] = best
        old["laps"] = max(old.get("laps", 0), self.result["laps"])
        self.records[self.world] = old
        self.records["last"] = self.result
        os.makedirs(os.path.dirname(self.records_file), exist_ok=True)
        with open(self.records_file, "w") as f:
            json.dump(self.records, f, indent=1)

    # ------------------------------------------------------------------ commands from the page
    def load(self, world: str, manual: bool = False, settings: dict | None = None) -> dict:
        if world not in WORLDS:
            raise ValueError("unknown world")
        with self.lock:
            self._close_files()
            name, style = WORLDS[world]
            s = self.settings = clean_settings(settings)
            cfg = SimConfig(fps=FPS)
            cfg.track = TrackConfig(name=name, style=style or STYLES[s["board"]])
            cfg.effects = EffectsConfig(delay_ms=s["delay"], noise=s["noise"], blur=s["blur"], camera_look=s["real"])
            if s["real"]:                      # the small faults we measured on the real car
                cfg.car.throttle_deadzone, cfg.car.steer_trim_deg, cfg.car.steer_levels = 12.0, 1.5, 128
            self.world, self.sim = world, Simulator(cfg)
            self.detector = LaneDetector()
            self.hand = HandDrive(self.sim, s["level"])
            self.mean = self.sim.track.center.mean(0)
            self._reset(manual)
            self._observe()
            self._publish()
            return self.state

    def _reset(self, manual: bool) -> None:
        self.manual, self.paused, self.result = manual, False, None
        self.helped = manual                   # True when a person drove any part of the race
        self.frame = self.sim.reset()
        self._who_drives()
        self.detector.reset()
        self.controller = Controller(ControllerConfig(latency_s=self.sim.cfg.effects.delay_ms / 1000))
        self.wheel, self.speed = 50.0, 0.0
        self.set_keys([])
        self.phase = "ready"
        self.coast = 0.0

    def _who_drives(self) -> None:
        """Keys: the car moves with hand_drive.py, without the delay of the WiFi. Program: the toy-car model."""
        sim = self.sim
        sim.cfg.respawn_after_offroad = not self.manual
        sim.car.__dict__.pop("step", None)
        n = 0 if self.manual else round(sim.cfg.effects.delay_ms / 1000 * FPS)
        sim.cmd_queue = collections.deque([(50.0, 0.0)] * n)
        if self.manual:
            self.hand.start()
            sim.car.step = self.hand.step

    def go(self) -> None:
        with self.lock:
            if self.sim is not None and self.phase in ("ready", "finish"):
                if self.phase == "finish":
                    self._reset(self.manual)
                self.phase, self.count = "countdown", 3.0
                if self.settings["save"]:
                    self._open_files()

    def restart(self) -> None:
        with self.lock:
            if self.sim is not None:
                self._close_files()
                self._reset(self.manual)
                self.go()

    def pause(self, on: bool | None = None) -> None:
        with self.lock:
            if self.phase in ("race", "countdown"):
                self.paused = (not self.paused) if on is None else bool(on)
                self._publish()

    def set_manual(self, on: bool) -> None:
        with self.lock:
            if self.sim is not None:
                self.manual = bool(on)
                self.helped = self.helped or self.manual
                self._who_drives()
                self.set_keys([])
                self.detector.reset()

    def set_keys(self, keys) -> None:
        with self.lock:
            self.keys = {k for k in keys if k in ("w", "a", "s", "d", "x")}
            if self.sim is not None:
                self.hand.keys = set(self.keys)

    def leave(self) -> None:
        with self.lock:
            self._close_files()
            self.phase, self.sim = "idle", None
            self._publish()

    # ------------------------------------------------------------------ files of a race
    def _open_files(self) -> None:
        self.folder = os.path.join(self.out, f"game_{self.world}_{time.strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(self.folder, exist_ok=True)
        h, w = self.frame.shape[:2]
        code = cv2.VideoWriter_fourcc(*"mp4v")
        f = open(os.path.join(self.folder, "commands.csv"), "w", newline="")
        log = csv.writer(f)
        log.writerow(["time", "frame", "wheel", "speed"])
        self.files = {"original": cv2.VideoWriter(os.path.join(self.folder, "original.mp4"), code, FPS, (w, h)),
                      "overlay": cv2.VideoWriter(os.path.join(self.folder, "overlay.mp4"), code, FPS, (w, h)),
                      "csv": f, "log": log}

    def _close_files(self) -> None:
        for name in ("original", "overlay"):
            if name in self.files:
                self.files[name].release()
        if "csv" in self.files:
            self.files["csv"].close()
        self.files = {}

    # ------------------------------------------------------------------ one step of 1/25 s
    def _observe(self) -> None:
        """Look at the camera picture and decide, exactly like the program that drives the real car."""
        lane = self.detector.detect(self.frame)
        wheel, speed, info = self.controller.update(lane)
        if self.manual:
            wheel, speed = self.hand.wheel, self.hand.speed
        self.wheel, self.speed, self.lane = float(wheel), float(speed), lane
        self.view = draw_overlay(self.frame, lane, wheel, speed, info)
        small = cv2.resize(self.view[int(self.view.shape[0] * 0.38):], (544, 190), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 72])
        self.picture = buf.tobytes() if ok else b""

    def _line_on_floor(self) -> list:
        """The detected middle line as points on the floor (track metres), for the car-eye view."""
        lane, sim = self.lane, self.sim
        if lane.path is None or len(lane.path) < 2:
            return []
        W, H = lane.work_size
        pts = np.asarray(lane.path, float)
        pts = pts[:: max(1, len(pts) // 24)]
        fw, rt = sim.camera.cfg.to_ground_from(pts[:, 0], pts[:, 1], W, H)
        fw, rt = np.asarray(fw, float), np.asarray(rt, float)
        ok = np.isfinite(fw) & np.isfinite(rt) & (fw > 0) & (fw < 2.5) & (abs(rt) < 2.5)
        fw, rt = fw[ok] + sim.cfg.camera_forward_m, rt[ok]
        cs, sn = math.cos(sim.car.yaw), math.sin(sim.car.yaw)
        x = sim.car.x + fw * cs - rt * sn - self.mean[0]
        y = sim.car.y + fw * sn + rt * cs - self.mean[1]
        return np.round(np.stack([x, y], 1), 3).tolist()

    def step(self) -> None:
        with self.lock:
            if self.sim is None or self.paused or self.phase in ("idle", "ready"):
                return
            if self.phase == "countdown":
                self.count -= 1 / FPS
                if self.count <= 0:
                    self.phase = "race"
                self._publish()
                return
            wheel, speed = self.wheel, self.speed
            if self.phase == "finish":
                wheel, speed = 50.0, 0.0
                self.hand.keys = {"s"} if self.hand.v > 0.02 else set()
                self.coast += 1 / FPS
                if self.coast > 1.5:
                    return
            if self.files and self.phase == "race":
                self.files["original"].write(self.frame)
                self.files["overlay"].write(self.view)
                i = self.sim.info
                self.files["log"].writerow([f"{i.time:.3f}", i.frame, f"{wheel:.1f}", f"{speed:.1f}"])
            self.frame, info = self.sim.step(wheel, speed)
            if self.manual and abs(info.lateral) > 0.34:           # far out in the fields: back on the road
                self.sim._respawn()
                self.hand.start()
            self._observe()
            if self.phase == "race" and info.time >= self.race_s - 1e-6:
                self._finish()
            self._publish()

    def _finish(self) -> None:
        i = self.sim.info
        self._close_files()
        saved = os.path.relpath(self.folder, ROOT) if self.settings["save"] else ""
        self.result = {"world": self.world, "manual": self.helped, "laps": i.lap, "off": i.offroad_count,
                       "times": [round(t, 2) for t in i.lap_times], "best": i.best_lap and round(i.best_lap, 2),
                       "speed": round((i.lap + i.progress) * self.sim.track.length / i.time, 2), "saved": saved}
        self.phase = "finish"
        self._save_result()

    def _publish(self) -> None:
        self.seq += 1
        s: dict = {"phase": self.phase, "seq": self.seq, "len": self.race_s}
        if self.sim is not None:
            i, car = self.sim.info, self.sim.car
            s |= {"world": self.world, "x": round(car.x - float(self.mean[0]), 4),
                  "y": round(car.y - float(self.mean[1]), 4), "yaw": round(car.yaw, 4), "v": round(car.v, 3),
                  "wheel": round(self.wheel, 1), "speed": round(self.speed, 1), "t": round(i.time, 2),
                  "lap": i.lap, "lap_t": round(i.lap_time, 2), "times": [round(t, 2) for t in i.lap_times],
                  "off": i.offroad_count, "out": bool(i.offroad), "pos": round(i.progress, 4),
                  "side": round(float(i.lateral), 4), "manual": self.manual, "paused": self.paused,
                  "count": math.ceil(max(0.0, self.count)), "line": self._line_on_floor(), "result": self.result}
        with self.news:
            self.state = s
            self.news.notify_all()

    def loop(self) -> None:
        due = time.perf_counter()
        while self.running:
            self.step()
            due += 1 / FPS
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            elif wait < -0.5:                                       # the computer was asleep or busy
                due = time.perf_counter()

    def wait_state(self, seen: int, timeout: float = 1.0) -> dict:
        with self.news:
            if self.state["seq"] == seen:
                self.news.wait(timeout)
            return self.state


# --------------------------------------------------------------------------------- web server
def make_handler(game: Game):
    tracks: dict = {}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send(self, data: bytes, kind: str, cache: bool = False, code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "max-age=600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, value, code: int = 200):
            self._send(json.dumps(value).encode(), "application/json", code=code)

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            try:
                if path == "/api/worlds":
                    if not tracks:
                        tracks.update({w: track_info(w) for w in WORLDS})
                    self._json({"worlds": tracks, "records": game.records, "defaults": DEFAULTS})
                elif path == "/api/state":
                    self._json(game.state)
                elif path == "/api/stream":
                    self._stream()
                elif path == "/api/camera.jpg":
                    self._send(game.picture, "image/jpeg")
                else:
                    self._file(path)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            seen = -1
            while game.running:
                s = game.wait_state(seen)
                text = ": still here\n\n" if s["seq"] == seen else f"data: {json.dumps(s)}\n\n"
                seen = s["seq"]
                self.wfile.write(text.encode())
                self.wfile.flush()

        def _file(self, path: str):
            full = os.path.realpath(os.path.join(PAGES, (path.lstrip("/") or "index.html")))
            inside = full.startswith(os.path.realpath(PAGES) + os.sep)
            if not inside or not os.path.isfile(full):
                self._send(b"not found", "text/plain", code=404)
                return
            kind = {".js": "text/javascript", ".glb": "model/gltf-binary", ".woff2": "font/woff2",
                    ".wasm": "application/wasm"}.get(os.path.splitext(full)[1]) \
                or mimetypes.guess_type(full)[0] or "application/octet-stream"
            with open(full, "rb") as f:
                data = f.read()
            part = self.headers.get("Range", "")
            if part.startswith("bytes=") and "," not in part:      # Safari asks for videos in parts
                a, _, b = part[6:].partition("-")
                start = int(a) if a else max(0, len(data) - int(b or 0))
                end = min(int(b), len(data) - 1) if a and b else len(data) - 1
                if start >= len(data):
                    self._send(b"", "text/plain", code=416)
                    return
                self.send_response(206)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(end - start + 1))
                self.end_headers()
                self.wfile.write(data[start:end + 1])
                return
            self._send(data, kind, cache=not full.endswith((".html", ".js", ".css")))

        def do_POST(self):
            try:
                n = min(int(self.headers.get("Content-Length") or 0), 20000)
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("bad request")
                what = urlparse(self.path).path
                if what == "/api/load":
                    game.load(str(body.get("world")), bool(body.get("manual")), body.get("settings"))
                elif what == "/api/go":
                    game.go()
                elif what == "/api/restart":
                    game.restart()
                elif what == "/api/pause":
                    game.pause(body.get("on"))
                elif what == "/api/manual":
                    game.set_manual(bool(body.get("on")))
                elif what == "/api/keys":
                    game.set_keys(body.get("keys") or [])
                elif what == "/api/leave":
                    game.leave()
                else:
                    self._json({"error": "unknown"}, 404)
                    return
                self._json(game.state)
            except (ValueError, TypeError) as e:
                self._json({"error": str(e)}, 400)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def serve(game: Game, port: int) -> ThreadingHTTPServer:
    """Start the server on this computer only. Tries the next ports when one is taken."""
    for p in range(port, port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", p), make_handler(game))
        except OSError:
            continue
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server
    sys.exit("No free port found.")


def main() -> None:
    ap = argparse.ArgumentParser(description="The simulator as a game, in the browser")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--seconds", type=float, default=RACE_S, help="race length")
    ap.add_argument("--no-open", action="store_true", help="do not open the browser")
    args = ap.parse_args()
    game = Game(race_s=args.seconds)
    server = serve(game, args.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"The game is open at {url}\nKeep this window open while you play. Press Ctrl+C to stop.")
    if not args.no_open:
        webbrowser.open(url)
    try:
        game.loop()
    except KeyboardInterrupt:
        print("\nBye.")
    finally:
        game.running = False
        game.leave()


if __name__ == "__main__":
    main()
