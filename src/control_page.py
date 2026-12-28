"""
The control window of the race program.

run_car.py drives; this file is everything around it: the race state, the settings (kept in
settings.json, so they are still there next time), the small web server and the window itself.
The same page works on the phone (same WiFi as the car).
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "page.html")
SETTINGS = os.path.join(ROOT, "settings.json")
RUNS = os.path.join(ROOT, "recordings")

TRACKS = ("white", "pink", "black")
TOP = 130                                 # highest speed on the sliders (95 cm/s)
SPEEDS = {"white": (40, 40), "pink": (40, 34), "black": (28, 22)}       # first values: (straights, corners)


def limit(value, low: float, high: float) -> float:
    return float(max(low, min(high, float(value))))


# how the car drives: by the camera only / it draws a map in the first lap and uses it / also chooses the speed
MODES = ("camera", "map", "auto")


class Race:
    """Shared by the driving loop and the page: state, settings, newest picture."""

    def __init__(self, track=None, max_speed=None, min_speed=None, seconds=None):
        self.lock = threading.Lock()
        self.state = "READY"            # READY / RUNNING / STOPPED / ENDED
        self.reason = "Place the car on the dashed line and press START"
        self.connected = False
        self.link = "Looking for the car ..."
        self.t_start = self.t_end = 0.0
        self.jpeg, self.picture_no, self.status, self.quit = None, 0, {}, False
        self.window_seen = self.window_closed = 0.0
        self.version = 0                # counts every change, so the page never shows an old answer
        # settings: from the last time, then what was given on the command line
        saved = {}
        try:
            with open(SETTINGS) as f:
                saved = json.load(f)
        except (OSError, ValueError):
            pass
        self.mode = saved.get("mode") if saved.get("mode") in MODES else "camera"
        self.laps, self.lap_times, self.lap_start = 0, [], 0.0      # finished laps of this race
        self.warmup = saved.get("warmup") is True                   # first a lap for drawing the map, then the race clock
        self.inside = saved.get("inside") is True                   # stay inside the solid lines, even if it is slower
        self.warming, self.laps_before = False, 0.0                 # now in that lap; laps driven when the race began
        self.map = None                 # the track the car has drawn in this race, for the page
        self.speeds = {t: list(SPEEDS[t]) for t in TRACKS}
        for t, v in (saved.get("speeds") or {}).items():
            if t in self.speeds and len(v) == 2:
                self.speeds[t] = [limit(v[0], 8, TOP), limit(v[1], 8, TOP)]
        self.track = track or (saved.get("track") if saved.get("track") in TRACKS else "white")
        self.seconds = limit(seconds or saved.get("seconds") or 60, 5, 600)
        if max_speed is not None:
            self.speeds[self.track][0] = limit(max_speed, 8, TOP)
        if min_speed is not None:
            self.speeds[self.track][1] = limit(min_speed, 8, TOP)
        self.speeds[self.track][1] = min(self.speeds[self.track])

    # every track colour keeps its own speeds
    @property
    def max_speed(self) -> float:
        return self.speeds[self.track][0]

    @property
    def min_speed(self) -> float:
        return self.speeds[self.track][1]

    def start(self) -> None:
        with self.lock:
            if self.state != "RUNNING" and self.connected:
                self.state, self.reason, self.t_start = "RUNNING", "Driving", time.time()
                self.laps, self.lap_times, self.lap_start, self.map = 0, [], 0.0, None
                self.warming, self.laps_before = self.warmup and self.mode != "camera", 0.0
                if self.warming:
                    self.reason = "Warm-up lap: does not count"
                elif self.mode != "camera":
                    self.reason = "Lap 1: drawing the track"

    def begin(self, now: float, driven: float) -> None:
        """The warm-up lap is over: from here on the race time and the laps count."""
        with self.lock:
            if self.warming:
                self.warming, self.laps_before, self.t_start = False, driven, now
                self.laps, self.lap_times, self.lap_start, self.reason = 0, [], now, "Racing"

    def lap(self, laps: int, now: float) -> None:
        """Called with every picture: how many laps are finished."""
        if laps > self.laps:
            first = self.laps == 0 and not self.laps_before   # known a little late (the map was just closed): no time
            if self.lap_start and laps == self.laps + 1:
                self.lap_times.append(round(now - self.lap_start, 1))
            self.laps, self.lap_start = laps, 0.0 if first else now
            if self.state == "RUNNING":
                self.reason = "Racing"

    def stop(self, reason: str = "Stopped", state: str = "STOPPED") -> None:
        with self.lock:
            if self.state == "RUNNING":
                self.state, self.reason, self.t_end = state, reason, time.time()

    def change(self, new: dict) -> None:
        """Settings from the page. All of them may change at any time, also while driving."""
        with self.lock:
            self.version += 1
            if new.get("track") in TRACKS:
                self.track = new["track"]
            if new.get("mode") in MODES:
                self.mode = new["mode"]
            if "warmup" in new:
                self.warmup = new["warmup"] is True
            if "inside" in new:
                self.inside = new["inside"] is True
            if "seconds" in new:
                self.seconds = limit(new["seconds"], 5, 600)
            s = self.speeds[self.track]
            if "max_speed" in new:
                s[0] = limit(new["max_speed"], 8, TOP)
                s[1] = min(s[1], s[0])
            if "min_speed" in new:
                s[1] = limit(new["min_speed"], 8, TOP)
                s[0] = max(s)
            data = dict(track=self.track, mode=self.mode, seconds=self.seconds, speeds=self.speeds, warmup=self.warmup, inside=self.inside)
        try:
            with open(SETTINGS, "w") as f:
                json.dump(data, f, indent=2)
        except OSError:
            pass                                             # not saved: still used in this session
        print(f"Settings: {self.track}, speed {self.max_speed:.0f} / {self.min_speed:.0f}, {self.seconds:.0f} s")

    def picture(self, jpeg: bytes) -> None:
        self.jpeg, self.picture_no = jpeg, self.picture_no + 1

    def view(self) -> dict:
        with self.lock:
            t = (time.time() if self.state == "RUNNING" else self.t_end) - self.t_start
            t = 0.0 if self.warming else t
            return dict(self.status, state=self.state, reason=self.reason, connected=self.connected,
                        link=self.link, track=self.track, mode=self.mode, map=self.map, warmup=self.warmup, warming=self.warming, inside=self.inside,
                        laps=self.laps, lap_times=self.lap_times[-30:], seconds=self.seconds, max_speed=self.max_speed,
                        min_speed=self.min_speed, version=self.version, speeds={k: list(v) for k, v in self.speeds.items()}, time=max(0.0, min(t, self.seconds)))


# ----------------------------------------------------------------------------- recorded runs
_known: dict = {}


def run_summary(name: str) -> dict:
    """Time, distance and mean speed of one recorded run (from its debug.csv)."""
    folder = os.path.join(RUNS, name)
    path = os.path.join(folder, "debug.csv")
    stamp = os.path.getmtime(path) if os.path.exists(path) else 0
    if _known.get(name, (None,))[0] == stamp:
        return _known[name][1]
    d = name.split("_")
    out = dict(name=name, day=f"{d[1][6:8]}.{d[1][4:6]}", clock=f"{d[2][:2]}:{d[2][2:4]}",
               seconds=0.0, metres=0.0, track="", max_speed=None, min_speed=None)
    try:
        with open(path) as f:
            last = 0.0
            for r in csv.DictReader(f):
                t = float(r["time"])
                if r["real_cm_s"] and not str(r["motor_steps"]).startswith("-") and r["motor_steps"] != "0":
                    out["metres"] += float(r["real_cm_s"]) / 100 * min(0.2, t - last)
                last = t
            out["seconds"] = last
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        with open(os.path.join(folder, "run.json")) as f:
            about = json.load(f)
        out.update({k: about.get(k) for k in ("track", "max_speed", "min_speed")})
    except (OSError, ValueError):
        pass
    _known[name] = (stamp, out)
    return out


def last_runs(count: int = 8) -> list[dict]:
    try:
        names = sorted((n for n in os.listdir(RUNS) if n.startswith("car_") and n.count("_") == 2), reverse=True)
    except OSError:
        return []
    out = []
    for n in names[:count]:
        try:
            out.append(run_summary(n))
        except (OSError, IndexError):
            continue
    return out


def show_folder(name: str) -> None:
    folder = os.path.join(RUNS, os.path.basename(name))
    if not name or not os.path.isdir(folder):
        folder = RUNS
    if sys.platform == "darwin":
        subprocess.Popen(["open", folder])
    elif os.name == "nt":
        os.startfile(folder)                                 # noqa: S606
    else:
        subprocess.Popen(["xdg-open", folder])


# ----------------------------------------------------------------------------- web server
def make_handler(race: Race):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data):
            self._send(200, json.dumps(data).encode(), "application/json")

        @property
        def here(self) -> bool:                              # this computer, not the phone
            return self.client_address[0] in ("127.0.0.1", "::1")

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                with open(PAGE, "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif path == "/status":
                if self.here:
                    race.window_seen = time.time()
                self._json(dict(race.view(), app="amazing-race", here=self.here))
            elif path == "/runs":
                self._json(last_runs())
            elif path == "/picture":                         # the newest picture, one at a time
                if race.jpeg is None:
                    self._send(204, b"", "image/jpeg")
                else:
                    self._send(200, race.jpeg, "image/jpeg")
            else:
                self._send(404, b"", "text/plain")

        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(min(size, 10000))
            if self.path == "/start":
                race.start()
            elif self.path == "/stop":
                race.stop()
            elif self.path == "/quit":
                race.stop("Program closed")
                race.quit = True
            elif self.path == "/closed" and self.here:
                race.window_closed = time.time()
            elif self.path == "/set":
                try:
                    race.change(json.loads(body))
                except (ValueError, TypeError, AttributeError):
                    pass
            elif self.path == "/show" and self.here:
                show_folder(body.decode("utf-8", "ignore"))
            self._json(race.view())
    return H


def serve(race: Race, port: int) -> int:
    """Start the page. Returns the port, or 0 if the program is already open (its window is shown)."""
    for p in range(port, port + 10):
        try:
            server = ThreadingHTTPServer(("0.0.0.0", p), make_handler(race))
        except OSError:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{p}/status", timeout=1) as r:
                    if json.load(r).get("app") == "amazing-race":
                        open_window(p)
                        return 0
            except (OSError, ValueError):
                pass
            continue
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        threading.Thread(target=_watch_window, args=(race,), daemon=True).start()
        return p
    raise SystemExit(f"No free port between {port} and {port + 9}.")


def _watch_window(race: Race) -> None:
    """The window was closed (not only reloaded): stop the car and end the program."""
    while not race.quit:
        time.sleep(0.5)
        t = race.window_closed
        if t and race.window_seen > t + 0.05:
            race.window_closed = 0.0                         # it is back: only a reload
        elif t and time.time() - t > 3.0:
            race.stop("Window closed")
            race.quit = True


def open_window(port: int) -> None:
    """A window of its own (Chrome, Edge or Brave without tabs and address bar), else the browser."""
    url = f"http://127.0.0.1:{port}"
    options = [f"--app={url}", "--window-size=1160,820"]
    if sys.platform == "darwin":
        for name in ("Google Chrome", "Microsoft Edge", "Brave Browser", "Chromium"):
            for base in ("/Applications", os.path.expanduser("~/Applications")):
                if os.path.isdir(f"{base}/{name}.app"):
                    subprocess.Popen(["open", "-na", name, "--args", *options])
                    return
    else:
        places = [shutil.which(n) for n in ("google-chrome", "chromium", "chrome", "msedge")]
        for var in ("PROGRAMFILES", "PROGRAMFILES(X86)"):
            base = os.environ.get(var)
            if base:
                places += [os.path.join(base, r"Google\Chrome\Application\chrome.exe"),
                           os.path.join(base, r"Microsoft\Edge\Application\msedge.exe")]
        for exe in places:
            if exe and os.path.exists(exe):
                subprocess.Popen([exe, *options], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
    webbrowser.open(url)


def local_ip(towards: str) -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect((towards, 9))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"
