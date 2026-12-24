"""
Race with the real car.

    python3 src/run_car.py                 # connect, open the phone page, wait for Start
    python3 src/run_car.py --max-speed 40  # limit the speed (first runs)

How it works
------------
* The car's camera stream is read in the background (always the newest frame).
* Every frame: lane detection -> controller -> Wheel/Speed -> UDP packet to the car.
* A web page for the phone (same WiFi as the car) shows the camera with the overlay and has
  START and STOP buttons. The laptop's keyboard works too (SPACE = start/stop, Q = quit)
  when the window is shown (--show).
* Safety (the car stops by itself):
    - STOP button, Q, Ctrl+C, or the program ends
    - no new camera frame for 0.4 s (the link's watchdog)
    - the middle line is lost for more than 1 s
    - the race time is over (--seconds, default 60)
* Every run is recorded in recordings/car_<date-time>/ :
    original.mp4  the camera video, at the camera's frame rate
    overlay.mp4   the same video with the middle line and Wheel/Speed drawn on it
    commands.csv  time, frame, wheel, speed  (one row per camera frame)

Test without a car:  python3 src/run_car.py --source videos/7.mp4 --fake-car
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import signal
import socket
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from car_link import CarConfig, CarLink, CameraStream               # noqa: E402
from controller import Controller, ControllerConfig                 # noqa: E402
from lane_detection import DetectorConfig, LaneDetector             # noqa: E402
from overlay import draw_overlay                                    # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOST_STOP_S = 1.0


class Race:
    """Shared state between the driving loop and the phone page."""

    def __init__(self, max_speed: float, seconds: float):
        self.lock = threading.Lock()
        self.state = "READY"            # READY / RUNNING / STOPPED / ENDED
        self.reason = "Press START"
        self.max_speed = max_speed
        self.seconds = seconds
        self.t_start = 0.0
        self.jpeg = None
        self.status = {}
        self.quit = False

    def start(self):
        with self.lock:
            if self.state in ("READY", "STOPPED"):
                self.state, self.reason, self.t_start = "RUNNING", "Driving", time.time()

    def stop(self, reason="STOP pressed"):
        with self.lock:
            if self.state == "RUNNING":
                self.state, self.reason = "STOPPED", reason


# ----------------------------------------------------------------------------- phone page
PAGE = """<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Amazing Race</title><style>
body{font-family:-apple-system,system-ui,sans-serif;margin:0;background:#111;color:#eee;text-align:center}
img{width:100%;max-width:720px;display:block;margin:0 auto;background:#000}
.row{display:flex;gap:12px;padding:12px;max-width:720px;margin:0 auto}
button{flex:1;font-size:28px;font-weight:700;padding:22px 0;border:0;border-radius:14px;color:#fff}
#go{background:#1f9d55}#stop{background:#d63a3a}
#st{font-size:20px;padding:6px}.sm{color:#aaa;font-size:15px;padding-bottom:10px}
input{width:60%}
</style></head><body>
<img src="/stream">
<div id="st">...</div>
<div class="row"><button id="go" onclick="post('/start')">START</button>
<button id="stop" onclick="post('/stop')">STOP</button></div>
<div class="sm"><button style="font-size:16px;padding:8px 18px;background:#555" onclick="post('/quit')">QUIT program</button></div>
<div class="sm">Speed limit <input id="cap" type="range" min="10" max="100" step="5"
 onchange="post('/cap?v='+this.value)"> <span id="capv"></span>%</div>
<script>
function post(u){fetch(u,{method:'POST'}).then(upd)}
function upd(){fetch('/status').then(r=>r.json()).then(s=>{
 document.getElementById('st').textContent=s.state+' - '+s.reason+
   (s.state=='RUNNING'?'  ('+s.time.toFixed(1)+' s)':'')+'   Wheel '+s.wheel+'  Speed '+s.speed;
 document.getElementById('capv').textContent=s.max_speed;
 if(document.activeElement.id!='cap')document.getElementById('cap').value=s.max_speed;})}
setInterval(upd,300);upd();
</script></body></html>"""


def make_handler(race: Race):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/status":
                with race.lock:
                    s = dict(race.status, state=race.state, reason=race.reason, max_speed=race.max_speed,
                             time=(time.time() - race.t_start) if race.state == "RUNNING" else 0.0)
                self._send(200, json.dumps(s).encode(), "application/json")
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
                self.end_headers()
                try:
                    while not race.quit:
                        jpg = race.jpeg
                        if jpg is not None:
                            self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                        time.sleep(0.1)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self._send(404, b"", "text/plain")

        def do_POST(self):
            if self.path == "/start":
                race.start()
            elif self.path == "/stop":
                race.stop()
            elif self.path == "/quit":
                race.stop("Program closed")
                race.quit = True
            elif self.path.startswith("/cap?v="):
                try:
                    race.max_speed = float(max(10, min(100, float(self.path.split("=")[1]))))
                except ValueError:
                    pass
            self._send(200, b"ok", "text/plain")
    return H


def local_ip(towards: str) -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect((towards, 9))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


# ----------------------------------------------------------------------------- main loop
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="camera: RTSP URL (default from car.json) or a video file for testing")
    ap.add_argument("--max-speed", type=float, default=35, help="speed on straights in %% (default 35); turns are slower")
    ap.add_argument("--controller", choices=["simple", "full"], default="simple",
                    help="simple = steer by the line in the picture (default); full = camera model + delay prediction")
    ap.add_argument("--seconds", type=float, default=None, help="race length (default 60; 240 with --steps)")
    ap.add_argument("--wide-turn", type=float, default=3.8,
                    help="cm: in a turn keep this far to the OUTSIDE of the dashed line (default 3.8, 0 = off)")
    ap.add_argument("--steps", action="store_true",
                    help="careful mode: drive a short step, stop, look again (slow but the delay cannot hurt)")
    ap.add_argument("--step-drive", type=float, default=0.25, help="--steps: seconds of driving per step")
    ap.add_argument("--step-wait", type=float, default=0.5, help="--steps: seconds standing still per step")
    ap.add_argument("--port", type=int, default=8000, help="phone page port")
    ap.add_argument("--show", action="store_true", help="also show a window on the laptop")
    ap.add_argument("--start", action="store_true", help="start driving at once (no START needed)")
    ap.add_argument("--fake-car", action="store_true", help="send the commands to this computer (testing)")
    args = ap.parse_args()

    cfg = CarConfig.load()
    if args.fake_car:
        cfg.car_ip = "127.0.0.1"
    source = args.source or cfg.rtsp_url
    print(f"Connecting to the camera: {source}")
    try:
        cam = CameraStream(source)
    except ConnectionError as e:
        print(e)
        print("Is the laptop connected to the car's WiFi? Is the car on?")
        sys.exit(1)
    link = CarLink(cfg)
    if args.seconds is None:
        args.seconds = 240.0 if args.steps else 60.0
    race = Race(args.max_speed, args.seconds)
    if args.start:
        race.start()

    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(race))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    ip = local_ip(cfg.car_ip)
    print(f"\nPhone page:  http://{ip}:{args.port}   (phone on the same WiFi as the car)")
    print("Terminal:    type  s + ENTER  = start/stop,   q + ENTER  = quit   (Ctrl+C works too)")
    print("Every run (START .. STOP) is saved at once in recordings/car_<time>/\n")

    ccfg = ControllerConfig(latency_s=cfg.latency_s, fps=cam.fps)
    if cfg.turn_radius_m > 0:
        # full lock of THIS car (measured by car_check, step 8), in simulator units
        ccfg.max_steer_deg = math.degrees(math.atan(ccfg.wheelbase / (cfg.turn_radius_m * cfg.world_scale)))
        print(f"Turning radius {cfg.turn_radius_m * 100:.1f} cm -> full lock = {ccfg.max_steer_deg:.1f} deg")
    if cfg.speed_ms_at_max > 0:
        # the controller works in the simulator's units (camera model 0.06 m high, road 0.22 m),
        # so a real speed is converted with the same scale as the tracks
        ccfg.max_speed_ms = cfg.speed_ms_at_max * cfg.world_scale
    # The real boards: road 0.22 m in the controller's units (11.8 cm real), black lines on a
    # board of the same colour inside and outside the track -> trust the known road width, and
    # never take a long thin piece of a solid line for a dash (checked on the first recordings).
    dcfg = DetectorConfig(road_width_m=0.22, road_width_tol=1.2, dash_max_elong=6.5, dash_min_elong=1.4,
                          board_mode=True)   # dashes measured on the floor: never a solid line
    # settings trained on 102 hand-checked frames of the car's own camera on the pink board
    trained = os.path.join(ROOT, "training", "pink_detection_params.json")
    if os.path.exists(trained):
        from dataclasses import replace
        dcfg = replace(dcfg, **{k: v for k, v in json.load(open(trained)).items() if hasattr(dcfg, k)})
        print("Using the trained board detection settings (training/pink_detection_params.json)")
    if args.controller == "simple":
        import controller_simple
        scfg = controller_simple.ControllerConfig(max_speed=args.max_speed)
        # full lock grows with steer_span (20.5 deg measured at span 64)
        scfg.max_steer_deg = 20.5 * cfg.steer_span / 64.0
        scfg.wide_turn = args.wide_turn / 100.0 * cfg.world_scale   # real cm -> simulator metres
        controller = controller_simple.Controller(scfg)
        print(f"Simple controller: {scfg.max_speed:.0f}% on straights, outside in turns {args.wide_turn:.1f} cm, "
              f"full lock {scfg.max_steer_deg:.0f} deg (steer_span {cfg.steer_span})")
    else:
        controller = Controller(ccfg)
    detector = LaneDetector(dcfg)

    # closing the terminal or killing the program must still stop the car and save the videos
    def _quit(*_):
        raise KeyboardInterrupt

    rec = {"w": None, "dir": None, "n": 0}

    def rec_close():
        """Finish the current recording (called when the car stops, so the files are always
        complete - no need to quit the program to save them)."""
        if rec["w"]:
            rec["w"][0].release()
            rec["w"][1].release()
            rec["w"][2].close()
            print(f"Saved: {rec['dir']}  ({rec['n']} frames)")
            rec["w"] = None

    # keyboard in the terminal: type q + ENTER to quit, s + ENTER to start/stop
    def _stdin():
        for line in sys.stdin:
            c = line.strip().lower()
            if c == "q":
                race.quit = True
                break
            if c == "s":
                race.stop() if race.state == "RUNNING" else race.start()
    threading.Thread(target=_stdin, daemon=True).start()
    for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, _quit)                # set again: the camera library may replace it

    frame_no, lost_since, board_lab, off_frames = 0, None, None, 0
    step = {"phase": "wait", "until": 0.0}
    if args.steps:
        if hasattr(controller.cfg, "wheel_rate"):
            controller.cfg.wheel_rate = 100.0            # every step is a fresh decision
        print(f"Careful mode: drive {args.step_drive:.2f} s, stand {args.step_wait:.2f} s, repeat")
    try:
        while not race.quit:
            frame, n, t_frame = cam.read(timeout=0.5)
            if frame is None:
                if cam.ended:
                    break
                race.stop("No video from the car")
                continue                                     # the link watchdog stops the car
            frame_no += 1
            lane = detector.detect(frame)
            wheel, speed, info = controller.update(lane)
            if args.steps:
                # careful mode: decide only on a picture taken while standing still, then drive a
                # short step with that decision, stop, and wait until the video has caught up
                now = time.time()
                if step["phase"] == "wait" and now >= step["until"]:
                    step.update(phase="drive", until=now + args.step_drive, wheel=wheel,
                                speed=max(speed, 0.6 * race.max_speed))
                elif step["phase"] == "drive" and now >= step["until"]:
                    step.update(phase="wait", until=now + args.step_wait)
                if step["phase"] == "drive":
                    wheel, speed = step["wheel"], step["speed"]
                else:
                    wheel, speed = step.get("wheel", 50.0), 0.0
            speed = min(speed, race.max_speed)
            if cfg.turn_power > 0 and speed > 0 and abs(wheel - 50) > 25:  # (speed 0 = standing still)
                # sharp turn: the motor needs more power to keep moving (measured by car_check)
                span = max(1, abs(cfg.throttle_max - cfg.throttle_start))
                need = 100.0 * cfg.turn_power * min(1.0, (abs(wheel - 50) - 25) / 25) / span
                speed = max(speed, min(need, race.max_speed))

            # safety: line lost for too long
            if lane.source in ("none", "memory"):
                lost_since = lost_since or time.time()
                if time.time() - lost_since > LOST_STOP_S:
                    race.stop("Middle line lost")
            else:
                lost_since = None
            # safety: the "road" in front of the car is no longer the board's colour (off the board)
            if race.state == "RUNNING" and detector.road_lab is not None:
                lab = detector.road_lab.astype(float)
                if board_lab is None:
                    board_lab = lab.copy()
                else:
                    # the board's COLOUR (not brightness: light changes across the board) must be
                    # gone for 0.4 s in a row - one odd frame is not enough to stop the run
                    away = abs(lab[1] - board_lab[1]) + abs(lab[2] - board_lab[2]) > 25
                    off_frames = off_frames + 1 if away else 0
                    if off_frames >= 10:
                        race.stop("Off the board")
            elif race.state != "RUNNING":
                board_lab = None
            if race.state == "RUNNING" and time.time() - race.t_start > race.seconds:
                with race.lock:
                    race.state, race.reason = "ENDED", f"Race time over ({race.seconds:.0f} s)"

            running = race.state == "RUNNING"
            if running:
                link.drive(wheel, speed)
            else:
                link.drive(50, 0)                            # keeps the heartbeat: stopped
            vis = draw_overlay(frame, lane, wheel if running else 50, speed if running else 0, info)

            # recording: one folder per run (START .. stop), closed as soon as the car stops
            if running:
                if rec["w"] is None:
                    rec["dir"] = os.path.join(ROOT, "recordings", "car_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
                    os.makedirs(rec["dir"], exist_ok=True)
                    H, W = frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    rec["w"] = (cv2.VideoWriter(os.path.join(rec["dir"], "original.mp4"), fourcc, cam.fps, (W, H)),
                                cv2.VideoWriter(os.path.join(rec["dir"], "overlay.mp4"), fourcc, cam.fps, (W, H)),
                                open(os.path.join(rec["dir"], "commands.csv"), "w", newline=""))
                    csv.writer(rec["w"][2]).writerow(["time", "frame", "wheel", "speed"])
                    rec["n"] = 0
                    print(f"Recording to {rec['dir']}")
                rec["w"][0].write(frame)
                rec["w"][1].write(vis)
                csv.writer(rec["w"][2]).writerow([f"{rec['n'] / cam.fps:.3f}", rec["n"],
                                                  f"{wheel:.1f}", f"{speed:.1f}"])
                rec["n"] += 1
            else:
                rec_close()

            small = cv2.resize(vis, (640, int(640 * vis.shape[0] / vis.shape[1])))
            race.jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
            race.status = dict(wheel=round(wheel if running else 50), speed=round(speed if running else 0),
                               line=lane.source, frames=frame_no)
            if args.show:
                cv2.imshow("Amazing Race (SPACE start/stop, Q quit)", small)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord(" "):
                    race.stop() if race.state == "RUNNING" else race.start()
    except KeyboardInterrupt:
        pass
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", None)):
            if sig is not None:
                signal.signal(sig, signal.SIG_IGN)           # a 2nd Ctrl+C must not break the saving
        race.quit = True
        link.stop()                                          # stop the car first
        rec_close()
        link.close()                                         # sends STOP several more times
        print("Car stopped.")
        os._exit(0)                                          # do not wait for the camera / web threads


if __name__ == "__main__":
    main()
