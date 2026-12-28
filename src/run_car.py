"""
Race with the real car.

    python3 src/run_car.py                 # opens the control window; everything is set there
    python3 src/run_car.py --max-speed 40  # ... with a speed given here

How it works
------------
* The car's camera stream is read in the background (always the newest frame).
* Every frame: lane detection -> controller -> Wheel/Speed -> UDP packet to the car.
* The control window (control_page.py) shows the camera with the overlay, START / STOP and all the
  settings: track colour, speeds, race time, and how to drive (camera / map / map + automatic speed). SPACE = start/stop. The same page opens on a phone
  in the car's WiFi. Several races can be driven without starting the program again.
* Safety (the car stops by itself):
    - STOP button, Q, Ctrl+C, or the program ends
    - no new camera frame for 0.4 s (the link's watchdog)
    - the middle line is lost for more than 1 s
    - the race time is over
    - the control window is closed
* Every run is recorded in recordings/car_<date-time>/ :
    original.mp4  the camera video, at the camera's frame rate
    overlay.mp4   the same video with the middle line and Wheel/Speed drawn on it
    commands.csv  time, frame, wheel, speed  (one row per camera frame)

Test without a car:  python3 src/run_car.py --source videos/7.mp4 --fake-car
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import threading
import time
from dataclasses import replace

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from control_page import MODES, TRACKS, Race, local_ip, open_window, serve    # noqa: E402
from car_link import CarConfig, CarLink, CameraStream               # noqa: E402
from controller import Controller, ControllerConfig                 # noqa: E402
from lane_detection import DetectorConfig, LaneDetector             # noqa: E402
from recorder import Recorder                                       # noqa: E402
from line_guard import LineGuard                                    # noqa: E402
from geometry import real_camera                                    # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOST_STOP_S = 12.0           # the controller itself stops driving blind much earlier
PULSE_THROTTLE = 18.0        # % throttle of one step in --steps mode
TOP_SPEED_MS = 0.73          # real m/s that 100% stands for
MAPPING_SPEED = {"white": (75.0, 41.0), "pink": (40.0, 34.0), "black": (26.0, 20.0)}   # % on straights, in corners
MAPPING_WIDE = (95.0, 65.0)              # the first lap on a wide white road
WARMUP_LIMIT_S = 90.0                    # the warm-up lap takes at most this long
MAPPING_CALM = (62.0, 41.0)              # the warm-up lap on white: it does not count, so it never has to be fast
BACK_SPEED = 0.10                        # real m/s, about so fast the car rolls back
IN_DOUBT = (85.0, 55.0)                  # fastest on a very wide road while the pictures do not fit the map
SEEN_M, LOST_PICTURES = 0.20, 5          # simulator metres of dashes in the picture that are enough to steer by; pictures
CAMERA_SPEED = {"white": (90.0, 55.0), "pink": (46.0, 40.0), "black": (28.0, 22.0)}
SCALE = 1.86                 # simulator metres for one real metre (car.json: world_scale)


class CameraFinder:
    """Connects to the car's camera in the background, again and again until it works, so the
    window stays alive while the car is still off or the laptop is in another WiFi."""

    def __init__(self, source: str):
        self.source, self.camera, self.busy = source, None, False

    def get(self):
        """The camera once it is there, else None."""
        if self.camera is not None:
            cam, self.camera = self.camera, None
            return cam
        if not self.busy:
            self.busy = True
            threading.Thread(target=self._try, daemon=True).start()
        return None

    def _try(self) -> None:
        try:
            self.camera = CameraStream(self.source)
        except ConnectionError:
            time.sleep(1.5)
        self.busy = False


def detector_for(track: str) -> LaneDetector:
    """Line detection with the settings of this track colour."""
    # The real boards: road 0.22 m in the controller's units (11.8 cm real), black lines on a
    # board of the same colour inside and outside the track -> trust the known road width, and
    # never take a long thin piece of a solid line for a dash (checked on the first recordings).
    dcfg = DetectorConfig(road_width_m=0.22, road_width_tol=1.2, dash_max_elong=6.5, dash_min_elong=1.4,
                          board_mode=True)   # dashes measured on the floor: never a solid line
    # settings trained on 102 hand-checked frames of the car's own camera on the pink board
    trained = os.path.join(ROOT, "training", "pink_detection_params.json")
    if os.path.exists(trained):
        with open(trained) as f:
            dcfg = replace(dcfg, **{k: v for k, v in json.load(f).items() if hasattr(dcfg, k)})
    # without dashes in view never follow the floor or a curb instead
    dcfg = replace(dcfg, board_fallback=False)
    if track == "white":
        # black lines on white paper: coloured marks (blue tape on the paper seams) are not lines
        dcfg = replace(dcfg, board_max_sat=60)
    return LaneDetector(dcfg)


# ----------------------------------------------------------------------------- main loop
def now_ok(step: dict) -> bool:
    return time.time() >= step["until"]


def floor_line(lane):
    """The line of this picture on the floor (N x 2: ahead, right), or None."""
    if lane.source in ("memory", "none") or lane.path is None or len(lane.path) < 2:
        return None
    ahead, right = real_camera().to_ground_from(lane.path[:, 0], lane.path[:, 1], *lane.work_size)
    ok = np.isfinite(ahead) & (ahead < 2)
    return np.stack([ahead, right], 1)[ok] if ok.sum() > 1 else None


def _far_apart(lane, detector, way) -> bool:
    """Is the short piece the camera follows more than 6 cm (real) beside the way of the map? Then it is
    not the dashed line of this road (for example the number written on the board)."""
    if lane.path is None or len(lane.path) < 1:
        return True
    ahead, right = real_camera().to_ground_from(lane.path[:, 0], lane.path[:, 1], *lane.work_size)
    ok = np.isfinite(ahead) & (ahead < 0.4)
    if not ok.any():
        return False
    away = np.hypot(ahead[ok][:, None] - way[None, :, 0], right[ok][:, None] - way[None, :, 1]).min(1)
    return float(np.median(away)) > 0.11


def use_map(track_map, race, cfg, detector, lane, move, keeper, t_frame, seconds, delay, back=0.0) -> None:
    """Draw the track in the first lap and count the laps. In the modes "map" and "auto" the controller
    then gets the best way (and in "auto" the speed)."""
    chain = getattr(detector, "prev_chain", None)
    dashes = np.array([c[:2] for c in chain], float) if lane.source == "dashes" and chain and len(chain) > 2 else None
    if lane.extra.get("other_line"):
        dashes = None
    then = [v for t, v in keeper.past if t <= time.time() - delay]            # speed when the picture was made
    new, laps = not track_map.ready, track_map.laps
    track_map.inside = race.inside
    track_map.picture(move, dashes, (then[-1] if then else 0.0) * SCALE * seconds if back <= 0 else -back * SCALE * seconds)
    broad = track_map.broad and track_map.ready
    by_map = race.mode == "map" or (race.mode == "auto" and (broad or race.inside))   # the way of the map is used all the time
    if race.mode == "auto" and broad and track_map.sure:
        cfg.max_speed, cfg.min_speed = track_map.shift()
    elif race.mode != "camera" and (not track_map.ready or race.mode == "auto"):
        # the first lap is for drawing: slow and clean. Later "auto" drives with CAMERA_SPEED where the map does not help
        slow = (CAMERA_SPEED if track_map.ready else MAPPING_SPEED)[race.track]
        if race.track == "white" and not track_map.ready and track_map.room >= track_map.WIDE:
            slow = MAPPING_WIDE                          # wide road, gentle bends: the first lap can be faster
        if race.track == "white" and not track_map.ready and race.warming:
            slow = MAPPING_CALM                          # this lap does not count: calm, for a good drawing
        cfg.max_speed, cfg.min_speed = (slow if race.mode == "auto" else
                                        (min(slow[0], race.max_speed), min(slow[1], race.min_speed)))
    if not track_map.ready:
        return
    if new or track_map.laps != laps or track_map.best is None:
        left, right = cfg.max_steer_left_deg or cfg.max_steer_deg, cfg.max_steer_right_deg or cfg.max_steer_deg
        # 95% of what the car can turn: a little is left to correct mistakes
        track_map.plan(0.95 * math.tan(math.radians(left - cfg.pull_deg)) / cfg.wheelbase,
                       0.95 * math.tan(math.radians(right + cfg.pull_deg)) / cfg.wheelbase)
        race.map = track_map.picture_for_page()
        if new:
            print(f"The track is known: {track_map.length / SCALE * 100:.0f} cm")
    race.map = dict(race.map, at=round(track_map.at / track_map.length, 3))
    if race.mode == "camera":
        return
    if not track_map.ready:                                   # (thrown away by check() below, one picture ago)
        return
    way = track_map.ahead(dashes, 1.3)
    if track_map.broad and not track_map.check():             # first see if the drawing is right
        if race.mode != "camera":
            fast = MAPPING_CALM if race.warming else MAPPING_WIDE
            cfg.max_speed, cfg.min_speed = fast if race.mode == "auto" else (min(fast[0], race.max_speed), min(fast[1], race.min_speed))
        return
    # a very wide road: the dashes are nearly always in the picture. Gone for more than 0.2 s = off the road
    sees = dashes is not None and float(np.hypot(*(dashes[-1] - dashes[0]))) > SEEN_M
    if track_map.broad and not sees and track_map.blind > LOST_PICTURES:
        way = None
    # the map only helps where it is right: when the pictures do not fit it, the camera drives alone and slower
    doubt = track_map.broad and sees and not track_map.agrees()
    if doubt and by_map:
        way = None
        cfg.max_speed, cfg.min_speed = min(cfg.max_speed, IN_DOUBT[0]), min(cfg.min_speed, IN_DOUBT[1])
    if way is not None and by_map:
        lane.extra["best_way"] = way
    if by_map and track_map.misfit < 1.5 * track_map.TRUST and track_map.age < 25:
        lane.extra["speed_limit"] = track_map.limit(delay + 0.05, fast=True)
        lane.extra["dare"] = track_map.care()
        if race.track == "pink":     # its hairpins are often measured wrong: never slower than the chosen corner speed
            lane.extra["least"] = cfg.min_speed
        lane.extra["wheel_range"] = track_map.stay()
        if track_map.broad and sees:         # the picture shows where the road goes: it knows better than the map
            lane.extra["wheel_range"] = (0.0, 100.0)   # when the wheel has to turn back behind a corner
        if race.track == "white" and track_map.room >= track_map.WIDE:
            right = cfg.max_steer_right_deg or cfg.max_steer_deg
            lane.extra["wheel_range"] = (0.0, 100.0) if doubt else track_map.calm(lane.extra["wheel_range"], 50.0 * cfg.pull_deg / right)
    if race.mode == "auto" and not by_map:        # the camera steers, the map tells where to be careful
        if track_map.misfit < 1.5 * track_map.TRUST and track_map.age < 25:
            lane.extra["speed_limit"] = track_map.limit(delay + 0.05)
            lane.extra["wheel_range"] = track_map.stay()
            lane.extra["dare"] = track_map.dare()
        safe = track_map.hold()
        if safe is not None and (lane.source in ("memory", "none") or
                                 (dashes is None and _far_apart(lane, detector, safe))):
            lane.extra["best_way"] = safe


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="camera: RTSP URL (default from car.json) or a video file for testing")
    ap.add_argument("--max-speed", type=float, help="real speed on straights, %% of 73 cm/s (default: as set in the window)")
    ap.add_argument("--min-speed", type=float, help="real speed in the sharpest turn (default: as set in the window)")
    ap.add_argument("--delay", type=float, default=0.18,
                    help="seconds between a command and seeing it in the picture (measured on the car: 0.18)")
    ap.add_argument("--controller", choices=["simple", "full"], default="simple",
                    help="simple = steer by the line in the picture (default); full = camera model + delay prediction")
    ap.add_argument("--seconds", type=float, default=None, help="race length (default: as set in the window)")
    ap.add_argument("--wide-turn", type=float, default=0.0,
                    help="cm: always move this far to the OUTSIDE before a turn (default 0: the plan decides)")
    ap.add_argument("--track", choices=TRACKS, default=None,
                    help="colour of the track (default: as set in the window)")
    ap.add_argument("--mode", choices=MODES, default=None,
                    help="camera = by the camera only, map = draw the track in lap 1 and use it, auto = also choose the speed")
    ap.add_argument("--no-browser", action="store_true", help="do not open the control window")
    ap.add_argument("--turn-steps", action="store_true",
                    help="stop-and-go in sharp turns only (straights driven normally); default: always smooth")
    ap.add_argument("--steps", action="store_true",
                    help="careful mode: drive a short step, stop, look again (slow but the delay cannot hurt)")
    ap.add_argument("--no-backup", action="store_true",
                    help="--steps: never back up (by default, when the line is beside the car and even full lock\n"
                         "cannot reach it, the car backs up a little with the wheels the other way, like a 3-point turn)")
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
    if args.seconds is None and args.steps:
        args.seconds = 240.0
    race = Race(args.track, args.max_speed, args.min_speed, args.seconds)
    race.mode = args.mode or race.mode
    port = serve(race, args.port)
    if not port:
        print("The program is already open.")
        return
    link = CarLink(cfg)
    if not args.no_browser:
        open_window(port)
    print(f"Control window:  http://127.0.0.1:{port}")
    print(f"On the phone:    http://{local_ip(cfg.car_ip)}:{port}   (same WiFi as the car)")
    print("Close the window to end the program. Every run is saved in recordings/\n")

    ccfg = ControllerConfig(latency_s=cfg.latency_s, fps=25.0)
    if cfg.turn_radius_m > 0:
        # full lock of THIS car (measured by car_check, step 8), in simulator units
        ccfg.max_steer_deg = math.degrees(math.atan(ccfg.wheelbase / (cfg.turn_radius_m * cfg.world_scale)))
        print(f"Turning radius {cfg.turn_radius_m * 100:.1f} cm -> full lock = {ccfg.max_steer_deg:.1f} deg")
    if cfg.speed_ms_at_max > 0:
        # the controller works in the simulator's units (camera model 0.06 m high, road 0.22 m),
        # so a real speed is converted with the same scale as the tracks
        ccfg.max_speed_ms = cfg.speed_ms_at_max * cfg.world_scale
    if args.controller == "simple":
        import controller_simple
        from car_learner import CarLearner
        scfg = controller_simple.ControllerConfig(max_speed=race.max_speed)
        # full lock grows with steer_span (20.5 deg measured at span 64)
        scfg.max_steer_deg = 20.5 * cfg.steer_span / 64.0
        # measured turning circles (car_check step 8, filmed) -> full lock per side
        def lock_deg(radius_m):
            return math.degrees(math.atan(scfg.wheelbase / (radius_m * cfg.world_scale)))
        if cfg.turn_radius_left_m > 0:
            scfg.max_steer_left_deg = lock_deg(cfg.turn_radius_left_m) * CarLearner.LEFT
        if cfg.turn_radius_right_m > 0:
            scfg.max_steer_right_deg = lock_deg(cfg.turn_radius_right_m) * CarLearner.RIGHT
        scfg.wide_turn = args.wide_turn / 100.0 * cfg.world_scale   # real cm -> simulator metres
        scfg.delay_s = 0.0 if args.steps else args.delay    # careful mode decides standing still: no delay
        scfg.pull_deg = CarLearner.START              # measured; the learner corrects it while driving
        scfg.speed_scale = 1.0                        # the speed keeper holds the real speed
        controller = controller_simple.Controller(scfg, real_camera())
        print(f"Simple controller: {scfg.max_speed:.0f}% on straights, delay {scfg.delay_s:.2f} s, outside in turns {args.wide_turn:.1f} cm, "
              f"full lock L {scfg.max_steer_left_deg or scfg.max_steer_deg:.0f} / R {scfg.max_steer_right_deg or scfg.max_steer_deg:.0f} deg (steer_span {cfg.steer_span})")
    else:
        controller = Controller(ccfg)
    track, detector = race.track, detector_for(race.track)

    # closing the terminal or killing the program must still stop the car and save the videos
    def _quit(*_):
        raise KeyboardInterrupt

    shown = {}

    def new_picture(small):
        shown["picture"] = small
        race.picture(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes())

    recorder = Recorder(os.path.join(ROOT, "recordings"), 25.0, new_picture)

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

    frame_no, lost_since = 0, None
    step = {"phase": "wait", "until": 0.0}
    from odometry import FloorOdometry
    from speed_keeper import LineRecovery, SpeedKeeper
    from tight_turn import TightTurn
    odo = FloorOdometry(real_camera())
    import car_learner
    from track_map import TrackMap
    track_map, picture_time = TrackMap(), 0.0                            # drawn new in every race
    from surroundings import Surroundings
    guard = LineGuard()                                                  # never jump to a neighbour line
    around = Surroundings()                                              # where the car is on the road
    learner = car_learner.CarLearner()                                   # how much the car pulls to one side
    keeper = SpeedKeeper(abs(cfg.throttle_start - cfg.throttle_stop), args.delay)
    recovery, held_wheel = LineRecovery(), 50.0
    last_act = "drive"
    tight, backs, rolled = TightTurn(), 0, (0.0, 0.0)                    # rolling back in a tight corner: from, until
    odo_time, was_running = 0.0, False
    errors = 0                                                           # bad pictures one after the other
    wheel = 50.0
    turning = (wheel, 0.0)                                               # last wheel with the line in sight, when
    if args.steps:
        if hasattr(controller.cfg, "wheel_rate"):
            controller.cfg.wheel_rate = 100.0            # every step is a fresh decision
        print(f"Careful mode: drive {args.step_drive:.2f} s, stand {args.step_wait:.2f} s, repeat")
    finder, cam, t_video = CameraFinder(source), None, 0.0
    try:
        while not race.quit:
            if cam is None:
                cam, t_video = finder.get(), time.time()
                if cam is None:
                    time.sleep(0.05)
                    continue
                recorder.fps = cam.fps
                controller.cfg.fps = cam.fps or 25.0
                race.link = "Waiting for the picture ..."
            frame, n, t_frame = cam.read(timeout=0.5)
            if frame is None:
                race.stop("No video from the car")           # the link watchdog stops the car too
                race.connected, race.link, race.jpeg = False, "No picture from the car", None
                if cam.ended and args.no_browser:
                    break                                    # a test video is over
                if cam.ended or time.time() - t_video > 5.0:
                    cam.leave()                              # car switched off or out of reach: look again
                    cam = None
                    race.link = "Looking for the car ..."
                continue
            t_video = time.time()
            if not race.connected:
                race.connected, race.link = True, "Car connected"
                if args.start:
                    args.start = False
                    race.start()
            recorder.about = dict(track=race.track, mode=race.mode, max_speed=race.max_speed, min_speed=race.min_speed,
                                  seconds=race.seconds, warmup=race.warmup, inside=race.inside)      # saved with the next run
            if race.track != track:                          # another colour was chosen in the window
                track = race.track
                detector = detector_for(track)
            frame_no += 1
            racing = race.state == "RUNNING"                # one answer for this whole picture
            if racing and not was_running:
                detector.reset()                              # forget what was seen while placing the car
                keeper.reset()
                recovery.reset()
                tight.reset()
                backs = 0
                learner.reset()
                track_map.reset()
                around.reset()
                guard.reset()
                race.map = None
                odo.prev = None
                step = {"phase": "wait", "until": 0.0}
            was_running = racing
            try:
                moved = odo.update(frame)                         # how the car moved since the last picture
                if hasattr(detector, "moved"):
                    detector.moved(odo.move)
                lane = detector.detect(frame)
                if race.state == "RUNNING" and args.controller == "simple":
                    old_line = guard.update(odo.move, floor_line(lane), lane.extra.get("dashes_floor"))
                    if old_line is not None:                      # that is the line of a neighbour road
                        lane.extra.update(best_way=old_line, other_line=True)
                        guard.tell(detector)
                if hasattr(controller.cfg, "floor_mode"):
                    controller.cfg.max_speed = race.max_speed     # the page's slider = speed on straights
                    controller.cfg.min_speed = min(race.min_speed, race.max_speed)   # in turns
                if race.state == "RUNNING" and args.controller == "simple":
                    use_map(track_map, race, controller.cfg, detector, lane, odo.move, keeper,
                            t_frame, min(0.2, t_frame - picture_time), args.delay,
                            BACK_SPEED if rolled[0] + 0.15 < t_frame - args.delay < rolled[1] else 0.0)
                    track_map.half_road = (around.half[-1] + around.half[1]) / 2
                    # a wide road leaves more room: drive faster there, and move the wheel less
                    track_map.room = max(0.0, (around.half[-1] + around.half[1]) / 2 - 0.115)
                    track_map.corners = race.track == "white"
                    lane.extra["wide"] = min(1.0, track_map.room / 0.02)
                    if track_map.ready and track_map.safe_age == 0 and guard.age == 0 and track_map.misfit < track_map.TRUST:
                        guard.know(track_map.line)
                picture_time = t_frame
                # first lap, in the middle of a sharp corner, and the line is out of the picture: go on turning
                blind = lane.source in ("none", "memory") or guard.age > 0
                if not blind or race.state != "RUNNING":
                    turning = (wheel, t_frame)
                elif (not track_map.ready or track == "pink") and abs(turning[0] - 50) > 35 and t_frame - turning[1] < 0.45:
                    lane.extra["wheel_range"] = (80.0, 100.0) if turning[0] > 50 else (0.0, 20.0)
                wheel, speed, info = controller.update(lane)
                if track_map.ready and racing:              # (not the map of the race before)
                    if race.warming and (track_map.sure or not track_map.broad):   # the map is ready: now the race begins, without stopping
                        race.begin(t_frame, track_map.driven)
                        recorder.result["race_from_s"] = round(t_frame - recorder.t0, 2)
                        print("Warm-up lap done: the race time runs")
                    laps = 0.0 if race.warming else track_map.driven - race.laps_before
                    info["lap"] = f"{laps:.2f}"
                    recorder.result["laps"] = round(laps, 2)
                    race.lap(int(laps + 1e-6), t_frame)
                # stop-and-go: always with --steps; otherwise only in sharp turns (straights are driven
                # normally). Enter when the wheel goes past 35% off centre, leave when it is back < 15%.
                if not args.steps and args.turn_steps and step["phase"] == "wait" and now_ok(step):
                    if abs(wheel - 50) > 35:
                        step["turning"] = True
                    elif abs(wheel - 50) < 15:
                        step["turning"] = False
                stepping = args.steps or step.get("turning", False)
                if hasattr(controller.cfg, "delay_s"):
                    controller.cfg.delay_s = 0.0 if stepping else args.delay
                if stepping:
                    # careful mode: decide only on a picture taken while standing still, then drive a
                    # short step with that decision, stop, and wait until the video has caught up
                    now = time.time()
                    if step["phase"] == "wait" and now >= step["until"]:
                        # shorter steps when turning hard: more decisions in a tight turn
                        drive_s = args.step_drive * (1.0 - 0.5 * min(1.0, abs(wheel - 50) / 50))
                        aim = info.get("aim_angle", 0.0)
                        if (not args.no_backup and abs(aim) > 55 and abs(wheel - 50) > 40
                                and lane.source == "dashes" and step.get("backs", 0) < 3):
                            # the line is beside the car: even full lock forward cannot reach it.
                            # Back up a little with the wheels turned the OTHER way (3-point turn).
                            step.update(phase="drive", until=now + args.step_drive, back=True,
                                        wheel=100.0 if aim < 0 else 0.0, speed=0.0, backs=step.get("backs", 0) + 1)
                        else:
                            step.update(phase="drive", until=now + drive_s, wheel=wheel, back=False,
                                        speed=PULSE_THROTTLE if speed > 0 else 0.0, backs=0)
                    elif step["phase"] == "drive" and now >= step["until"]:
                        step.update(phase="wait", until=now + args.step_wait)
                    if step["phase"] == "drive":
                        wheel, speed = step["wheel"], step["speed"]
                    else:
                        wheel, speed = step.get("wheel", 50.0), 0.0
                # --- hold the wanted REAL speed: short throttle pulses, corrected with the camera ---
                throttle, power = speed, None                    # power = throttle steps above stop
                keep = not stepping and hasattr(controller.cfg, "speed_scale")
                if race.state == "RUNNING" and keep:
                    # line gone: roll back the same way until it is in the picture again
                    act = recovery.update(time.time(), lane.source not in ("none", "memory"),
                                          bool(info.get("blind")) and speed <= 0.5, held_wheel)
                    out = None
                    if race.inside and race.mode != "camera" and act == "drive" and track_map.best is not None:
                        out = track_map.comes_out()       # a corner that is tighter than the car can turn
                        tight.FITS = track_map.wheel_on_line()
                        tight.OVER = tight.FITS + 0.014
                        if tight.update(time.time(), out):
                            act = "back"
                            now = time.time()
                            if tight.first:
                                backs, rolled = backs + 1, (now, now)
                                recorder.result["rolled_back"] = backs
                            rolled = (rolled[0], now)
                            if track_map.out_side:            # wheels the other way round than in the corner
                                held_wheel = 0.0 if track_map.out_side < 0 else 100.0
                    if race.warming and act == "back" and last_act != "back" and race.track == "white":
                        track_map.draw_again()            # it left the road in the warm-up lap: this drawing is no good
                    last_act = act
                    if act == "lost":
                        race.stop("Middle line lost")
                    elif act == "drive":
                        held_wheel = wheel
                    else:
                        # wheels are turned while standing still, before rolling back
                        wheel, speed = recovery.back_wheel(held_wheel), 0.0
                        controller.wheel, controller.speed = held_wheel, 0.0
                        if getattr(controller, "_hist", None):
                            controller._hist[-1] = (wheel, 0.0)
                    target = speed / 100.0 * TOP_SPEED_MS
                    m = moved
                    if act == "drive" and 0 < t_frame - odo_time < 0.3:
                        keeper.measured(t_frame, None if m is None else m[0] / cfg.world_scale, t_frame - odo_time)
                    odo_time = t_frame
                    power = keeper.throttle(time.time(), target, abs(wheel - 50) / 50)
                    if target > 0:
                        # tell the controller how fast the car really is now (delay prediction)
                        controller.cfg.speed_scale = float(np.clip(keeper.speed / target, 0.05, 2.5))
                    if act == "back":
                        weakest = keeper.start
                        power = -(weakest + 6) if time.time() % 0.3 < 0.12 else -weakest // 2
                elif cfg.turn_power > 0 and throttle > 0 and abs(wheel - 50) > 25:
                    # --steps, sharp turn: the motor needs more power to move from standing
                    span = max(1, abs(cfg.throttle_max - cfg.throttle_start))
                    need = 100.0 * cfg.turn_power * min(1.0, (abs(wheel - 50) - 25) / 25) / span
                    throttle = max(throttle, need)

                if race.state == "RUNNING" and keep and args.controller == "simple":
                    # learn how the car itself drives (nothing about the track), and use it at once
                    c = controller.cfg
                    lock = (c.max_steer_left_deg if wheel < 50 else c.max_steer_right_deg) or c.max_steer_deg
                    line = lane.extra.get("path_floor") if lane.source == "dashes" and act == "drive" else None
                    dt = 1.0 / (cam.fps or 25.0)
                    learner.picture(line, (wheel - 50) / 50 * lock, keeper.speed * cfg.world_scale * dt,
                                    c.wheelbase, args.delay / dt)
                    c.pull_deg = learner.pull

                # safety: line lost for too long
                if lane.source in ("none", "memory") and race.state == "RUNNING":
                    lost_since = lost_since or time.time()
                    if time.time() - lost_since > LOST_STOP_S:
                        race.stop("Middle line lost")
                else:
                    lost_since = None
                if race.state == "RUNNING" and race.warming and time.time() - race.t_start > WARMUP_LIMIT_S:
                    race.stop("No map after the warm-up lap")
                if race.state == "RUNNING" and not race.warming and time.time() - race.t_start > race.seconds:
                    race.stop(f"Race time over ({race.seconds:.0f} s)", "ENDED")

                running = race.state == "RUNNING"
                if running and args.steps and step.get("back") and step["phase"] == "drive":
                    # backing up: reverse power = start power + turn power, opposite direction
                    amount = abs(cfg.throttle_start - cfg.throttle_stop) + max(cfg.turn_power, 10)
                    link.drive_raw(link.steer_byte(step["wheel"]), link.forward(-amount))
                    wheel, speed = step["wheel"], -1.0
                elif running and power is not None:
                    link.drive_raw(link.steer_byte(wheel), link.forward(power) if power else cfg.throttle_stop)
                    if power < 0:
                        speed = -1.0                             # rolling back
                elif running:
                    link.drive(wheel, throttle)
                else:
                    link.drive(50, 0)                            # keeps the heartbeat: stopped
                turn = odo.turn_rate(cam.fps or 25.0) if running else 0.0
                if running:
                    info.update(cm_s=100 * (keeper.real or 0.0), turn=turn)
                    chain = getattr(detector, "prev_chain", None) if lane.source == "dashes" else None
                    info["road"] = around.update(odo.move, np.array([c[:2] for c in chain], float) if chain else None,
                                                 getattr(detector, "_sides", []))
                errors = 0
            except Exception:                                 # one bad picture counts as a lost one, the race goes on
                errors += 1
                if errors > 5:
                    raise
                if errors == 1:
                    import traceback
                    traceback.print_exc()
                continue
            # everything slow (overlay, videos, phone picture) happens in the recorder's own thread
            recorder.add(frame, lane, wheel if running else 50, speed if running else 0, info, running,
                         t_frame, power, keeper.real)
            race.status = dict(wheel=round(wheel if running else 50), speed=round(speed if running else 0),
                               line=lane.source, frames=frame_no,
                               cm_s=round(100 * (keeper.real or 0)) if running else 0, turn=round(turn),
                               road={k: v if isinstance(v, str) else round(v, 1) for k, v in info["road"].items()}
                               if running and info.get("road") else None)
            if args.show and "picture" in shown:
                cv2.imshow("Amazing Race (SPACE start/stop, Q quit)", shown["picture"])
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord(" "):
                    race.stop() if race.state == "RUNNING" else race.start()
    except KeyboardInterrupt:
        pass
    except Exception:
        import traceback
        traceback.print_exc()                                # show the error, then stop safely
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", None)):
            if sig is not None:
                signal.signal(sig, signal.SIG_IGN)           # a 2nd Ctrl+C must not break the saving
        race.quit = True
        link.stop()                                          # stop the car first
        recorder.close()
        link.close()                                         # sends STOP several more times
        print("Car stopped.")
        os._exit(0)                                          # do not wait for the camera / web threads


if __name__ == "__main__":
    main()
