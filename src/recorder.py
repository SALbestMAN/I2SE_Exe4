"""
Recorder: draws the overlay, writes the two videos and commands.csv, and makes the picture for the
phone page - in its own thread. Encoding video is slow; done inside the driving loop it would delay
every steering command. If the computer cannot keep up, pictures are left out of the recording,
the driving is never slowed down.

One folder per run: original.mp4, overlay.mp4, commands.csv (time, frame, wheel, speed) and
debug.csv (what the motor got, the estimated speed and turning, the lap on the map, where the car is on the road, for finding problems afterwards), run.json
(track colour and speeds of this run).
"""

from __future__ import annotations

import csv
import json
import os
import queue
import threading
from datetime import datetime

import cv2

from overlay import draw_overlay


class Recorder:
    def __init__(self, folder: str, fps: float, on_picture=None):
        self.folder, self.fps, self.on_picture = folder, fps, on_picture
        self.jobs: queue.Queue = queue.Queue(maxsize=45)
        self.files = None
        self.about = {}                                  # settings of this run, saved as run.json
        self.result = {}                                 # what came out: laps, when the race time began
        self.t0 = 0.0
        self.n = self.left_out = 0
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    # -- called by the driving loop: returns at once
    def add(self, frame, lane, wheel, speed, info, running, t, power=None, real=None) -> None:
        try:
            self.jobs.put_nowait((frame, lane, wheel, speed, info, running, t, power, real))
        except queue.Full:
            self.left_out += 1

    def close(self) -> None:
        """Write everything that is still waiting, then finish the files."""
        self.jobs.put(None)
        self.thread.join(timeout=15)

    # -- the thread
    def _loop(self) -> None:
        while True:
            job = self.jobs.get()
            if job is None:
                self._finish()
                return
            try:
                self._write(*job)
            except Exception as e:                       # a full disk must not stop the car
                print("Recording problem:", e)

    def _write(self, frame, lane, wheel, speed, info, running, t, power, real) -> None:
        top = frame.shape[0] // 2                        # the top half of the picture is not needed
        show = self.jobs.empty()                         # the page only needs the newest picture
        if not running:
            self._finish()
            if not show:
                return
        vis = draw_overlay(frame, lane, wheel, speed, info, crop_top=top)
        if running:
            if self.files is None:
                self._start(frame.shape[1], frame.shape[0] - top, t)
            self.files[0].write(frame[top:])
            self.files[1].write(vis)
            sec = f"{t - self.t0:.3f}"
            self.files[3].writerow([sec, self.n, f"{wheel:.1f}", f"{speed:.1f}"])
            road = (info or {}).get("road") or {}
            self.files[5].writerow([sec, self.n, lane.source, "" if power is None else power,
                                    "" if real is None else f"{100 * real:.1f}", f"{(info or {}).get('turn', 0.0):.0f}", (info or {}).get("lap", ""),
                                    *(f"{road[k]:.1f}" if k in road else "" for k in ("position", "left", "right", "angle")),
                                    road.get("ahead", "")])
            self.n += 1
            if self.n % 25 == 0:                         # nothing is lost if the program is killed
                self.files[2].flush()
                self.files[4].flush()
        if show and self.on_picture:
            self.on_picture(cv2.resize(vis, (640, int(640 * vis.shape[0] / vis.shape[1]))))

    def _start(self, w: int, h: int, t: float) -> None:
        self.dir = os.path.join(self.folder, "car_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.dir, exist_ok=True)
        code = cv2.VideoWriter_fourcc(*"mp4v")
        video = [cv2.VideoWriter(os.path.join(self.dir, n), code, self.fps, (w, h))
                 for n in ("original.mp4", "overlay.mp4")]
        with open(os.path.join(self.dir, "run.json"), "w") as f:
            json.dump(self.about, f)
        self.started_with, self.result = dict(self.about), {}
        f1 = open(os.path.join(self.dir, "commands.csv"), "w", newline="")
        f2 = open(os.path.join(self.dir, "debug.csv"), "w", newline="")
        w1, w2 = csv.writer(f1), csv.writer(f2)
        w1.writerow(["time", "frame", "wheel", "speed"])
        w2.writerow(["time", "frame", "seen", "motor_steps", "real_cm_s", "turn_deg_s", "lap",
                     "from_middle_cm", "to_left_cm", "to_right_cm", "angle_deg", "ahead"])
        self.files, self.n, self.left_out, self.t0 = (*video, f1, w1, f2, w2), 0, 0, t
        print(f"Recording to {self.dir}")

    def _finish(self) -> None:
        if self.files:
            self.files[0].release()
            self.files[1].release()
            self.files[2].close()
            self.files[4].close()
            self.files = None
            try:
                with open(os.path.join(self.dir, "run.json"), "w") as f:
                    json.dump(dict(self.started_with, **self.result), f)
            except OSError as e:
                print("Recording problem:", e)
            extra = f", {self.left_out} left out" if self.left_out else ""
            print(f"Saved: {self.dir}  ({self.n} frames{extra})")
