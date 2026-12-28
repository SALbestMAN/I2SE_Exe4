"""Small helpers for the tests: a drawn track, a car that follows it, and a car link that only writes things down."""

from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from lane_detection import LaneResult      # noqa: E402

CM = 0.0186                                # one real centimetre in the units of the program


def bean_track(length_cm: float = 315.0) -> np.ndarray:
    """A closed line with left and right bends, a point about every centimetre."""
    a = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    r = 1.0 + 0.22 * np.cos(2 * a) + 0.10 * np.sin(3 * a)
    p = np.c_[r * np.cos(a), 0.7 * r * np.sin(a)]
    way = np.r_[0, np.cumsum(np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T))]
    p *= length_cm * CM / way[-1]
    n = int(length_cm)
    want = np.linspace(0, way[-1], n, endpoint=False)
    p = np.vstack([p, p[:1]])
    return np.c_[np.interp(want, way, p[:, 0]), np.interp(want, way, p[:, 1])]


def drive_on(track, laps: float, step_cm: float = 1.6, noise: float = 0.0, seed: int = 1):
    """The car follows the line. Gives for every picture: how the floor moved, the line in front of
    the camera, the step in program units and the laps really driven."""
    rng = np.random.default_rng(seed)
    n = len(track)
    unit = np.hypot(*np.diff(track, axis=0).T).mean()
    ring = np.vstack([track] * 3)
    before = None
    for k in range(int(laps * n * unit / (step_cm * CM))):
        s = k * step_cm * CM / unit
        i = int(s) % n
        here = track[i] + (track[(i + 1) % n] - track[i]) * (s % 1)
        d = track[(i + 3) % n] - track[i - 3]
        yaw = np.arctan2(d[1], d[0])
        move = None
        if before is not None:
            turn = (yaw - before[1] + np.pi) % (2 * np.pi) - np.pi
            gone = here - before[0]
            c0, s0 = np.cos(before[1]), np.sin(before[1])
            old = np.array([gone[0] * c0 + gone[1] * s0, -gone[0] * s0 + gone[1] * c0])
            turn = turn / 1.1 + rng.normal(0, noise)      # the real odometry measures too few degrees
            c, q = np.cos(turn), np.sin(turn)
            R = np.array([[c, q], [-q, c]])
            move = np.c_[R, -R @ old]
        before = (here, yaw)
        d = ring[i + n + 4:i + n + 36:4] - here
        c, q = np.cos(yaw), np.sin(yaw)
        line = np.c_[d[:, 0] * c + d[:, 1] * q, -d[:, 0] * q + d[:, 1] * c]
        yield move, line, step_cm * CM, s / n


def seen_line(to_the_side_cm: float = 0.0, bend: float = 0.0) -> LaneResult:
    """What the detector gives for a line in front of the car (+ = to the right)."""
    from geometry import real_camera
    ahead = np.linspace(0.15, 0.9, 24)
    right = to_the_side_cm * CM + bend * ahead ** 2 / 2
    size = (424, 239)
    x, y = real_camera().from_ground(ahead, right, *size)
    return LaneResult(True, "dashes", np.c_[x, y], size)


class NoteLink:
    """In place of the car: keeps every command."""

    def __init__(self):
        self.sent = []

    def steer_byte(self, wheel):
        return wheel

    def forward(self, steps):
        return 128 + steps

    def drive_raw(self, steer, throttle):
        self.sent.append((steer, throttle))


def simulated_car(track="oval"):
    """The simulator with the camera of the real car."""
    from geometry import real_camera
    from sim import camera, simulator
    from sim.track import TrackConfig
    s = simulator.Simulator(simulator.SimConfig(track=TrackConfig(name=track)))
    c = real_camera()
    s.camera = camera.Camera(camera.CameraConfig(width=424, height=239, height_m=c.height_m, hfov_deg=c.hfov_deg,
                                                 horizon=c.horizon, distortion=c.distortion))
    return s
