"""
Simulator: track + car + camera + "real world" effects + lap timing.

Usage (same idea as a Gym environment):

    sim = Simulator()
    frame = sim.reset()
    while True:
        frame, info = sim.step(wheel, speed)    # wheel, speed in %

Every step is one camera frame (25 FPS by default = 0.04 s of simulated time).
"""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import Camera, CameraConfig
from .car import Car, CarConfig
from .track import Track, TrackConfig


@dataclass
class EffectsConfig:
    delay_ms: float = 0.0       # time between a frame and its command reaching the car
    noise: float = 0.0          # image noise strength (0 = off, ~6 = like the real camera)
    blur: bool = False          # motion blur that grows with speed
    brightness: float = 1.0     # overall light level (0.7 = dark room, 1.3 = bright)
    camera_look: bool = False   # cheap-camera look: dark corners, colour cast, JPEG compression


@dataclass
class SimConfig:
    fps: float = 25.0
    camera_forward_m: float = 0.05       # camera position, ahead of the rear axle
    respawn_after_offroad: bool = True   # put the car back on the road after leaving it
    track: TrackConfig = field(default_factory=TrackConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    car: CarConfig = field(default_factory=CarConfig)
    effects: EffectsConfig = field(default_factory=EffectsConfig)


@dataclass
class SimInfo:
    time: float = 0.0
    frame: int = 0
    lap: int = 0                 # completed laps
    lap_time: float = 0.0        # current lap so far
    last_lap: float | None = None
    best_lap: float | None = None
    lap_times: list = field(default_factory=list)
    offroad: bool = False        # off the road in this frame
    offroad_count: int = 0       # how many times the car left the road
    lateral: float = 0.0         # m from the middle line (+ = right)
    speed: float = 0.0           # m/s
    progress: float = 0.0        # 0..1 of the current lap


class Simulator:
    def __init__(self, config: SimConfig | None = None):
        self.cfg = config or SimConfig()
        self.camera = Camera(self.cfg.camera)
        self.set_track(self.cfg.track)
        self.car = Car(self.cfg.car)
        self.rng = np.random.default_rng(0)
        self.reset()

    # ------------------------------------------------------------------
    def set_track(self, track_cfg: TrackConfig) -> None:
        self.cfg.track = track_cfg
        self.track = Track(track_cfg)
        self.floor_color = tuple(int(v) for v in self.track.map[2, 2])
        if self.track.photo is not None:
            self.floor_color = (165, 180, 190)        # light tiled floor around a real mat

    def reset(self) -> np.ndarray:
        x, y, yaw = self.track.start_pose()
        # start a bit before the start line so the first crossing is not counted
        x -= math.cos(yaw) * 0.15
        y -= math.sin(yaw) * 0.15
        self.car.reset(x, y, yaw)
        self.info = SimInfo()
        self.idx, _ = self.track.locate(x, y)
        self._was_off = False
        self._half_done = False
        self._stuck = 0.0
        n_delay = int(round(self.cfg.effects.delay_ms / 1000 * self.cfg.fps))
        self.cmd_queue = collections.deque([(50.0, 0.0)] * n_delay)
        self.last_frame = self.render()
        return self.last_frame

    # ------------------------------------------------------------------
    def render(self) -> np.ndarray:
        c, car = self.cfg, self.car
        cx = car.x + math.cos(car.yaw) * c.camera_forward_m
        cy = car.y + math.sin(car.yaw) * c.camera_forward_m
        img = self.camera.render(self.track.map, self.track.cfg.mpp, cx, cy, car.yaw, self.floor_color)
        e = c.effects
        if e.blur and car.v > 0.2:
            k = int(min(9, 1 + car.v * 5)) | 1
            img = cv2.blur(img, (1, k))
        if e.brightness != 1.0:
            img = cv2.convertScaleAbs(img, alpha=e.brightness, beta=0)
        if e.noise > 0:
            noise = self.rng.normal(0, e.noise, img.shape[:2]).astype(np.int16)
            img = np.clip(img.astype(np.int16) + noise[..., None], 0, 255).astype(np.uint8)
        if e.camera_look:
            img = self._camera_look(img)
        return img

    # ------------------------------------------------------------------
    def _camera_look(self, img: np.ndarray) -> np.ndarray:
        """Dark corners, a slight blue cast and JPEG blocks, like the real toy camera."""
        if not hasattr(self, "_vignette"):
            H, W = img.shape[:2]
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            r2 = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
            v = 1.0 - 0.22 * np.clip(r2 / 2, 0, 1)
            self._vignette = (np.dstack([v * 1.04, v * 1.0, v * 0.95])).astype(np.float32)
        img = np.clip(img.astype(np.float32) * self._vignette, 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 55])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)

    # ------------------------------------------------------------------
    def step(self, wheel: float, speed: float) -> tuple[np.ndarray, SimInfo]:
        dt = 1.0 / self.cfg.fps
        # command delay (WiFi + video latency)
        self.cmd_queue.append((wheel, speed))
        w, s = self.cmd_queue.popleft()

        for _ in range(4):                                  # 4 physics sub-steps per frame
            self.car.step(w, s, dt / 4)

        info = self.info
        info.time += dt
        info.frame += 1
        info.lap_time += dt
        info.speed = self.car.v

        # where are we on the track?
        prev_idx = self.idx
        self.idx, lat = self.track.locate(self.car.x, self.car.y, hint=self.idx)
        n = len(self.track.center)
        info.lateral = lat
        info.progress = self.idx / n

        # off-road: a wheel is past the middle of a side line
        limit = self.track.cfg.road_width / 2 - self.car.cfg.width / 2 + self.track.cfg.line_width
        info.offroad = abs(lat) > limit
        if info.offroad and not self._was_off:
            info.offroad_count += 1
        self._was_off = info.offroad
        # stuck off the road (stopped for 1 s) -> put back, like a person lifting it back in a race
        self._stuck = (self._stuck + dt) if (info.offroad and self.car.v < 0.05) else 0.0
        if self.cfg.respawn_after_offroad and info.offroad and (abs(lat) > limit + 0.08 or self._stuck > 1.0):
            self._respawn()
            self._stuck = 0.0

        # lap counting: must pass the half-way point, then cross the start line forward
        if 0.4 < info.progress < 0.6:
            self._half_done = True
        if self._half_done and prev_idx > n * 0.9 and self.idx < n * 0.1:
            info.lap += 1
            info.last_lap = info.lap_time
            info.lap_times.append(info.lap_time)
            info.best_lap = min(info.lap_times)
            info.lap_time = 0.0
            self._half_done = False

        self.last_frame = self.render()
        return self.last_frame, info

    def _respawn(self) -> None:
        """Put the car back on the middle line, pointing along the road, stopped."""
        x, y = self.track.center[self.idx]
        tx, ty = self.track.tangent[self.idx]
        self.car.reset(float(x), float(y), math.atan2(ty, tx))

    # ------------------------------------------------------------------
    def top_view(self, trail=None, size_h: int = 478) -> np.ndarray:
        """Top-down picture with the car, its view cone and its trail."""
        m = self.track.map.copy()
        mpp = self.track.cfg.mpp
        P = lambda x, y: (int(x / mpp), int(y / mpp))
        if trail is not None and len(trail) > 1:
            pts = (np.asarray(trail) / mpp).astype(np.int32)
            cv2.polylines(m, [pts], False, (255, 140, 0), 5, cv2.LINE_AA)
        # start / finish line (only on the top view, not on the floor the camera sees)
        t = self.track
        a = t.center[0] - t.normal[0] * t.cfg.road_width * 0.7
        b = t.center[0] + t.normal[0] * t.cfg.road_width * 0.7
        cv2.line(m, P(*a), P(*b), (0, 0, 220), 6, cv2.LINE_AA)
        car = self.car
        L = 0.12
        cx, cy = P(car.x, car.y)
        for a in (-0.9, 0.9):
            cv2.line(m, (cx, cy), P(car.x + 3 * L * math.cos(car.yaw + a), car.y + 3 * L * math.sin(car.yaw + a)),
                     (0, 0, 255), 3, cv2.LINE_AA)
        cv2.arrowedLine(m, (cx, cy), P(car.x + L * math.cos(car.yaw), car.y + L * math.sin(car.yaw)),
                        (0, 0, 255), 9, cv2.LINE_AA, tipLength=0.4)
        cv2.circle(m, (cx, cy), 13, (0, 0, 255) if not self.info.offroad else (0, 200, 255), -1, cv2.LINE_AA)
        w = int(m.shape[1] * size_h / m.shape[0])
        return cv2.resize(m, (w, size_h), interpolation=cv2.INTER_AREA)
