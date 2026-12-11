"""
SIMPLE controller (first version, kept for comparison): steers by the angle to a look-ahead
point measured in IMAGE pixels. It has no delay compensation, so with WiFi delay it zig-zags.
The default controller is controller.py.

Controller: turn the middle line into WHEEL and SPEED commands.

  wheel:  0% = full left, 50% = straight, 100% = full right
  speed:  0% = stop,  100% = max forward   (no reverse)

Idea (KISS -- "pure pursuit" with a PD flavour):
  * pick a LOOK-AHEAD point on the middle line (a bit up the image)
  * steer toward it: the angle between "straight ahead" and that point
  * add a little of the NEAR error (are we already off-centre?) and damping
  * speed: fast when we can see a long, straight road; slow in curves

Default gains were found by automatic search in the simulator with 150 ms delay
(see docs / training): they drive without leaving the road with or without delay.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from lane_detection import LaneResult


@dataclass
class ControllerConfig:
    look_y: float = 0.70       # look-ahead row (fraction of image height)
    camera_x: float = 0.50     # where "straight ahead" is in the image (0..1)
    kp: float = 0.3            # near (lateral) error gain
    ka: float = 0.8            # look-ahead angle gain
    full_lock_deg: float = 75  # image angle to the look-ahead point that means full lock
    kd: float = 0.6            # damping (fights oscillation caused by delay)
    max_speed: float = 85.0    # % on a long straight
    min_speed: float = 40.0    # % in the sharpest curve
    lost_speed: float = 20.0   # % while using the remembered line
    smooth_wheel: float = 0.0  # 0 = raw, 0.9 = very smooth (smoothing adds lag!)
    smooth_speed: float = 0.7


class Controller:
    def __init__(self, config: ControllerConfig | None = None):
        self.cfg = config or ControllerConfig()
        self.prev_err = 0.0
        self.wheel = 50.0
        self.speed = 0.0

    def update(self, lane: LaneResult) -> tuple[float, float, dict]:
        cfg = self.cfg
        W, H = lane.work_size
        info: dict = {}

        if lane.path is None:
            self.speed *= cfg.smooth_speed            # coast down to 0
            return self.wheel, self.speed, info

        cx, base_y = cfg.camera_x * W, H - 1
        near_x, _ = lane.path[0]
        tx, ty = lane.point_at(cfg.look_y * H)

        lateral = (near_x - cx) / (W / 2)                         # -1..1
        angle = math.atan2(tx - cx, max(1.0, base_y - ty))        # rad, + = right
        err = cfg.ka * angle / math.radians(cfg.full_lock_deg) + cfg.kp * lateral
        steer = float(np.clip(err + cfg.kd * (err - self.prev_err), -1, 1))
        self.prev_err = err

        # how much straight road do we see? (0..1)
        roi_h = H - lane.roi_y0
        visible = float(np.clip((base_y - lane.path[:, 1].min()) / roi_h, 0, 1))
        bend = min(1.0, abs(steer) * 1.0 + (1 - visible) * 0.5)
        target_speed = cfg.max_speed - (cfg.max_speed - cfg.min_speed) * bend
        if lane.source == "memory":
            target_speed = min(target_speed, cfg.lost_speed)

        self.wheel += (50 + 50 * steer - self.wheel) * (1 - cfg.smooth_wheel)
        self.speed += (target_speed - self.speed) * (1 - cfg.smooth_speed)
        self.wheel = float(np.clip(self.wheel, 0, 100))
        self.speed = float(np.clip(self.speed, 0, 100))
        info.update(target=(tx, ty), angle=angle, lateral=lateral, visible=visible)
        return self.wheel, self.speed, info
