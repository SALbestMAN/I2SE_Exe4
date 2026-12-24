"""
SIMPLE controller (the default for the real car): steer by where the dashed line is IN THE
PICTURE. No metres, no camera model, no delay prediction - so nothing that has to be measured
on the car can be wrong.

  wheel:  0% = full left, 50% = straight, 100% = full right
  speed:  0% = stop,  100% = max forward   (no reverse)

How it steers (a PD controller on two points of the line):
  * NEAR point: where the line is at the bottom of the picture  -> are we on the line?
  * FAR point:  where the line is higher up in the picture       -> where is it going?
  * steer = kp * near offset + ka * far offset + kd * (change since last frame)
  * the line leaves the picture to one side (sharp turn)        -> full lock to that side

How it chooses the speed:
  * straight line, seen far ahead      -> fast  (max_speed)
  * the line bends, or we steer hard   -> slow  (min_speed)
  * it slows down BEFORE the turn (it sees the far part bend) and speeds up gently after it.

The numbers below were tuned automatically (CMA-ES, training/simple_controller.json) in the
simulator on the three real boards (pink "11", pink "4", white "#1") with the real car model
and 0.1 s delay. max_speed is replaced by --max-speed of run_car.py (the straight-line speed).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lane_detection import LaneResult


@dataclass
class ControllerConfig:
    near_y: float = 0.9       # near row (fraction of picture height, 1 = bottom)
    far_y: float = 0.589        # far row
    camera_x: float = 0.50     # where "straight ahead" is in the picture (0..1)
    kp: float = 1.195            # near offset gain
    ka: float = 3.0            # far offset gain
    kd: float = 0.203            # damping (fights zig-zag caused by delay)
    bend_gain: float = 3.277     # how strongly a bend of the line slows the car
    max_speed: float = 35.0    # % on a straight
    min_speed: float = 15.0    # % in the sharpest turn
    lost_speed: float = 15.0   # % while using the remembered line
    speed_up: float = 1.0      # % per frame: accelerate gently after a turn
    slow_down: float = 17.815    # % per frame: brake quickly before a turn
    outside: float = 0.0       # before a turn, move to the OUTSIDE of the road (more room to turn);
                               # the road may be used up to the solid lines, not only the dashed line
    # --- "floor" mode: steer by where the line is ON THE FLOOR (camera model), not in pixels.
    # A line 2 cm to the side then gives a small correction, not full lock.
    floor_mode: bool = True
    wide_turn: float = 0.0      # metres: before a turn swing to the OUTSIDE, in the turn cut to the inside
    turn_split: float = 0.15    # metres: 'soon' part / 'later' part of the line for wide_turn
    turn_end: float = 0.35
    turn_full_deg: float = 60.0  # this much turn ahead = full shift to the outside
    look_ahead: float = 0.25   # metres (simulator scale; /1.86 = real cm) to the aim point
    wheelbase: float = 0.084   # simulator scale
    max_steer_deg: float = 20.5  # full lock (run_car.py scales it with steer_span)
    wheel_rate: float = 25.0   # % per frame: max steering change (one bad frame cannot swing the wheel)


class Controller:
    def __init__(self, config: ControllerConfig | None = None, camera=None):
        self.cfg = config or ControllerConfig()
        self.prev_err = 0.0
        self.wheel = 50.0
        self.speed = 0.0

    @staticmethod
    def _x_at(path: np.ndarray, y: float) -> float | None:
        """x of the line at picture row y (None if the line does not reach that row)."""
        ys, xs = path[:, 1], path[:, 0]
        for i in range(len(path) - 1):
            y0, y1 = ys[i], ys[i + 1]
            if (y0 - y) * (y1 - y) <= 0 and y0 != y1:
                return float(xs[i] + (y - y0) / (y1 - y0) * (xs[i + 1] - xs[i]))
        return None

    def update(self, lane: LaneResult) -> tuple[float, float, dict]:
        c = self.cfg
        info: dict = {}
        if lane.path is None or len(lane.path) < 2:
            self.speed = max(0.0, self.speed - c.slow_down)     # line lost: stop, keep the wheel
            return self.wheel, self.speed, info

        W, H = lane.work_size
        path = lane.path
        if c.floor_mode:
            return self._floor(lane, info)
        cx, half = c.camera_x * W, W / 2
        near_y = max(c.near_y * H, float(path[:, 1].min()))
        far_y = max(c.far_y * H, float(path[:, 1].min()))

        nx = self._x_at(path, near_y)
        if nx is None:
            nx = float(path[0, 0])                    # line starts above the near row
        fx = self._x_at(path, far_y)
        end_x = float(path[-1, 0])
        if fx is None:
            fx = end_x                                # line does not reach far: use its end
        near = (nx - cx) / half                       # -1 .. 1, + = line is to the right
        far = (fx - cx) / half
        # a turn ahead (far point away from near point): aim to keep the dashed line on the
        # inside of the turn, i.e. drive on the outer half of the road
        turn = float(np.clip((far - near) * 2.0, -1, 1))
        err = c.kp * (near - c.outside * turn) + c.ka * far
        # line runs out of the picture to one side = sharp turn that way
        edge = min(end_x, W - end_x) < 0.03 * W and abs(end_x - cx) > 0.3 * W
        if edge:
            err = np.sign(end_x - cx) * max(abs(err), 1.0)
        steer = float(np.clip(err + c.kd * (err - self.prev_err), -1, 1))
        self.prev_err = err
        self.wheel += float(np.clip(50.0 + 50.0 * steer - self.wheel, -c.wheel_rate, c.wheel_rate))

        # speed: slow when the line bends (far point away from near point) or we steer hard
        bend = abs(far - near) * c.bend_gain + 0.5 * abs(steer) + (0.5 if edge else 0.0)
        target = c.max_speed - (c.max_speed - c.min_speed) * min(1.0, bend)
        if lane.source == "memory":
            target = min(target, c.lost_speed)
        step = c.speed_up if target > self.speed else c.slow_down
        self.speed += float(np.clip(target - self.speed, -step, step))
        self.speed = float(np.clip(self.speed, 0, 100))
        info.update(target=(fx, far_y), near=near, far=far, bend=bend)
        return self.wheel, self.speed, info

    def _floor(self, lane: LaneResult, info: dict):
        """Pure pursuit on the floor: aim at the point of the line look_ahead metres away."""
        c = self.cfg
        from geometry import CameraGeometry
        cam = getattr(self, "_cam", None) or CameraGeometry()
        self._cam = cam
        W, H = lane.work_size
        fw, rt = cam.to_ground_from(lane.path[:, 0], lane.path[:, 1], W, H)
        ok = np.isfinite(fw) & np.isfinite(rt) & (fw > 0)
        if ok.sum() < 2:
            self.speed = max(0.0, self.speed - c.slow_down)
            return self.wheel, self.speed, info
        fw, rt = fw[ok], rt[ok]
        d = np.hypot(fw, rt)
        k = int(np.argmax(d >= c.look_ahead)) if (d >= c.look_ahead).any() else len(d) - 1
        f, r = float(fw[k]), float(rt[k])
        if c.wide_turn > 0 and len(fw) >= 3:
            # how much the line turns soon (0-15 cm) and later (15-35 cm); + = to the right
            hd = np.unwrap(np.arctan2(np.diff(rt), np.diff(fw)))
            s = d[1:]
            def turn(a, b):
                m = (s >= a) & (s < b)
                return float(hd[m][-1] - hd[m][0]) if m.sum() >= 2 else 0.0
            # stay on the OUTSIDE of the road while the line ahead turns (bigger circle = a turn
            # the car can actually make); back to the middle when the line is straight again
            ahead = turn(0.0, c.turn_end)
            shift = -c.wide_turn * float(np.clip(ahead / np.radians(c.turn_full_deg), -1, 1))
            r += shift                                   # left turn ahead -> aim more to the right
            info["shift"] = shift
        curv = 2.0 * r / max(f * f + r * r, 1e-4)            # + = turn right
        ang = np.degrees(np.arctan(curv * c.wheelbase))
        target_w = 50.0 + 50.0 * float(np.clip(ang / c.max_steer_deg, -1, 1))
        self.wheel += float(np.clip(target_w - self.wheel, -c.wheel_rate, c.wheel_rate))
        # speed: slow where the line bends (curvature of the aim) - full speed on straights
        bend = min(1.0, abs(curv) * 0.12 / 0.7)              # ~1 at the board's tightest turn
        target = c.max_speed - (c.max_speed - c.min_speed) * bend
        if lane.source == "memory":
            target = min(target, c.lost_speed)
        step = c.speed_up if target > self.speed else c.slow_down
        self.speed = float(np.clip(self.speed + np.clip(target - self.speed, -step, step), 0, 100))
        u, v = cam.from_ground(np.array([f]), np.array([r]), W, H)
        info.update(target=(float(u[0]), float(v[0])), curv=curv)
        return self.wheel, self.speed, info
