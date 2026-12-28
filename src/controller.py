"""
Controller: turn the middle line into WHEEL and SPEED commands.

  wheel:  0% = full left, 50% = straight, 100% = full right
  speed:  0% = stop,  100% = max forward   (no reverse)

How it works (KISS, but in real units):

1. FLOOR COORDINATES. The middle line found in the image is converted to points on
   the floor in metres (forward, right), using the camera geometry. Working in metres
   instead of pixels makes steering smooth: near the horizon a few pixels are a lot of
   metres, and pixel-angles jump around.

2. DELAY COMPENSATION. Video and commands travel over WiFi, so the picture is old and
   the next command arrives late. The controller remembers the commands that were sent
   but have not reached the car yet, predicts where the car will be when the new
   command arrives, and steers from THAT position. Without this the car reacts late,
   overshoots and zig-zags.

3. PURE PURSUIT. Pick the point on the middle line that is `lookahead` metres ahead
   of the predicted position and steer on the circle that passes through it.
   The look-ahead grows with speed (look further when going faster).

4. SPEED. Two limits, the smaller one wins:
     * curve limit:      v <= sqrt(a_lat / curvature)      (don't skid out of turns)
     * visibility limit: v <= sqrt(2 * a_brake * distance)  (be able to stop / turn
                         within the road we can actually see - the camera is very low)

The car values (wheelbase, steering limit, top speed, delay) must match the real car.
The measured values are in docs/simulation.md, section 6. The real car itself drives with
controller_simple.py.
"""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass

import numpy as np

from geometry import CameraGeometry
from lane_detection import LaneResult


@dataclass
class ControllerConfig:
    # --- the car (must match the real car) ---
    wheelbase: float = 0.084      # m  (real car, simulator units; see sim/car.py)
    max_steer_deg: float = 20.5   # wheel angle at Wheel = 0% / 100%
    max_speed_ms: float = 1.36    # m/s at Speed = 100%
    speed_tau: float = 0.25       # s, how fast the car reaches the commanded speed
    latency_s: float = 0.12       # s, picture age + time for a command to reach the car
    camera_forward_m: float = 0.05  # camera position ahead of the rear axle
    fps: float = 25.0
    # --- driving style: TRAINED in the simulator (src/train.py --boards-only: 3 real boards, real car, car detector) ---
    lookahead_min: float = 0.08   # m, look-ahead when slow
    lookahead_per_ms: float = 0.119  # extra look-ahead per m/s of speed
    lookahead_curve: float = 1.899  # shorten the look-ahead in turns: Ld / (1 + this * curvature)
    a_lat: float = 0.8            # m/s^2, allowed sideways acceleration in turns
    a_brake: float = 2.114          # m/s^2, how hard we assume the car can slow down
    min_speed: float = 12.0       # % never slower than this while driving (car must keep moving)
    max_speed: float = 93.19      # %
    lost_speed: float = 15.0      # % while using the remembered line
    speed_up_rate: float = 5.276    # % per frame, how fast speed may increase (smooth acceleration)
    wheel_rate: float = 21.495      # % per frame, max steering change (protects from single bad frames)
    edge_turn_speed: float = 39.375 # % speed when the road leaves the image to the side (sharp turn)


class Controller:
    def __init__(self, config: ControllerConfig | None = None, camera: CameraGeometry | None = None):
        self.cfg = c = config or ControllerConfig()
        self.cam = camera or CameraGeometry()
        n = max(0, int(round(c.latency_s * c.fps)))
        self.pending = collections.deque([(50.0, 0.0)] * n, maxlen=max(1, n))  # commands not yet applied
        self.n_pending = n
        self.v_est = 0.0          # estimated real speed (m/s)
        self.wheel = 50.0
        self.speed = 0.0

    # ------------------------------------------------------------------
    def _predict(self):
        """Where will the car be when the next command arrives?
        Returns (x, y, heading, speed) relative to where the picture was taken."""
        c = self.cfg
        x = y = h = 0.0
        v = self.v_est
        dt = 1.0 / c.fps
        for wheel, speed in list(self.pending)[: self.n_pending]:
            steer = math.radians((wheel - 50) / 50 * c.max_steer_deg)
            v += (speed / 100 * c.max_speed_ms - v) * min(1.0, dt / c.speed_tau)
            x += v * math.cos(h) * dt
            y += v * math.sin(h) * dt
            h += v / c.wheelbase * math.tan(steer) * dt
        return x, y, h, v

    @staticmethod
    def _arc_length(pts):
        d = np.r_[0.0, np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))]
        return d

    # ------------------------------------------------------------------
    def update(self, lane: LaneResult) -> tuple[float, float, dict]:
        c = self.cfg
        info: dict = {}
        dt = 1.0 / c.fps

        if lane.path is None:
            target_wheel, target_speed = self.wheel, 0.0
        else:
            W, H = lane.work_size
            fwd, right = self.cam.to_ground_from(lane.path[:, 0], lane.path[:, 1], W, H)
            ok = np.isfinite(fwd) & (fwd < 2.5)
            pts = np.stack([fwd[ok] + c.camera_forward_m, right[ok]], 1)   # rear-axle frame
            if len(pts) < 3:
                target_wheel, target_speed = self.wheel, c.lost_speed
            else:
                # 1) move the path into the frame of the PREDICTED car position
                px, py, ph, pv = self._predict()
                cs, sn = math.cos(ph), math.sin(ph)
                rel = pts - (px, py)
                loc = np.stack([rel[:, 0] * cs + rel[:, 1] * sn, -rel[:, 0] * sn + rel[:, 1] * cs], 1)
                # keep the line in order from the first point in front of the car
                # (in a U-turn the line bends sideways and back - those points must stay)
                front = np.flatnonzero(loc[:, 0] > 0.02)
                ahead = loc[front[0]:] if len(front) else loc[-2:]
                if len(ahead) < 2:
                    ahead = loc[-2:]

                # 2) pure pursuit on the look-ahead point
                k_prev = getattr(self, "_k_path", 0.0)
                Ld = (c.lookahead_min + c.lookahead_per_ms * max(pv, self.v_est)) / (1 + c.lookahead_curve * k_prev)
                Ld = max(Ld, 0.12)
                s = self._arc_length(ahead)
                # the look-ahead point: the first point of the line that is at least Ld away from
                # the (predicted) car - measured straight, not along the line. Measuring along the
                # line from its first point picked targets right beside the car when the predicted
                # position was close to the line, and the steering jumped from side to side.
                r = np.hypot(ahead[:, 0], ahead[:, 1])
                far = np.flatnonzero(r >= Ld)
                if len(far) and far[0] > 0:
                    j = far[0]
                    t = (Ld - r[j - 1]) / max(r[j] - r[j - 1], 1e-6)
                    tx, ty = ahead[j - 1] + np.clip(t, 0, 1) * (ahead[j] - ahead[j - 1])
                elif len(far):
                    tx, ty = ahead[0]
                else:
                    # The camera sees less road than the look-ahead (tight turn, very low camera).
                    # Continue the line past its end, keeping the way it is bending.
                    tx, ty = self._extend(ahead, s, Ld)
                dist = math.hypot(tx, ty)
                alpha = math.atan2(ty, tx)
                curvature = 2 * math.sin(alpha) / max(dist, 1e-3)
                steer = math.atan(c.wheelbase * curvature)
                target_wheel = 50 + 50 * steer / math.radians(c.max_steer_deg)

                # 3) speed: curve limit and visibility limit
                visible = float(s[-1])
                self._k_path = self._path_curvature(ahead)
                k = max(abs(curvature), self._k_path)
                v_curve = math.sqrt(c.a_lat / max(k, 1e-3))
                v_vis = math.sqrt(2 * c.a_brake * max(visible - 0.08, 0.0))
                v_target = min(v_curve, v_vis, c.max_speed / 100 * c.max_speed_ms)
                target_speed = max(c.min_speed, v_target / c.max_speed_ms * 100)
                # The road leaves the camera view to the SIDE before the look-ahead distance:
                # this is a sharp turn (U-turn). Turn fully that way and slow down, like a driver would.
                end_u = lane.path[-1, 0] / W
                if visible < Ld and (end_u < 0.06 or end_u > 0.94):
                    target_wheel = 0.0 if end_u < 0.5 else 100.0
                    target_speed = min(target_speed, c.edge_turn_speed)
                    info["sharp_turn"] = True
                if lane.source == "memory":
                    target_speed = min(target_speed, c.lost_speed)
                info.update(target=self._to_image(tx, ty, px, py, ph, W, H), lookahead=Ld,
                            visible_m=visible, v_curve=v_curve, v_vis=v_vis)

        # smooth limits: steering cannot jump wildly from one bad frame, speed ramps up
        self.wheel += float(np.clip(target_wheel - self.wheel, -c.wheel_rate, c.wheel_rate))
        self.wheel = float(np.clip(self.wheel, 0, 100))
        if target_speed > self.speed:
            self.speed = min(target_speed, self.speed + c.speed_up_rate)
        else:
            self.speed = target_speed                     # slowing down is allowed at once
        self.speed = float(np.clip(self.speed, 0, 100))

        # remember the command (it reaches the car later) and update the speed estimate
        if self.n_pending:
            self.pending.append((self.wheel, self.speed))
            applied = self.pending[0]
        else:
            applied = (self.wheel, self.speed)
        self.v_est += (applied[1] / 100 * c.max_speed_ms - self.v_est) * min(1.0, dt / c.speed_tau)
        return self.wheel, self.speed, info

    @staticmethod
    def _extend(pts, s, Ld):
        """Point Ld metres along the line, continuing past its visible end on a circle with
        the same bend as the last part of the line."""
        if len(pts) < 4:
            return float(pts[-1][0]), float(pts[-1][1])
        n = max(1, min(len(pts) // 4, (len(pts) - 1) // 2))
        p_end = pts[-1]
        d1 = pts[-1] - pts[-1 - n]
        d0 = pts[-1 - n] - pts[max(0, len(pts) - 1 - 2 * n)]
        h1 = math.atan2(d1[1], d1[0])
        h0 = math.atan2(d0[1], d0[0])
        seg = max(s[-1] - s[max(0, len(s) - 1 - n)], 1e-3)
        k = (math.atan2(math.sin(h1 - h0), math.cos(h1 - h0))) / seg     # signed bend (1/m)
        rest = Ld - s[-1]
        x, y, h = float(p_end[0]), float(p_end[1]), h1
        steps = 10
        for _ in range(steps):
            h += k * rest / steps
            x += math.cos(h) * rest / steps
            y += math.sin(h) * rest / steps
        return x, y

    @staticmethod
    def _path_curvature(pts) -> float:
        """How sharp is the turn ahead (1/m)? Two estimates, the larger one wins:
          * a smooth curve fitted to the line (good for gentle curves, ignores small jumps)
          * total change of direction divided by the distance (works in U-turns, where the
            line goes sideways and back and cannot be fitted as a function of 'forward')."""
        if len(pts) < 6:
            return 0.0
        s = np.r_[0.0, np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))]
        k_fit = 0.0
        near = pts[s < 1.0]
        if len(near) >= 6 and np.ptp(near[:, 0]) > 0.15:
            a, b, _ = np.polyfit(near[:, 0], near[:, 1], 2)
            xs = np.linspace(near[:, 0].min(), near[:, 0].max(), 8)
            k_fit = float(np.max(np.abs(2 * a) / (1 + (2 * a * xs + b) ** 2) ** 1.5))
        # direction at the start and at the end of the visible line (averaged over a few points)
        n = max(2, len(pts) // 5)
        d0 = pts[n] - pts[0]
        d1 = pts[-1] - pts[-1 - n]
        turn = abs(np.arctan2(d0[0] * d1[1] - d0[1] * d1[0], d0[0] * d1[0] + d0[1] * d1[1]))
        k_turn = float(turn / max(s[-1], 0.1))
        return max(k_fit, k_turn)

    # ------------------------------------------------------------------
    def _to_image(self, tx, ty, px, py, ph, W, H):
        """Look-ahead point back into work-image pixels (only for drawing the overlay)."""
        c = self.cfg
        cs, sn = math.cos(ph), math.sin(ph)
        gx = px + tx * cs - ty * sn - c.camera_forward_m          # camera frame
        gy = py + tx * sn + ty * cs
        if gx <= 1e-3:
            return (W / 2, H - 1)
        cam = self.cam
        xd, yd = gy / gx, cam.height_m / gx                       # undistorted ray
        # approximate inverse of the barrel distortion (2 iterations)
        xu, yu = xd, yd
        for _ in range(2):
            r2 = (xu ** 2 + yu ** 2) / ((cam.width / 2 / cam.f) ** 2)
            xu, yu = xd / (1 + cam.distortion * r2), yd / (1 + cam.distortion * r2)
        u = xu * cam.f + cam.width / 2
        v = yu * cam.f + cam.horizon * cam.height
        return (u * W / cam.width, v * H / cam.height)
