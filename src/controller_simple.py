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
    speed_up: float = 2.5      # % per frame: accelerate after a turn (from 30% to 90% in one second)
    slow_down: float = 17.815    # % per frame: brake quickly before a turn
    outside: float = 0.0       # before a turn, move to the OUTSIDE of the road (more room to turn);
                               # the road may be used up to the solid lines, not only the dashed line
    # --- "floor" mode: steer by where the line is ON THE FLOOR (camera model), not in pixels.
    # A line 2 cm to the side then gives a small correction, not full lock.
    floor_mode: bool = True
    delay_s: float = 0.0        # camera + car delay to predict away (measured on the real car: ~0.45 s)
    fps: float = 25.0
    max_speed_ms: float = 1.36  # simulator m/s at speed 100%
    speed_scale: float = 0.3    # real speed / model speed (run_car.py measures it with the camera)
    wide_turn: float = 0.0      # metres: before a turn swing to the OUTSIDE, in the turn cut to the inside
    turn_in: float = 1.0        # 0 = stay outside during the whole turn, 1+ = cut to the inside
    turn_split: float = 0.15    # metres: 'soon' part / 'later' part of the line for wide_turn
    turn_end: float = 0.35
    turn_full_deg: float = 60.0  # this much turn ahead = full shift to the outside
    look_ahead: float = 0.20  # metres (simulator scale; /1.86 = real cm) to the aim point
    look_time: float = 0.4     # seconds: look this much further for each m/s above look_from. A fast
                               # car that aims close swings left and right around the line
    look_smooth: float = 0.25  # 1 = the aim distance follows every picture at once
    look_from: float = 0.54    # simulator m/s (speed 40%)
    wheelbase: float = 0.084   # simulator scale
    max_steer_deg: float = 20.5  # full lock (run_car.py scales it with steer_span)
    max_steer_left_deg: float = 0.0   # 0 = same as max_steer_deg (measured: left can be weaker)
    max_steer_right_deg: float = 0.0
    blind_m: float = 0.20      # metres driven without seeing the line before stopping
    camera_ahead: float = 0.045  # metres (simulator scale): the camera sits this far ahead of the back wheels
    pull_deg: float = 0.0      # the car pulls to the right this much with the wheel at 50% (- = to the
                               # left); learned while driving by car_learner.py
    plan: bool = True          # try many ways to steer in its head and take the best one (False = aim at one point)
    brake_early: float = 0.9   # how much a corner further ahead slows the car (0 = only the aim point counts)
    plan_speed: float = 1.7    # simulator m/s (90 cm/s): from here on only the aim point is used. (With 1.2 the
                               # car stayed 5 cm beside the line on every fast part)
    plan_far: float = 0.65     # metres (simulator scale) looked ahead by the plan
    plan_more: float = 0.13    # metres: how far the last bend that is seen is continued
    plan_first: float = 0.14   # metres driven with the first wheel angle of a plan, then the second one
    plan_room: float = 0.045   # metres beside the dashed line that cost little; further out it gets expensive
    plan_calm: float = 0.1     # cost of moving the wheel
    plan_out: float = 0.09   # metres: enter a corner that is about as tight as the car can turn this far
                               # on its outer side (0 = off); easy corners are not changed
    plan_out_s: float = 0.060  # the same for a right corner directly after a left one
    plan_out_right: float = 0.045   # the same for right corners after a straight: there the car turns better, and so far
                               # out on the straight before them a small mistake already ends on the solid line
    plan_tight: float = 0.75   # such a corner = the line bends more than this part of what the car can do
    plan_in: float = 70.0      # degrees of the corner after which the car is back on the dashed line
    plan_ramp: float = 0.60    # metres before such a corner in which the car moves to the outer side
    map_far: float = 0.5       # with a map: metres looked ahead (the best way already knows the rest)
    fast_from: float = 1.0     # simulator m/s (54 real cm/s): on a WIDE road the plan with the map looks further from
                               # here on, else a fast car swings left and right (lane.extra["wide"]: 0 = narrow, 1 = wide)
    fast_first: float = 0.3    # ... first part of the plan, metres more for each m/s above it
    fast_far: float = 0.6      # ... whole plan
    fast_calm: float = 0.3     # ... and moves the wheel less
    map_room: float = 0.03     # with a map: metres beside the best way that cost little
    zigzag: float = 30.0       # % : a smaller change of the wheel back to the other side is halved (smooth driving)
    wheel_rate: float = 40.0   # % per frame: max steering change (one bad frame cannot swing the wheel)


class Controller:
    def __init__(self, config: ControllerConfig | None = None, camera=None):
        self.cfg = config or ControllerConfig()
        self._cam = camera                     # camera model (run_car.py gives the measured one)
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
        if c.floor_mode:
            return self._floor(lane, info)
        if lane.path is None or len(lane.path) < 2:
            self.speed = max(0.0, self.speed - c.slow_down)     # line lost: stop, keep the wheel
            return self.wheel, self.speed, info

        W, H = lane.work_size
        path = lane.path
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
        self.speed = float(np.clip(self.speed, 0, 150))
        info.update(target=(fx, far_y), near=near, far=far, bend=bend)
        return self.wheel, self.speed, info

    def _blind(self, info: dict):
        """The line is out of the picture (tight corner): keep turning like before, slowly, for a
        short way (blind_m) - the line normally comes back. Then stop."""
        c = self.cfg
        self._blind_m = getattr(self, "_blind_m", 1e9)
        if self._blind_m < c.blind_m:
            out = getattr(self, "_out", 0.0)
            if out:
                # the line left the picture to one side: the car turns too little. Turn harder
                self.wheel = float(np.clip(self.wheel + out * c.wheel_rate, 0, 100))
            self.speed = min(max(self.speed, c.min_speed), c.min_speed)
        else:
            self.speed = max(0.0, self.speed - c.slow_down)
        self._blind_m += self.speed / 100.0 * c.max_speed_ms * c.speed_scale / c.fps
        self._hist = (getattr(self, "_hist", []) + [(self.wheel, self.speed)])[-60:]
        info["blind"] = True
        return self.wheel, self.speed, info

    def _outside(self, line, lock_left, lock_right):
        """A corner tighter than the car can turn only fits when it is entered from the outer side and
        cut at the inner side. Move the wanted way like that, but only for such a corner."""
        c = self.cfg
        n = 5                                                    # compare directions 5 real cm apart
        if c.plan_out <= 0 or len(line) < 3 * n:
            return line
        t = np.unwrap(np.arctan2(np.gradient(line[:, 1]), np.gradient(line[:, 0])))
        bend = np.zeros(len(t))
        bend[n // 2:len(t) - n + n // 2] = (t[n:] - t[:-n]) / (n * 0.02)     # radians per metre
        can = [np.tan(np.radians(lock + side * c.pull_deg)) / c.wheelbase
               for side, lock in ((-1, lock_left), (1, lock_right))]
        tight = np.where(bend < 0, -bend / can[0], bend / can[1])
        at = np.flatnonzero(tight > c.plan_tight)
        if not len(at):
            return line
        start, side = int(at[0]), float(np.sign(bend[at[0]]))
        # what was already turned that way in the last second belongs to the same corner
        done = other = 0.0
        for w_, s_ in getattr(self, "_hist", [])[-int(c.fps):]:
            lk = lock_left if w_ < 50 else lock_right
            step = (s_ / 100.0 * c.max_speed_ms * c.speed_scale / c.fps
                    * np.tan(np.radians((w_ - 50.0) / 50.0 * lk + c.pull_deg)) / c.wheelbase)
            done += step
            other -= step * side                                 # turned the other way
            done = max(0.0, done * side) * side
        turned = np.maximum.accumulate(np.maximum(0.0, side * (t - t[start]))) + abs(done)
        turned[:start] = abs(done)
        part = np.clip(1.0 - np.degrees(turned) / c.plan_in, -0.4, 1.0)
        # right after a left corner the outer side of the next one is also the shorter way out of it
        s_bend = other > 0.5 or (bend[:start] * side < -3.0).sum() > 4
        shift = (c.plan_out if side < 0 else c.plan_out_s if s_bend else np.where(part > 0, c.plan_out_right, c.plan_out)) * part
        shift *= np.clip(2.0 - (start - np.arange(len(t))) * 0.04 / c.plan_ramp, 0.0, 1.0)   # not long before it
        normal = np.stack([-np.sin(t), np.cos(t)], 1)            # to the right of the line
        return line - side * shift[:, None] * normal

    def _plan(self, fw, rt, known, lock_left, lock_right, wheel):
        """Drive many plans in the head - turn the wheel to one angle, a little later to another - on
        the piece of line that is seen, and return the wheel (%) of the plan that stays best between
        the side lines. The car turns less to the left than to the right, and it cannot turn as
        tight as some corners: a plan shows that in time, so the car starts such a corner earlier
        and wider by itself."""
        c = self.cfg
        way = np.r_[0.0, np.cumsum(np.hypot(np.diff(fw), np.diff(rt)))]
        q = np.arange(0.0, way[-1], 0.02)
        line = np.stack([np.interp(q, way, fw), np.interp(q, way, rt)], 1)
        if len(line) < 4:
            return None
        if not known and c.plan_more > 0 and len(line) >= 8:
            # the picture ends in the middle of a corner: expect the road to keep bending the same way
            t = np.unwrap(np.arctan2(np.gradient(line[:, 1]), np.gradient(line[:, 0])))
            bend = float(np.clip((t[-1] - t[-7]) / 6, -0.13, 0.13))            # radians per 2 cm
            turn = t[-1] + bend * np.arange(1, int(c.plan_more / 0.02) + 1)
            line = np.vstack([line, line[-1] + 0.02 * np.cumsum(np.stack([np.cos(turn), np.sin(turn)], 1), 0)])
        if not known:
            line = self._outside(line, lock_left, lock_right)
        room = c.map_room if known else c.plan_room
        first, second = np.linspace(-1, 1, 21), np.linspace(-1, 1, 11)
        a, b = (g.ravel() for g in np.meshgrid(first, second, indexing="ij"))

        def curve(w):
            return np.tan(np.radians(np.where(w < 0, w * lock_left, w * lock_right) + c.pull_deg)) / c.wheelbase
        ka, kb = curve(a), curve(b)
        step = 0.025
        more = max(0.0, self.speed / 100.0 * c.max_speed_ms * c.speed_scale - c.fast_from) * getattr(self, "_wide", 0.0) if known else 0.0
        first_part, far = c.plan_first + c.fast_first * more, (c.map_far if known else c.plan_far) + c.fast_far * more
        x, y, th = np.zeros_like(a), np.zeros_like(a), np.zeros_like(a)
        cost, count = np.zeros_like(a), np.zeros_like(a)
        for i in range(int(far / step)):
            th = th + (ka if i * step < first_part else kb) * step
            x, y = x + step * np.cos(th), y + step * np.sin(th)
            mx, my = x + 0.5 * c.camera_ahead * np.cos(th), y + 0.5 * c.camera_ahead * np.sin(th)
            d2 = (mx[:, None] - line[:, 0]) ** 2 + (my[:, None] - line[:, 1]) ** 2
            j = d2.argmin(1)
            on = (j < len(line) - 1).astype(float)              # past the end of the seen line: unknown
            u = d2[np.arange(len(a)), j] / room ** 2
            cost += on * (u + u * u)
            count += on
        now = (wheel - 50.0) / 50.0
        cost = cost / np.maximum(count, 4) + (c.plan_calm + c.fast_calm * more) * ((a - now) ** 2 + 0.3 * (b - a) ** 2)
        best = cost.reshape(len(first), len(second)).min(1)
        i = int(best.argmin())
        w = first[i]
        if 0 < i < len(first) - 1:                              # between two tried angles
            l, m, n = best[i - 1:i + 2]
            w += 0.5 * (l - n) / max(l - 2 * m + n, 1e-9) * (first[1] - first[0])
        return 50.0 + 50.0 * float(np.clip(w, -1, 1))

    def _floor(self, lane: LaneResult, info: dict):
        """Pure pursuit on the floor: aim at the point of the line look_ahead metres away."""
        c = self.cfg
        from geometry import CameraGeometry
        cam = getattr(self, "_cam", None) or CameraGeometry()
        self._cam = cam
        W, H = lane.work_size
        seen = lane.path is not None and len(lane.path) >= 2 and lane.source != "memory"
        old = lane.extra.get("remembered")
        self._blind_m = getattr(self, "_blind_m", 1e9)
        way = lane.extra.get("best_way")       # with a map: the best way around the track
        if way is not None:
            seen = True
            fw, rt = way[:, 0], way[:, 1]
            self._blind_m = 0.0
        elif seen:
            fw, rt = cam.to_ground_from(lane.path[:, 0], lane.path[:, 1], W, H)
            self._blind_m = 0.0
        elif old is not None and len(old) >= 5 and self._blind_m < c.blind_m:
            # line out of the picture for a moment: we still know where it was, and how the car
            # moved since then, so keep steering by it for a short way
            fw, rt = old[:, 0], old[:, 1]
            self._blind_m += self.speed / 100.0 * c.max_speed_ms * c.speed_scale / c.fps
        else:
            return self._blind(info)
        ok = np.isfinite(fw) & np.isfinite(rt) & (fw > (0 if seen else -0.1))
        if ok.sum() < 2:
            return self._blind(info)
        # measured from the back wheels: a car turns around them, not around the camera
        back = c.camera_ahead
        fw, rt = fw[ok] + back, rt[ok]
        # the picture is delay_s old: move the line into where the car is NOW, using the
        # commands sent during that time (simple bicycle model)
        hist = getattr(self, "_hist", [])
        n = int(np.ceil(c.delay_s * c.fps - 1e-6))
        if n > 0 and hist:
            x = y = th = 0.0
            for k, (w_, s_) in enumerate(hist[-n:]):
                part = c.delay_s * c.fps - (n - 1) if k == 0 and len(hist) >= n else 1.0
                v = s_ / 100.0 * c.max_speed_ms * c.speed_scale / c.fps * part
                lk = (c.max_steer_left_deg if w_ < 50 else c.max_steer_right_deg) or c.max_steer_deg
                th_rate = v * np.tan(np.radians((w_ - 50.0) / 50.0 * lk + c.pull_deg)) / c.wheelbase
                x += v * np.cos(th); y += v * np.sin(th); th += th_rate
            dx, dy = fw - x, rt - y
            fw, rt = dx * np.cos(th) + dy * np.sin(th), -dx * np.sin(th) + dy * np.cos(th)
            keep = fw > back + 0.02
            if keep.sum() >= 2:
                fw, rt = fw[keep], rt[keep]
        d = np.hypot(fw - back, rt)                          # distance from the camera
        v_now = self.speed / 100.0 * c.max_speed_ms * c.speed_scale
        look = c.look_ahead + c.look_time * max(0.0, v_now - c.look_from)
        # start at the point of the line closest to the car: in a sharp turn the line can begin far
        # to one side, and that end must never be taken for the way ahead
        k0 = min(int(np.argmin(d)), max(0, len(d) - 3))     # (only a short piece seen: use its end)
        fw, rt, d = fw[k0:], rt[k0:], d[k0:]
        if not seen and np.hypot(np.diff(fw), np.diff(rt)).sum() < 0.12:
            return self._blind(info)                     # nothing left of the remembered line: hold the wheel
        if len(d) < 2:
            return self._blind(info)
        # in a turn the line soon leaves the picture: aim at its last point, not past it
        # (changes gently: dashes come and go from picture to picture)
        reach = max(c.look_ahead, min(look, float(d.max())))
        self._look = getattr(self, "_look", reach) + c.look_smooth * (reach - getattr(self, "_look", reach))
        look = min(look, self._look)
        if (d >= look).any():
            k = int(np.argmax(d >= look))
            f, r = float(fw[k]), float(rt[k])
        else:
            # the line seen is shorter than the look-ahead: continue it straight along its own
            # direction (a close aim point would make the car swing hard at every small offset)
            m = max(0, len(fw) - 4)
            dx, dy = fw[-1] - fw[m], rt[-1] - rt[m]
            n = float(np.hypot(dx, dy))
            if n < 1e-3:
                dx, dy, n = 1.0, 0.0, 1.0
            dx, dy = dx / n, dy / n
            # move along (dx, dy) from the last point until the distance from the car is look_ahead
            px, py = float(fw[-1]) - back, float(rt[-1])
            b = px * dx + py * dy
            cc = px * px + py * py - look ** 2
            t = -b + np.sqrt(max(b * b - cc, 0.0))
            f, r = px + t * dx + back, py + t * dy
        end = float(np.degrees(np.arctan2(rt[-1], max(fw[-1] - back, 0.01))))
        self._out = float(np.sign(end)) if abs(end) > 30 and (end > 0) == (self.wheel > 50) else 0.0
        info["aim_angle"] = float(np.degrees(np.arctan2(r, f)))   # + = line is to the right
        if c.wide_turn > 0 and len(fw) >= 3:
            # how much the line turns soon (0-15 cm) and later (15-35 cm); + = to the right
            hd = np.unwrap(np.arctan2(np.diff(rt), np.diff(fw)))
            s = d[1:]
            def turn(a, b):
                m = (s >= a) & (s < b)
                return float(hd[m][-1] - hd[m][0]) if m.sum() >= 2 else 0.0
            # stay on the OUTSIDE of the road while the line ahead turns (bigger circle = a turn
            # the car can actually make); back to the middle when the line is straight again
            # ... and come back to the middle as soon as the turn is close: start turning in time
            # (only towards the side the car turns less to: there it needs every centimetre)
            ahead = turn(0.0, c.turn_end)
            left, right = c.max_steer_left_deg or c.max_steer_deg, c.max_steer_right_deg or c.max_steer_deg
            if (left < right) == (ahead < 0) and abs(left - right) > 2:
                ahead -= c.turn_in * turn(0.0, c.turn_split)
            # a fast car looks further and so cuts the turn more: give it more room
            wide = c.wide_turn * (1.0 + 0.55 * min(1.0, max(0.0, v_now - c.look_from) / 0.5))
            shift = -wide * float(np.clip(ahead / np.radians(c.turn_full_deg), -1, 1))
            r += shift                                   # left turn ahead -> aim more to the right
            info["shift"] = shift
        curv = 2.0 * r / max(f * f + r * r, 1e-4)            # + = turn right
        ang = np.degrees(np.arctan(curv * c.wheelbase)) - c.pull_deg
        lock = c.max_steer_deg
        if ang < 0 and c.max_steer_left_deg:
            lock = c.max_steer_left_deg
        if ang > 0 and c.max_steer_right_deg:
            lock = c.max_steer_right_deg
        target_w = 50.0 + 50.0 * float(np.clip(ang / lock, -1, 1))
        self._wide = float(lane.extra.get("wide", 0.0))
        if c.plan:
            planned = self._plan(fw, rt, way is not None, c.max_steer_left_deg or c.max_steer_deg,
                                 c.max_steer_right_deg or c.max_steer_deg, self.wheel)
            if planned is not None:
                # faster than plan_speed the calm aim point is better
                part = 1.0 if way is not None else float(np.clip((c.plan_speed - v_now) / 0.25, 0.0, 1.0))
                target_w += part * (planned - target_w)
        if lane.extra.get("wheel_range") is not None:    # still in a corner of the map that needs the full lock
            target_w = float(np.clip(target_w, *lane.extra["wheel_range"]))
        turn = float(np.clip(target_w - self.wheel, -c.wheel_rate, c.wheel_rate))
        last = getattr(self, "_turn", 0.0)
        if turn * last < 0 and abs(turn) < c.zigzag:
            turn *= 0.5              # a small turn back at once is mostly a zig-zag: only half of it
        if abs(turn) > 1:
            self._turn = turn
        self.wheel += turn
        # speed: slow where the line bends (curvature of the aim) - full speed on straights
        bend = abs(curv)
        if c.brake_early and len(fw) >= 5:
            # ... and slow down already when a sharp corner comes into view
            way = np.r_[0.0, np.cumsum(np.hypot(np.diff(fw), np.diff(rt)))]
            q = np.arange(0.0, way[-1], 0.03)
            if len(q) > 6:
                h = np.unwrap(np.arctan2(np.gradient(np.interp(q, way, rt)), np.gradient(np.interp(q, way, fw))))
                bend = max(bend, c.brake_early * float(np.abs(h[5:] - h[:-5]).max()) / 0.15)
        bend = min(1.0, bend * 0.12 / 0.7)              # ~1 at the board's tightest turn
        target = c.max_speed - (c.max_speed - c.min_speed) * bend
        if lane.extra.get("best_speed") is not None:     # automatic speed: chosen for every place of the map
            target = lane.extra["best_speed"] / c.max_speed_ms * 100.0
        if lane.extra.get("speed_limit") is not None:    # a corner of the map that needs care
            # ... or that can be driven faster than the camera alone would dare
            # (what was learned never makes it slower than extra "least", if there is one)
            target = max(lane.extra.get("dare", 1.0) * target, min(target, lane.extra.get("least", 0.0)))
            target = min(target, lane.extra["speed_limit"] / c.max_speed_ms * 100.0)
        if lane.source == "memory":
            target = min(target, c.min_speed)
        step = c.speed_up if target > self.speed else c.slow_down
        self.speed = float(np.clip(self.speed + np.clip(target - self.speed, -step, step), 0, 150))
        self._hist = (hist + [(self.wheel, self.speed)])[-60:]
        u, v = cam.from_ground(np.array([max(f - back, 0.03)]), np.array([r]), W, H)
        info.update(target=(float(u[0]), float(v[0])), curv=curv)
        return self.wheel, self.speed, info
