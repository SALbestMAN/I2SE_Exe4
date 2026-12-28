"""
Track map: the car draws the track by itself in the first lap and uses it in the next ones.

Nothing about a track is stored in the program or on the disk: every START begins with an empty map,
so it works on a track it has never seen.

1. First lap: slow driving by the camera. With every picture the program notes how far the car
   went (floor odometry) and in which direction the dashed line runs there.
2. The lap is closed when the car has turned one full circle and the last piece of line looks the
   same as the first piece. Now the length and the shape of the whole track are known.
3. The best way around the track is calculated once: inside the road, as smooth as possible and
   never tighter than this car can turn. Tight corners are entered from outside by themselves.
   Where the car always ends up beside this way, it aims a little to the other side in the next lap.
4. After that, every picture shows where the car is on the map: the visible line is laid on the map.
   The map only adds what the camera cannot see yet; the car still steers by what it sees.
   If the car touches a solid line, the camera drives alone at that place in the next laps.
5. Automatic speed: each place of the track has its own speed. It goes up a little with every clean
   lap and goes down where the car ran wide.

Units: simulator metres like the controller (/ 1.86 = real metres). Right is positive.
"""

from __future__ import annotations

import numpy as np

STEP = 0.02                          # metres between two points of the map


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _smooth(a, n):
    """Mean over 2n+1 neighbours on a closed track."""
    k = np.arange(-n, n + 1)
    return np.mean([np.roll(a, i) for i in k], 0)


class TrackMap:
    WINDOW = 1.1                     # metres that must look the same to close the lap
    SHORTEST = 2.0                   # metres, no lap is shorter
    ALIKE = 0.09                     # radians, mean difference allowed to close the lap
    TAIL = 0.20                      # metres in front of the car: further away the drawing is only a sketch
    REDRAW = 0.7                     # part of the measured difference that corrects the drawing after every lap
    TRUST = 0.14                     # radians: the map is used only while the pictures fit it this well
    EDGE = 0.085                     # metres beside the dashes = on the solid line
    HOLD_LONG = 15                   # the same for hold()
    HOLD = 10                        # pictures (0.4 s) without dashes that are driven by the map
    AGAIN = 1.6                      # metres of the way behind the car that are used to find it again
    LOST = 0.33                      # radians, the picture does not fit the map any more

    # LEARN 0 = off: tested with 0.5 and 0.3, the car drove less exactly than without it
    EARLY, LEARN, MOST = 0.20, 0.0, 0.05   # metres earlier, part of the mistake corrected every lap, metres at most
    GAIN = 1.1                       # the odometry measures too few degrees: first guess of the correction
    # first lap, how far the measured movement may be wrong: part of the way, metres, metres to the side,
    # part of the turn, radians
    TRUST_MOVE = (0.12, 0.002, 0.003, 0.1, 0.006)

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.dir = 0.0               # direction of the car since START (radians, + = right)
        self.way = 0.0               # metres driven along the line
        self.pose = np.zeros(3)      # first lap: place and direction of the camera on the drawing
        self.drawing = np.zeros((0, 2))  # first lap: the line, a point every STEP
        self.seen = np.zeros(0)      # how well every point was seen
        self.count = self.odd = 0
        self.length = 0.0            # 0 = no map yet
        self.heading = None          # direction of the line at every STEP of the lap
        self.gain = self.GAIN        # the odometry measures too few degrees: correction
        self.out_side = 0            # -1 = that corner turns to the left, see comes_out()
        self.half_road = 0.102       # from the dashes to the solid line (simulator metres), measured while driving
        self.inside = False          # "Stay inside the lines" was chosen
        self.broad = False           # white board with a very wide road, see BROAD
        self.apart = 0.16            # how far the last pictures are from the map (radians)
        self.earlier = 0.0           # laps driven before the drawing was thrown away
        self.tries = 0               # how often that happened
        self.sure, self.known_at = False, 0.0    # the drawing was checked while driving, see check()
        self.gear, self.slips, self.gear_lap, self.lap_side, self.lap_lost = 0, {}, 0, 0.0, 0   # see shift()
        self.corners = False         # white boards: learn the full lock corners, see _learn_corners()
        self.pace, self.slower, self.beside_at = {}, np.ones(1), None
        self.freed = None            # the full lock corner behind which the wheel was let go, see stay()
        self.room = 0.0              # metres that the road is wider on each side than on the narrow boards
        self.used = False            # the map was used for the last picture
        self.best = None             # best way: metres to the right of the dashed line, at every STEP
        self.at = 0.0                # where the car is now (metres from the start of the map)
        self.bad = 0                 # pictures in a row that do not fit
        self.laps = 0
        self.before = 0.0            # laps driven until the map was made (from the place of START)
        self.misfit = 0.16           # how well the pictures fit the map (radians, mean of the last 2 s)
        self.strayed, self.age_before = False, 0
        self.path, self.agree = [], 0   # the same for a longer way, see _again
        self.trail = []              # (way, direction of the line) of the last half metre
        self.drift = 0.0             # the compass drifts slowly
        self.beside = []
        self.quick = self.worst = self.wanted = None   # automatic speed, see _learn_speed
        self.level = None            # speed of the mode "map": 1 = as calculated, more = faster, at every STEP
        self.here = 0
        self.last, self.blind, self.was_at = None, 0, 0.0   # the last way, and for how many pictures it is used
        self.safe, self.safe_age, self.odd_line = None, 99, False   # last way that was surely right (see hold)
        self.age = 0                 # pictures since the place was last seen

    @property
    def ready(self) -> bool:
        return self.length > 0

    def draw_again(self) -> None:
        """Throw the drawing away and begin a new one. The laps are not lost."""
        keep = self.corners, self.room, self.gain, self.driven, self.tries, self.inside, self.half_road
        self.reset()
        self.corners, self.room, self.gain, self.earlier, self.tries, self.inside, self.half_road = keep

    def check(self) -> bool:
        """The drawing of the first lap is not always good, and with a bad one the car leaves the road. So the
        car goes on by the camera until the pictures fit the drawing. True = use it. When they still do not
        fit after a whole lap, the drawing is thrown away and the next lap is drawn."""
        if not self.sure:
            lap = self.driven - self.known_at
            if self.misfit < self.GOOD and lap > 0.25 and self.age < 3:
                self.sure, self.gear_lap = True, self.laps + 1
            elif lap > 1.05 and self.misfit > self.POOR and self.tries < 2:
                self.draw_again()
                self.tries += 1
            elif lap > 2.1 or (lap > 1.05 and self.tries >= 2):         # not perfect, but a map helps more than none
                self.sure, self.gear_lap = True, self.laps + 1
        return self.sure

    def shift(self):
        """Mode "auto": like a gearbox. It begins with a speed that is safe, one gear up after every lap inside
        the lines, one gear down after a lap that was not. A gear that was too fast twice is not tried again.
        Returns (% on straights, % in corners)."""
        self.lap_side = max(self.lap_side, abs(float(np.median(self.beside))) if len(self.beside) else 0.0)
        self.lap_lost += self.age > 20
        if self.laps > self.gear_lap:
            if self.lap_side > self.TOUCH or self.lap_lost > 0:
                self.slips[self.gear] = self.slips.get(self.gear, 0) + 1
                self.gear = max(0, self.gear - 1)
            elif self.lap_side < self.INSIDE and self.gear + 1 < len(self.GEARS) and self.slips.get(self.gear + 1, 0) < 2:
                self.gear += 1
            self.gear_lap, self.lap_side, self.lap_lost = self.laps, 0.0, 0
        return self.GEARS[self.gear]

    @property
    def driven(self) -> float:
        """Laps since START, for example 3.25. 0 until the first lap is closed."""
        return max(0.0, self.earlier + self.before + self.laps + self.at / self.length) if self.ready else 0.0

    # ------------------------------------------------------------------ every picture
    def picture(self, move, line, step=None) -> None:
        """move = floor movement since the last picture (FloorOdometry.move), line = the dashed line
        in front of the camera (N x 2: ahead, right), or None when it is not seen."""
        gone = 0.0
        if move is not None:
            turn = float(np.arctan2(-move[1, 0], move[0, 0]))          # + = the car turned right
            back = -move[:, :2].T @ move[:, 2]                          # new place, seen from the old one
            self.dir += turn * self.gain
            if self.last is not None:
                self.last = self.last @ move[:, :2].T + move[:, 2]
            if self.safe is not None:
                self.safe = self.safe @ move[:, :2].T + move[:, 2]
            gone = float(back[0])
        if step is not None:
            gone = step
        gone = gone if step is not None else max(0.0, gone)              # (rolls back: less than 0)
        self.way += gone
        self.safe_age += 1
        if self.ready and self.worst is not None and self.age == 12:   # line lost for half a second: it went off here
            self.worst[int(self.at / STEP) % len(self.worst)] = 0.12
        seen = self._read(line)
        self.odd_line = seen is None
        if self.ready:
            self._follow(seen, gone)
        else:
            self._draw(seen, 0.0 if move is None else turn * self.gain, gone)
            self.count += 1
            if self.count % 5 == 0:
                self._close()

    @staticmethod
    def _read(line):
        """The visible line as points every STEP: (points, metres from the car along the line, direction)."""
        if line is None or len(line) < 3:
            return None
        way = np.r_[0.0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
        if way[-1] < 0.09:
            return None
        q = np.arange(0.0, way[-1], STEP)
        p = np.stack([np.interp(q, way, line[:, 0]), np.interp(q, way, line[:, 1])], 1)
        x, y = np.gradient(p[:, 0]), np.gradient(p[:, 1])
        k = np.ones(3) / 3
        x, y = (np.convolve(np.pad(a, 1, mode="edge"), k, "valid") for a in (x, y))
        h = np.unwrap(np.arctan2(y, x))
        first = float(p[0] @ (np.cos(h[0]), np.sin(h[0])))              # from the car to the first dash
        return p, max(0.0, first) + q, h

    # ------------------------------------------------------------------ the first lap: drawing
    def _draw(self, view, turn, gone) -> None:
        """Put the visible piece of line on the drawing. It overlaps the piece of the last picture, so
        it shows how the car moved, better than the odometry alone; the overlap is averaged."""
        x, y, th = self.pose
        th += turn
        x, y = x + gone * np.cos(th), y + gone * np.sin(th)
        if view is None or len(view[0]) < 5:
            self.pose = np.array([x, y, th])
            return
        p, q, _ = view
        if len(self.drawing) == 0:
            c, s = np.cos(th), np.sin(th)
            self.drawing = np.c_[x + c * p[:, 0] - s * p[:, 1], y + s * p[:, 0] + c * p[:, 1]]
            self.seen = 1 / (1 + (q / 0.15) ** 2)
            self.pose = np.array([x, y, th])
            return
        W = self.drawing[-60:]
        T = np.gradient(W, axis=0)
        T /= np.maximum(np.hypot(*T.T), 1e-9)[:, None]
        sure = 1 / (0.004 + 0.03 * q)                                 # near dashes are measured better
        before = np.array([x, y, th])
        e = self.TRUST_MOVE
        trust = np.array([1 / (e[0] * gone + e[1]), 1 / e[2], 1 / (e[3] * abs(turn) + e[4])])
        pose = before.copy()
        for _ in range(4):
            c, s = np.cos(pose[2]), np.sin(pose[2])
            rel = np.c_[c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]]
            g = rel + pose[:2]
            j = ((g[:, None] - W[None]) ** 2).sum(2).argmin(1)
            ok = (j < len(W) - 1) & (j > 0)
            if ok.sum() < 4:
                break
            normal = np.c_[-T[j, 1], T[j, 0]][ok]
            r = ((g[ok] - W[j[ok]]) * normal).sum(1)
            w = sure[ok] / (1 + (r / 0.012) ** 2)                      # a wrong dash must not pull
            J = np.c_[normal, (np.c_[-rel[ok, 1], rel[ok, 0]] * normal).sum(1)]
            c, s = np.cos(before[2]), np.sin(before[2])
            A = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]]) * trust[:, None]
            M = np.vstack([J * w[:, None], A])
            v = np.r_[-r * w, -A @ (pose - before)]
            pose = pose + np.linalg.lstsq(M, v, rcond=None)[0]
        c, s = np.cos(pose[2]), np.sin(pose[2])
        g = np.c_[c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]] + pose[:2]
        d2 = ((g[:, None] - W[None]) ** 2).sum(2)
        j = d2.argmin(1)
        inside = j < len(W) - 1
        fits = inside & (d2[np.arange(len(g)), j] < 0.016 ** 2)
        if inside.sum() >= 4 and fits.sum() < 0.6 * inside.sum() and self.odd < 8:
            self.odd += 1                                              # a strange picture: only drive on
            self.pose = before
            return
        if inside.sum() < 4 or self.odd >= 8:                          # out of sight for a while
            g = g - pose[:2] + before[:2]
            pose = before
        self.odd = 0
        self.pose = pose
        # better the known part. What is further away than TAIL is drawn new from every picture: it was
        # seen only from far, or not at all
        near = 1 / (1 + (q / 0.15) ** 2) ** 2
        base = len(self.drawing) - len(W)
        d2 = ((W[:, None] - g[None]) ** 2).sum(2)
        i = d2.argmin(1)
        normal = np.c_[-T[:, 1], T[:, 0]]
        off = ((g[i] - W) * normal).sum(1)
        use = (i > 0) & (i < len(g) - 1) & (np.abs(off) < 0.03)
        k = base + np.flatnonzero(use)
        self.seen[k] += near[i[use]]
        self.drawing[k] += (off[use] * near[i[use]] / self.seen[k])[:, None] * normal[use]
        first = int(np.argmax(q >= min(self.TAIL, q[-1] - 2 * STEP)))
        cut = base + int(d2[:, first].argmin())
        if cut >= len(self.drawing) - 1:                               # nothing known there: a straight piece
            end = self.drawing[-1]
            first = int(np.argmax((g - end) @ T[-1] > 0.5 * STEP))
            m = int(np.hypot(*(g[first] - end)) / STEP)
            fill = end + (g[first] - end) * (np.arange(1, m)[:, None] / max(m, 1))
            cut = len(self.drawing) - 1
        else:
            fill = np.zeros((0, 2))
            first += 1
        self.drawing = np.vstack([self.drawing[:cut + 1], fill, g[first:]])
        self.seen = np.r_[self.seen[:cut + 1], np.full(len(fill), 0.01), near[first:]]

    # ------------------------------------------------------------------ closing the first lap
    def _profile(self):
        """Direction of the drawn line at every STEP (without the last part, seen only from far)."""
        d = self.drawing[:len(self.drawing) - 8]
        way = np.r_[0.0, np.cumsum(np.hypot(*np.diff(d, axis=0).T))]
        q = np.arange(0.0, way[-1], STEP)
        p = np.stack([np.interp(q, way, d[:, 0]), np.interp(q, way, d[:, 1])], 1)
        k = np.ones(5) / 5
        x, y = (np.convolve(np.pad(np.gradient(a), 2, mode="edge"), k, "valid") for a in p.T)
        return np.unwrap(np.arctan2(y, x))

    def _close(self) -> None:
        """Does the last piece of line look like an earlier one, one full circle ago? The floor
        odometry always measures a little too few degrees (the same part everywhere on a track), so
        the full circle also tells how much too few."""
        n = int(self.WINDOW / STEP)
        if len(self.drawing) * STEP < self.SHORTEST + self.WINDOW:
            return
        a = self._profile()
        end_at = len(a)
        x = np.arange(0, n, 3) - n
        end = a[end_at + x]
        lags = np.arange(int(self.SHORTEST / STEP), end_at - n + 1, 2)
        best = None
        for longer in (0.9, 0.95, 1.0, 1.05, 1.1):                     # the way is not exact either
            at = (end_at - lags)[:, None] + x[None] * longer
            ok = at[:, 0] >= 0
            if not ok.any():
                continue
            diff = end - np.interp(at[ok], np.arange(end_at), a)
            mid = np.median(diff, 1)
            gain = 2 * np.pi / np.maximum(np.abs(mid), 1e-3)
            err = (gain * np.abs(diff - mid[:, None]).mean(1) + 0.15 * abs(longer - 1)
                   + 2 * (np.maximum(0, gain - 1.08) + np.maximum(0, 0.82 - gain)))
            for i in np.argsort(err)[:40:4]:
                # ... and one lap must come back to where it began
                k, g = int(lags[ok][i]), float(gain[i])
                gap = abs(np.exp(1j * a[-k:] * g).sum()) / k
                e = float(err[i]) + 0.5 * max(0.0, gap - 0.06)
                if best is None or e < best[0]:
                    best = (e, k, g, float(np.sign(mid[i])))
        if best is None or best[0] > self.ALIKE:
            return
        # a real lap is a full circle within about 15%. Two similar corners that are not one lap apart
        # give something else
        if abs(self.dir) > 3 and not 0.80 < self.pose[2] * best[2] / self.dir < 1.13:
            return
        self._make(a, *best[1:])

    def _make(self, a, k, gain, side) -> None:
        """The last k steps are one lap."""
        lap = a[-k:] * gain
        # the end of the lap was seen twice: now, and one lap ago. Go over smoothly from the new picture of
        # it to the old one, which continues into the start of the lap: no kink where the two ends meet
        n = min(int(self.WINDOW / STEP), len(a) - k)
        if n > 5:
            old = a[-k - n:-k] * gain + side * 2 * np.pi
            w = np.clip((np.arange(n) + 1) / (0.8 * n), 0.0, 1.0)
            lap[-n:] = (1 - w) * lap[-n:] + w * old
        i = np.arange(k)
        lap = lap - (lap[-1] + (lap[1] - lap[0]) - lap[0] - side * 2 * np.pi) * i / k
        # near the place where the two ends meet the first drawing is the least sure: no short left-right
        # kinks there (the next laps draw it exactly)
        bends = np.diff(np.r_[lap, lap[0] + side * 2 * np.pi])
        apart = np.minimum(i, k - i) * STEP
        part = np.clip((0.55 - apart) / 0.2, 0.0, 1.0)
        bends = bends + part * (_smooth(_smooth(bends, 4), 3) - bends)
        lap = lap[0] + np.r_[0.0, np.cumsum(bends)[:-1]]
        self.side = side
        self.length = k * STEP
        self.heading = lap = self._closed(lap, side)
        # the car is now at the drawn place next to it
        end = self.drawing[:len(self.drawing) - 8]
        j = int(((end - self.pose[:2]) ** 2).sum(1)[-90:].argmin()) + max(0, len(end) - 90)
        self.at = (self.length - STEP - (len(end) - 1 - j) * STEP) % self.length
        # the odometry measures too few degrees, always by about the same part
        if abs(self.dir) > 3:
            self.gain = float(np.clip(self.gain * self.pose[2] * gain / self.dir, 0.9, 1.5))
        self.dir = self.pose[2] * gain
        self.before = self.way / self.length - self.at / self.length
        self.drift = a[-1] * gain - lap[-1]
        self.bend = self._bend(lap)
        self.better, self.often = np.zeros(k), np.zeros(k)
        self.known_at = self.driven

    @staticmethod
    def _closed(lap, side):
        """The end of the lap must meet its start: change the bends as little as possible (most where
        the track bends most) until it does."""
        n = len(lap)
        k = np.diff(np.r_[lap, lap[0] + side * 2 * np.pi])
        soft = (np.abs(_smooth(k, 4)) / STEP + 0.6) ** 2
        for _ in range(12):
            h = lap[0] + np.r_[0.0, np.cumsum(k)[:-1]]
            c, s = np.cos(h), np.sin(h)
            J = np.stack([-(np.cumsum(s[::-1])[::-1] - s), np.cumsum(c[::-1])[::-1] - c, np.ones(n)])
            miss = np.array([c.sum(), s.sum(), k.sum() - side * 2 * np.pi])
            k = k - soft * (J.T @ np.linalg.solve((J * soft) @ J.T, miss))
        return lap[0] + np.r_[0.0, np.cumsum(k)[:-1]]

    def _again(self, q, see) -> None:
        """Was the car taken off the track and put back somewhere else? Compare the shape of the last metre
        with the whole lap, whatever the compass says. A place that fits clearly better is taken."""
        if len(self.path) < 12 or self.path[-1][0] - self.path[0][0] < 0.75 * self.AGAIN:
            return
        n = len(self.heading)
        part = self.path[::2]
        place = np.r_[[t[0] - self.way for t in part], q[::3]] / STEP
        seen = np.r_[[t[1] for t in part], see[::3]]
        at = np.arange(n)
        d = seen[None] - self.heading[np.rint(at[:, None] + place[None]).astype(int) % n]
        turn = np.angle(np.exp(1j * d).mean(1))
        errs = np.abs(_wrap(d - turn[:, None])).mean(1)
        j, now = int(errs.argmin()), int(self.at / STEP) % n
        away = np.abs((at - j + n // 2) % n - n // 2)
        here = errs[np.abs((at - now + n // 2) % n - n // 2) <= 6].min()
        if away[now] > 10 and errs[j] < 0.16 and errs[j] < here - 0.07 and errs[away > 15].min() > errs[j] + 0.03:
            self.agree += 1
            if self.agree >= 2:
                self.at, self.drift = j * STEP, float(turn[j])
                self.trail, self.bad, self.agree, self.safe, self.strayed = [], 0, 0, None, False
        else:
            self.agree = 0
            if away[now] <= 6 and errs[j] < 0.16:
                self.strayed = False                                # it is where the map says

    def _roads(self, lap):
        """A road is made of straights and round corners: its bend stays the same for a while and then changes.
        A short kink in the drawing (a piece that the camera did not see well) is not like that. Finds the
        lap closest to the drawing whose bend changes as rarely as possible."""
        n = len(lap)
        line = self.side * 2 * np.pi * np.arange(n) / n
        x = lap - line                                                 # the same at both ends
        I = np.eye(n)
        D = (np.roll(I, 1, 1) - I) / STEP                              # bend
        C = np.roll(D, 1, 1) - D                                       # change of the bend
        base = D @ line
        base[-1] = base[0]
        y = x.copy()
        for _ in range(12):
            jump = np.abs(C @ y)
            y = np.linalg.solve(I + self.ROUND * C.T @ (C / np.sqrt(jump ** 2 + 0.05 ** 2)[:, None]), x)
        return self._closed(y + line, self.side)

    def _bend(self, lap):
        b = _wrap(np.roll(lap, -1) - np.roll(lap, 1)) / (2 * STEP)
        return _smooth(b, 2)

    # ------------------------------------------------------------------ where am I on the map
    def _follow(self, view, gone) -> None:
        self.at += gone
        if self.at >= self.length:
            self.at -= self.length
            self.laps += 1
        elif self.at < 0:
            self.at += self.length
            self.laps -= 1
        self.age_before = self.age
        self.age += 1
        if view is None or len(view[1]) < 5:
            return
        _, q, h = view
        see = h + self.dir
        # together with the last half metre that was driven: more shape, a safer answer
        old = [t for t in self.trail if self.way - t[0] < 0.45]
        k = min(2, len(q) - 1)
        self.trail = old + [(self.way + q[k], see[k])]
        self.path = [t for t in self.path if self.way - t[0] < self.AGAIN] + [(self.way + q[k], see[k])]
        if self.bad >= 6 or self.age_before >= 12:
            self.strayed = True                                     # off the track, or lifted
        if self.count % 5 == 0 and self.strayed:
            self._again(q, see)
        self.count += 1
        n = len(self.heading)
        place = np.r_[[t[0] - self.way for t in old], q] / STEP
        seen = np.r_[[t[1] for t in old], see]
        weight = np.r_[np.full(len(old), 1.0 / max(1, len(old))), np.full(len(q), 1.0 / len(q))]
        weight = weight / weight.sum()
        lost = self.bad >= 6                                            # look for the place further around
        far = min(n // 2, 8 + 2 * self.bad)
        shifts = np.arange(-far, far + 1)
        i = np.rint(self.at / STEP + shifts[:, None] + place[None]).astype(int) % n
        d = _wrap(seen[None] - self.drift - self.heading[i])            # all directions are compass directions
        turn = np.angle((np.exp(1j * d) * weight).sum(1))
        turn = np.clip(turn, -0.5, 0.5) if lost else np.clip(turn, -0.12, 0.12)
        errs = (np.abs(_wrap(d - turn[:, None])) * weight).sum(1)
        cost = errs + (0.1 if lost else 0.3) * np.abs(turn) + (0.001 if lost else 0.0015) * np.abs(shifts)
        j = int(cost.argmin())
        if errs[j] > self.LOST:
            self.apart = max(self.apart, float(errs[j]))
            self.bad += 1
            self.odd_line = bool(q[-1] - q[0] < 0.16)                   # a long line is believed, not the map
            return
        if lost:
            self.at, self.drift = (self.at + shifts[j] * STEP) % self.length, self.drift + turn[j]
        else:
            # a straight looks the same everywhere: only a clear minimum moves the place
            clear = float(np.clip((np.median(cost) - cost[j]) / 0.06, 0.0, 1.0))
            self.at = self.at + 0.3 * clear * shifts[j] * STEP
            self.drift += .2 * float(turn[j])
        self.bad = 0
        self.age = 0
        # draw the map better with every picture that fits it: how much the line differs from it, place by place
        if not lost and errs[j] < 0.20 and len(q) >= 8:
            near = q < 0.45
            at = np.rint((self.at + q[near]) / STEP).astype(int) % n
            off = _wrap(see[near] - self.drift - self.heading[at])
            np.add.at(self.better, at, np.clip(off - off.mean(), -0.35, 0.35))
            np.add.at(self.often, at, 1.0)
        self.misfit += 0.02 * (float(errs[j]) - self.misfit)
        self.apart += 0.25 * (float(errs[j]) - self.apart)

    # ------------------------------------------------------------------ what the controller asks for
    def agrees(self) -> bool:
        """Do the last pictures (0.2 s) fit the map at this place? Only then the map may hold the wheel or the speed."""
        return self.apart < self.AGREE and self.age < 4

    def plan(self, tight_left: float, tight_right: float) -> None:
        """Calculate the best way (again after every lap: the map gets better)."""
        if self.often.sum() > 3 * len(self.often):                 # a lap was driven since the last time
            change = _smooth(self.better / (self.often + 4.0), 2)
            self.heading = self._closed(self.heading + self.REDRAW * change, self.side)
            self.better[:], self.often[:] = 0.0, 0.0
        self.broad = self.corners and self.room >= self.BROAD - (0.008 if self.broad else 0.0)
        if self.broad:
            self.heading = self._roads(self.heading)
        self.bend = self._bend(self.heading)
        self.best, self.best_bend = best_way(self.bend, tight_left, tight_right, self.WAY_BROAD if self.broad else 0.045)
        self.circle = tight_left, tight_right
        # where the wheel is nearly at its end there is nothing left to correct a mistake with
        share = np.maximum(self.best_bend / tight_right, -self.best_bend / tight_left)
        self.lock = share * np.sign(self.best_bend)                    # -1 = full lock left ... +1 = right
        # full lock: the wheel must stay at its end. A real corner like that is longer than 10 cm;
        # something shorter is only a mistake in the drawing
        size = int(0.19 / STEP)
        self.full = np.zeros(len(share), int)                          # -1 left, +1 right, 0 = not full lock
        for side in (-1, 1):
            whole = np.all([np.roll(self.lock * side > self.FULL, -i) for i in range(size)], 0)
            zone = np.any([np.roll(whole, i) for i in range(size)], 0)
            # a corner like that really turns the car: a short kink in the drawing must not lock the wheel
            if zone.any() and not zone.all():
                first = int(np.flatnonzero(zone & ~np.roll(zone, 1))[0])
                part = np.roll(zone, -first)
                name = np.cumsum(part & ~np.roll(part, 1)) * part
                turned = np.abs(np.roll(self.bend, -first)) * STEP
                for number in range(1, int(name.max()) + 1):
                    if turned[name == number].sum() < self.CORNER:
                        part[name == number] = False
                zone = np.roll(part, first)
            self.full[zone] = side
        self.tight = np.any([np.roll(share > 0.8, i) for i in range(-6, 3)], 0)
        n = len(self.best)
        if self.level is None:
            self.level, self.aim, self.missed = np.ones(n), np.zeros(n), np.zeros(n)
            self.wide_lap = np.full(n, -9)
        # learn from the last lap: where the car always ends up beside the best way, aim a little to the
        # other side, a short way earlier. This also corrects small mistakes of the map
        early = np.roll(self.missed, -int(self.EARLY / STEP))
        self.aim = np.clip(self.aim - self.LEARN * _smooth(early, 4), -self.MOST, self.MOST)
        if self.broad and self.sure and self.laps >= self.gear_lap:
            # a fast car always ends up a little further out than the best way, at the same places in every lap (2 to
            # 3 real cm). So it aims that much further in, a third of the mistake more after every lap. Only the
            # wide shape of the mistake counts, not single wrong pictures
            wide = _smooth(_smooth(np.clip(early, -0.08, 0.08), 11), 11)
            self.aim = np.clip(self.aim - self.LEARN_BROAD * wide, -self.MOST_BROAD, self.MOST_BROAD)
        self.missed[:] = 0.0                                       # every mistake is corrected only once
        self._learn_speed()

    def ahead(self, line, metres):
        """The way to drive (see _ahead). In a tight corner the dashes leave the picture for a moment: then
        the last way is still right, moved along with the car."""
        way = self._ahead(line, metres)
        self.used = way is not None                                # only then the car can learn from its mistake
        if way is not None:
            self.last, self.blind = way, 0
        elif self.last is not None and self.blind < self.HOLD and self.misfit < 1.4 * self.TRUST:
            self.blind += 1
            way = self.last
            self.here = (self.here + int(round((self.at - self.was_at) / STEP))) % len(self.best) if self.at >= self.was_at else self.here
        else:
            self.last = None
        self.was_at = self.at
        return way

    def hold(self):
        """The dashes are out of the picture, or the camera follows something short that does not fit the
        map (for example the number written on the board): the last sure way, moved along with the car. None = the camera sees the right line, or the last sure way is too old."""
        if not self.odd_line or self.safe is None or self.safe_age > self.HOLD_LONG or self.misfit > 1.5 * self.TRUST:
            return None
        return self.safe

    def _ahead(self, line, metres):
        """The way to drive, from a little behind the car to `metres` in front, seen from the camera:
        the visible line continued with the map, and moved to the best way. None = no map (yet), or
        this picture does not fit the map: then the car drives by the camera alone."""
        if not self.ready or self.best is None or self.misfit > 1.5 * self.TRUST or self.bad or self.age > 5 or self._read(line) is None:
            return None
        v, q, _ = self._read(line)
        behind = 4 + int(q[0] / STEP)
        start = self.at + q[0] - behind * STEP
        count = behind + int(metres / STEP)
        i = (int(round(start / STEP)) + np.arange(count)) % len(self.heading)
        h = self.heading[i]
        m = np.cumsum(np.stack([np.cos(h), np.sin(h)], 1) * STEP, 0)
        # lay the map on the visible line (turn and shift)
        n = min(len(v), count - behind)
        if n < 4:
            return None
        a, b = m[behind:behind + n], v[:n]
        ca, cb = a.mean(0), b.mean(0)
        x, y = a - ca, b - cb
        t = np.arctan2((x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]).sum(), (x * y).sum())
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        m = (m - ca) @ R.T + cb
        if np.median(np.hypot(*(m[behind:behind + n] - v).T)) > 0.04:
            return None
        h = h + t
        side = np.stack([-np.sin(h), np.cos(h)], 1)
        j = int(np.hypot(m[:, 0], m[:, 1]).argmin())
        lat = -float(m[j] @ side[j])                               # the car is this far right of the dashes
        self._judge(int(i[j]), lat)
        # half picture, half map where both are known: the noise of single dashes disappears
        w = np.linspace(0.3, 1.0, n)[:, None]
        m[behind:behind + n] = (1 - w) * v + w * m[behind:behind + n]
        self.here, self.line = int(i[j]), m
        self.safe, self.safe_age = m + side * (self.best + self.aim)[i][:, None], 0
        return self.safe if self.misfit <= 1.4 * self.TRUST else None   # (that it fits here was checked above)

    def picture_for_page(self) -> dict:
        """The drawn track and the best way as two short lists of points (0..100)."""
        h = self.heading
        d = np.stack([np.cos(h), np.sin(h)], 1)
        d = d - d.mean(0)                                          # the end meets the start
        p = np.cumsum(d * STEP, 0)
        way = p + np.stack([-np.sin(h), np.cos(h)], 1) * self.best[:, None]
        low, high = np.minimum(p.min(0), way.min(0)), np.maximum(p.max(0), way.max(0))
        size = float((high - low).max())
        low = (low + high - size) / 2                              # in the middle of the picture
        k = np.arange(0, len(p), max(1, len(p) // 90))
        return {n: ((q[k] - low) / size * 100).round(1).tolist() for n, q in (("line", p), ("way", way))}

    # ------------------------------------------------------------------ automatic speed
    GRIP = 2.8                       # simulator m/s2 sideways that is safe at the start
    SLOWEST, FASTEST = 0.74, 1.08    # simulator m/s (40 and 58 real cm/s)
    LIMIT = 0.80                     # simulator m/s (43 real cm/s): fastest where the wheel is almost at its end
    MAP_LEFT, MAP_OUT = 0.70, 0.86   # the same corner in the mode "map" (38 and 46 real cm/s): at 48 cm/s the car
                                     # came out of it 5 cm outside the solid line, at 32 cm/s it stayed inside
    SLOWEST_PACE = 0.84              # learned there: never slower than this part of it (32 real cm/s)
    BROAD = 0.022                    # metres of `room` from which a white road is very wide (real road 14.7 cm)
    ROUND = 0.01                     # there: how strongly the drawing is made of straights and round corners
    GOOD, POOR = 0.105, 0.125        # radians, `misfit`: from here the drawing is trusted; still more after a lap: draw again
    GEARS = ((100, 70), (107, 78), (114, 86), (122, 94), (130, 102))   # "auto": % on straights, in corners
    TOUCH, INSIDE = 0.16, 0.125      # metres beside the dashes, as the camera measures it: a gear down; less: a gear up
    HALF_CAR = 0.061                 # simulator metres (3.3 real cm)
    TURN, LEAST_SPEED = 2.6, 0.56    # "stay inside the lines": radians per second in a corner, slowest speed there
    WAY_BROAD = 0.060                # there, metres: how far the best way may leave the middle (elsewhere 0.045)
    LEARN_BROAD, MOST_BROAD = 0.35, 0.055    # part of the mistake corrected after every lap; metres at most
    FASTEST_PACE = 1.18              # on a very wide road a clean corner is driven a little faster every lap, up to this
    AGREE = 0.16                     # radians, see agrees()
    WIDE = 0.004                     # metres of `room` from which a road counts as wide
    CALM, CALM_MORE = 18.0, 400.0    # % of the wheel beside what the map needs; more for each metre beyond 5 cm (2.7 real)
    FAST_END = 1.45                  # simulator m/s (78 real cm/s)
    GENTLE = 0.45                    # part of the lock: a way that bends less may be learned faster
    CORNER = 1.2                     # radians (70 degrees) that a full lock corner turns at least
    REST = 0.47                      # radians, see stay()
    FULL, HOLD_LOCK = 0.88, 12.0     # part of the lock that counts as full; how far the wheel may open there (%)
    LEFT, LEFT_OUT, OUT = 0.60, 0.80, 0.55   # simulator m/s in a full lock corner (32 real cm/s) and after it (44),
                                     # and for how many metres after it
    BRAKE = 0.7                      # simulator m/s2: the real car slows down only this slowly
    FASTER = 1.25                    # never more than this times the calculated speed
    UP, DOWN = 0.004, 0.012          # part, with every picture at that place

    def _judge(self, i, lat) -> None:
        """Clean here -> a little faster in the next lap; wide here -> slower where it began."""
        wrong = abs(lat - self.best[i])
        if self.worst is not None:
            self.beside = (self.beside + [lat])[-3:]                    # one wrong picture must not count
            self.worst[i] = np.nanmax([self.worst[i], abs(float(np.median(self.beside)))])
            if self.beside_at is not None:
                self.beside_at[i] = float(np.median(self.beside))
        if self.used and abs(lat) < 0.12:                          # not while the camera drives alone, not after a fall
            self.missed[(i - np.arange(4)) % len(self.missed)] = lat - self.best[i]
        n, back = len(self.level), int(0.65 / STEP)
        place = (i - np.arange(back)) % n
        if abs(lat) > self.EDGE and self.wide_lap[i] != self.laps:       # on the solid line: remember the place
            around = (i + np.arange(-int(0.15 / STEP), int(0.15 / STEP) + 1)) % n
            self.wide_lap[around] = self.laps
            self.level[around] *= 0.85
        if abs(lat) > 0.075 or wrong > 0.070:
            self.level[place] *= 1 - self.DOWN
        elif abs(lat) < 0.055 and wrong < 0.038:
            self.level[place] *= 1 + self.UP
        np.clip(self.level, 0.6, self.FASTER, out=self.level)

    def stay(self):
        """(smallest, largest) wheel value that is right here: (0, 100), but in a corner that needs the full
        lock the wheel must stay at that end. There the dashes leave the picture at the side and only the
        next bend, the other way, is still seen: by the camera alone the car opens the wheel too early
        and runs wide."""
        n, i = len(self.full), int(self.at / STEP)
        side, past = 0, 0
        for past in range(0, int(0.24 / STEP)):                       # in such a corner, or just behind it
            side = int(self.full[(i - past) % n])
            if side:
                break
        if not side:
            return 0.0, 100.0
        end = i - past
        while self.full[(end + 1) % n] == side and end - i < n:
            end += 1
        # how far the car still has to turn until it points along the line behind the corner (radians).
        # It goes on turning for 0.2 s after the wheel is opened: about 27 degrees
        rest = side * float(_wrap(self.heading[(end + 4) % n] - (self.dir - self.drift)))
        if rest < -1.0 and past == 0:
            rest += 2 * np.pi                                         # a corner of more than half a turn
        if past == 0:
            self.freed = None
        # once the wheel was let go behind this corner it stays free: when the next corner turns the other
        # way, the car seems to have something left to turn here, but that is the new corner
        if rest < 0.2 or (past > 0 and (rest < self.REST or self.freed == end % n)):
            if past > 0:
                self.freed = end % n
            return 0.0, 100.0
        return (0.0, self.HOLD_LOCK) if side < 0 else (100.0 - self.HOLD_LOCK, 100.0)

    def comes_out(self):
        """In a corner that needs the full lock: how far beside the dashes, to the outer side, the car will come
        when it goes on at full lock from here (simulator metres). None = not in such a corner."""
        n, i = len(self.full), int(self.at / STEP)
        side = next((int(self.full[(i - k) % n]) for k in range(int(0.12 / STEP)) if self.full[(i - k) % n]), 0)
        self.out_side = side
        if not side or self.line is None or self.safe_age > 2 or self.misfit > self.TRUST:
            return None
        bend = side * (self.circle[0] if side < 0 else self.circle[1])
        line = self.line
        way = np.gradient(line, axis=0)
        way /= np.maximum(np.hypot(*way.T), 1e-9)[:, None]
        out = 0.0
        for a in np.arange(0.0, 0.62, 0.02):                            # the circle, 2 cm by 2 cm
            x, y = np.sin(bend * a) / bend, (1.0 - np.cos(bend * a)) / bend
            j = int(np.hypot(line[:, 0] - x, line[:, 1] - y).argmin())
            if j >= len(line) - 2:
                break
            beside = (y - line[j, 1]) * way[j, 0] - (x - line[j, 0]) * way[j, 1]     # + = right of the dashes
            out = max(out, -side * float(beside))
            if side * float(bend * a - np.arctan2(way[j, 1], way[j, 0])) > 0.05 and a > 0.04:
                break                                                   # it points along the line: the corner is done
        return out

    def calm(self, wheel_range, pull: float = 0.0):
        """Wide road, fast car: the map knows how much wheel the next piece needs. More than CALM beside
        that is only allowed when the car is far from the best way. Without this a fast car answers a small
        mistake with the whole wheel and swings left and right on the straight, three times a second."""
        n, i = len(self.lock), int(self.at / STEP)
        need = np.clip(self.lock[(i + np.arange(-int(0.10 / STEP), int(0.55 / STEP))) % n], -1, 1) * 50.0 + 50.0 - pull
        off = abs(float(np.median(self.beside))) if len(self.beside) else 0.0
        room = self.CALM + self.CALM_MORE * max(0.0, off - 0.05)
        low, high = max(wheel_range[0], float(need.min()) - room), min(wheel_range[1], float(need.max()) + room)
        return (low, high) if low < high else wheel_range

    def limit(self, ahead_s: float = 0.0, fast: bool = False) -> float:
        """The fastest speed allowed here (simulator m/s) because of a corner that needs the full
        lock. Measured on the car: it runs clean at full speed everywhere, except in such a corner (on
        board 1 the left one in the middle) and on the way out of it."""
        v = self.wanted_fast if fast else self.wanted
        look = int(1.2 / STEP)
        i = (int(self.at / STEP) + np.arange(look)) % len(v)
        d = np.arange(look) * STEP
        return float(np.sqrt((v[i] ** 2 + 2 * self.BRAKE * np.maximum(0.0, d - ahead_s * v[i][0].clip(0, 1))).min()))

    def dare(self) -> float:
        """What was learned for the next 25 cm: 1 = as fast as by the camera alone, 1.2 = 20% faster."""
        i = (int(self.at / STEP) + np.arange(int(0.45 / STEP))) % len(self.quick)
        return float(self.quick[i].min())

    def care(self) -> float:
        """Mode "map": part of the chosen speed for the next 15 cm, learned lap by lap (1 = all of it)."""
        i = (int(self.at / STEP) + np.arange(int(0.28 / STEP))) % len(self.careful)
        return float(self.careful[i].min())

    def _learn_speed(self) -> None:
        """After every lap: faster where the way bends gently and the car stayed near the middle. A sharp
        corner is never driven faster than by the camera alone (that speed is measured on the car), and
        only a place where the car nearly left the road becomes slower."""
        n = len(self.best)
        full = np.any([np.roll(self.full != 0, i) for i in range(-8, 3)], 0)
        after = np.any([np.roll(full, i) for i in range(1, int(self.OUT / STEP))], 0) & ~full
        lock = np.abs(self.lock)
        # sharp: here, or up to 45 cm further on (simulator: 0.8 m)
        sharp = np.any([np.roll(lock > self.GENTLE, -i) for i in range(-3, int(0.8 / STEP))], 0) | full | after
        if self.quick is None:
            self.quick, self.worst, self.careful = np.ones(n), np.full(n, np.nan), np.ones(n)
        elif np.isfinite(self.worst).mean() > 0.5:
            see = np.nan_to_num(self.worst, nan=0.09)
            # mode "map": slower in the 35 cm before a place where the car came near the solid line, and
            # back to the speed that the user chose when it stays clean there
            near = np.max([np.roll(see, -i) for i in range(-2, int(0.65 / STEP))], 0)
            # (on a wide road only a little: there the car was still on the road, and the laps got slower and slower)
            down, least = (0.96, 0.92) if self.corners and self.room >= self.WIDE else (0.90, 0.75)
            slow_from, fast_to = 0.095 + self.room, 0.075 + self.room
            if self.inside:
                slow_from, fast_to, down, least = self.wheel_on_line() + 0.012, self.wheel_on_line() - 0.004, 0.92, 0.60
            self.careful = np.clip(self.careful * np.where(near > slow_from, down, np.where(near < fast_to, 1.04, 1.0)), least, 1.0)
            soon = np.max([np.roll(see, -i) for i in range(-2, int(0.8 / STEP))], 0)
            self.quick *= np.where(soon > 0.125, 0.94, np.where(soon < 0.085, 1.07, 1.0))
            self.quick = np.clip(self.quick, np.where(full | after, 1.0, 0.90), np.where(sharp, 1.0, 1.35))
            self.worst[:] = np.nan
        self.wanted = np.where(full, self.LEFT, np.where(after, self.LEFT_OUT, self.FAST_END))
        # mode "map": the user chooses the speed; only this corner is held back, as little as needed
        self._learn_corners()
        self.wanted_fast = np.where(full, self.MAP_LEFT, np.where(after, self.MAP_OUT, 9.0)) * self.slower
        if self.inside:                                                # slower turns tighter
            bends = np.maximum(np.abs(_smooth(self.best_bend, 2)), 0.3)
            self.wanted_fast = np.minimum(self.wanted_fast, np.maximum(self.TURN / bends, self.LEAST_SPEED))

    def wheel_on_line(self) -> float:
        """So far beside the dashes (simulator metres) a wheel begins to touch the solid line."""
        return max(0.03, self.half_road - self.HALF_CAR)

    def _learn_corners(self) -> None:
        """A corner that needs the full lock: the car cannot turn more there, but a slower car turns
        tighter (seen in the videos: at 48 cm/s it came out 10 cm beside the dashes, at 32 cm/s 5 cm).
        So when it came out too wide, it drives the whole corner a little slower in the next lap, and
        a little faster again when it was clean."""
        n = len(self.full)
        starts = np.flatnonzero((self.full != 0) & (np.roll(self.full, 1) == 0))
        before, self.pace, self.slower = self.pace, {}, np.ones(n)
        for s in map(int, starts):
            side, size = -int(self.full[s]), 1                          # + = the outer side is to the right
            while self.full[(s + size) % n] == self.full[s] and size < n:
                size += 1
            pace = 1.0
            for z, old in before.items():                               # the same corner, one lap ago
                if min((z - s) % n, (s - z) % n) <= int(0.3 / STEP):
                    pace = old
            if self.corners and self.beside_at is not None:
                out = side * self.beside_at[(s + size - int(0.10 / STEP) + np.arange(int(0.50 / STEP))) % n]
                if np.isfinite(out).any():
                    wide = np.nanmax(out)
                    if self.inside or self.broad:
                        pace *= 0.94 if wide > self.wheel_on_line() + 0.012 else 1.03 if wide < self.wheel_on_line() else 1.0
                    else:
                        pace *= 0.94 if wide > 0.085 + self.room else 1.02 if wide < 0.060 + self.room else 1.0
            self.pace[s] = pace = float(np.clip(pace, self.SLOWEST_PACE, self.FASTEST_PACE if self.broad and not self.inside else 1.0))
            self.slower[(s + np.arange(-int(0.25 / STEP), size + int(self.OUT / STEP))) % n] = pace
        if self.beside_at is None or len(self.beside_at) != n:
            self.beside_at = np.zeros(n)
        self.beside_at[:] = np.nan

    def speed(self, ahead_s: float = 0.0) -> float:
        """The speed for the place where the car is now (simulator m/s)."""
        n = len(self.level)
        v = np.sqrt(self.GRIP / np.maximum(np.abs(self.best_bend), 0.3)) * self.level
        v = np.where(self.tight, np.minimum(v, self.LIMIT), v)
        look = int(1.6 / STEP)
        i = (self.here + np.arange(look)) % n
        v = np.clip(v[i], self.SLOWEST, self.FASTEST)
        d = np.arange(look) * STEP
        return float(np.sqrt((v ** 2 + 2 * self.BRAKE * np.maximum(0.0, d - ahead_s * v[0])).min()))


# ---------------------------------------------------------------------- the best way around
def best_way(bend, tight_left, tight_right, room=0.045):
    """Metres to the right of the dashed line at every point of the lap: near the middle of the road,
    never tighter than the car can turn (tight_left / tight_right, 1/metres), and as soft as possible.
    Returns (metres to the right, how much that way bends)."""
    n = len(bend)
    I = np.eye(n)
    D2 = (np.roll(I, 1, 1) - 2 * I + np.roll(I, -1, 1)) / STEP ** 2
    D2 = sum(np.roll(D2, i, 0) for i in (-1, 0, 1)) / 3
    D3 = (np.roll(D2, -1, 0) - D2) / STEP
    b = _smooth(bend, 1)
    off = np.zeros(n)

    def bending(off):                                    # of a line `off` to the right of the middle
        return b / np.clip(1 - b * off, 0.3, 3) + D2 @ off
    for _ in range(40):
        k = bending(off)
        G = np.diag((b / np.clip(1 - b * off, 0.3, 3)) ** 2) + D2
        over = np.maximum(0, k - tight_right) - np.maximum(0, -k - tight_left)
        u = off / room
        g = off / room ** 2 * (0.2 + 2 * u * u)
        H = np.diag((0.2 + 6 * u * u) / room ** 2)
        g = g + G.T @ (40.0 * over + 0.05 * k) + 2e-3 * D3.T @ (D3 @ off + (np.roll(b, -1) - b) / STEP)
        H = H + G.T @ ((40.0 * (over != 0) + 0.05)[:, None] * G) + 2e-3 * D3.T @ D3
        step = np.linalg.solve(H, -g)
        size = float(np.abs(step).max())
        off = off + step * min(1.0, 0.02 / max(size, 1e-9))
        if size < 3e-4:
            break
    return off, bending(off)
