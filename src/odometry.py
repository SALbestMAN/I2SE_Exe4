"""
Floor odometry: how far and how much the car really moved, measured from its own camera.

Every picture is turned into a small map of the floor seen from above (camera model). Points of
that map are followed into the next picture, and the best rotation + shift between the two maps is
the motion of the car. Between two pictures the car moves less than half the distance between two
dashes, so one dash is never mistaken for the next one - that is why EVERY picture is used.

Units: simulator metres (like the rest of the controller; / world_scale = real metres).
"""

from __future__ import annotations

import cv2
import numpy as np

from geometry import CameraGeometry


class FloorOdometry:
    NEAR, FAR, SIDE = 0.09, 0.50, 0.28     # part of the floor that is used (metres)
    PX = 400.0                             # map pixels per metre
    TURN_SCALE = 1.10                      # turning is measured 10 to 19% too small (docs/speed_and_turn.md)
    MAX_STEP = 0.06                        # metres between two pictures: more is a mistake

    def __init__(self, cam: CameraGeometry | None = None):
        self.cam = cam or CameraGeometry()
        self.prev = None
        self.move = None                       # 2x3: floor points of the last picture -> this picture
        self._turns = []                       # turning between the last pictures (radians, + = right)
        self._old = 99                         # pictures since `move` was measured
        self._step = 0.0                       # last measured distance
        self._band = self._window = None       # far part of the last picture
        self._map = None

    def _top_view(self, frame):
        H, W = frame.shape[:2]
        if self._map is None or self._map[0] != (W, H):
            f = self.FAR - (np.arange(int((self.FAR - self.NEAR) * self.PX)) + 0.5) / self.PX
            r = (np.arange(int(2 * self.SIDE * self.PX)) + 0.5) / self.PX - self.SIDE
            R, F = np.meshgrid(r, f)
            u, v = self.cam.from_ground(F.ravel(), R.ravel(), W, H)
            u, v = (np.asarray(a, np.float32).reshape(F.shape) for a in (u, v))
            seen = ((u > 2) & (u < W - 3) & (v > 2) & (v < H - 3)).astype(np.uint8) * 255
            self._map = ((W, H), u, v, cv2.erode(seen, np.ones((9, 9), np.uint8)))
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.remap(grey, self._map[1], self._map[2], cv2.INTER_LINEAR)

    def _far_turn(self, frame) -> float | None:
        """How far the car turned since the last picture (radians, + = right), from the far part of
        the picture. Far things only shift sideways when the car turns, and stay sharp when it is fast."""
        H, W = frame.shape[:2]
        top = int(self.cam.horizon * H)
        band = cv2.cvtColor(frame[top:top + H // 8], cv2.COLOR_BGR2GRAY)
        band = cv2.resize(band, (640, 45)).astype(np.float32)
        band -= cv2.GaussianBlur(band, (0, 0), 12)
        prev, self._band = self._band, band
        if prev is None:
            return None
        if self._window is None:
            self._window = cv2.createHanningWindow((640, 45), cv2.CV_32F)
        (dx, _), sure = cv2.phaseCorrelate(prev, band, self._window)
        turn = -dx / 640.0 * 2.0 * np.tan(np.radians(self.cam.hfov_deg) / 2)
        return float(turn) if sure > 0.15 and abs(turn) < 0.25 else None

    def update(self, frame):
        """Motion since the last call: (distance, turn in radians) or None if unsure.
        self.move is always filled in: measured, or else the best guess."""
        turn = self._far_turn(frame)
        guess = None
        if turn is not None:
            c, s = np.cos(turn), np.sin(turn)
            guess = np.array([[c, s, -self._step * c], [-s, c, self._step * s]])
        out = self._measure(frame, guess)
        if out is not None:
            self._step, self._old = out[0], 0
        else:
            self._old += 1
            if guess is not None:
                self.move = guess
            elif self._old > 3:
                self.move = None
        self._turns = (self._turns + [0.0 if self.move is None else
                                      float(np.arctan2(-self.move[1, 0], self.move[0, 0]))])[-5:]
        return out

    def turn_rate(self, fps: float) -> float:
        """How fast the car turns now: degrees per second, + = right (mean of the last 5 pictures).
        For the overlay, the log and the page; the driving uses `move` itself."""
        return float(np.degrees(np.mean(self._turns or [0.0])) * fps * self.TURN_SCALE)

    def _measure(self, frame, guess):
        cur = self._top_view(frame)
        prev, self.prev = self.prev, cur
        if prev is None:
            return None
        pts = cv2.goodFeaturesToTrack(prev, 120, 0.02, 5, mask=self._map[3])
        if pts is None or len(pts) < 8:
            return None

        def floor(p):
            return np.stack([self.FAR - p[:, 1] / self.PX, p[:, 0] / self.PX - self.SIDE], 1)

        lk = dict(winSize=(17, 17), maxLevel=2)
        start, flags = None, 0
        if guess is not None:                  # begin the search where the turn has moved the points
            g = floor(pts[:, 0]) @ guess[:, :2].T + guess[:, 2]
            start = np.stack([(g[:, 1] + self.SIDE) * self.PX, (self.FAR - g[:, 0]) * self.PX], 1)
            start, flags = np.array(start, np.float32, order="C").reshape(-1, 1, 2), cv2.OPTFLOW_USE_INITIAL_FLOW
        new, ok, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, start, flags=flags, **lk)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, new, pts.copy() if flags else None, flags=flags, **lk)
        good = (ok[:, 0] == 1) & (ok2[:, 0] == 1) & (np.abs(back - pts).max(axis=(1, 2)) < 1.0)
        if good.sum() < 8:
            return None
        M, inl = cv2.estimateAffinePartial2D(floor(pts[good][:, 0]), floor(new[good][:, 0]),
                                             ransacReprojThreshold=0.004)
        if M is None or inl.sum() < max(8, 0.4 * good.sum()):
            return None
        scale = float(np.hypot(M[0, 0], M[1, 0]))
        step = float(np.hypot(M[0, 2], M[1, 2]))
        right = float(np.arctan2(-M[1, 0], M[0, 0]))
        if abs(scale - 1) > 0.08 or step > self.MAX_STEP:
            return None
        if guess is not None and abs(right - np.arctan2(guess[0, 1], guess[0, 0])) > 0.05:
            return None                        # does not fit what the far part of the picture shows
        self.move = M
        return step, -right
