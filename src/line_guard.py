"""
Line guard: stay on your own dashed line.

In a corner the camera also sees the dashed line of a neighbour part of the track, the number written on
the board or gaps between floor tiles, and for a moment our own line can be out of the picture. The line
cannot jump: what is seen now must continue the line that was known a moment ago, moved along with the
car. If it does not, the car keeps driving by the known line. Every dash that lies near the known line
puts it back in its place, so it stays right until the camera sees the whole row again.

Units: simulator metres on the floor, (ahead, right) of the camera.
"""

from __future__ import annotations

import numpy as np

STEP = 0.02


def _even(line: np.ndarray) -> np.ndarray:
    """The same line with a point every STEP."""
    way = np.r_[0.0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    q = np.arange(0.0, way[-1] + 1e-6, STEP)
    return np.stack([np.interp(q, way, line[:, 0]), np.interp(q, way, line[:, 1])], 1)


class LineGuard:
    JUMP = 0.12              # metres (6.5 real cm): a line further beside the known one is another line
    NEAR = 0.45              # metres in front of the camera that are compared
    LONG, LONG_MAP = 14, 30  # pictures (0.55 s, with a map 1.2 s) that the known line is believed alone
    MORE = 0.35              # metres the line is continued with its last bend (without a map)
    MATCH = 0.15             # metres: a dash this near to the known line belongs to it

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.line, self.age, self.mapped = None, 99, False

    def _longer(self, line: np.ndarray) -> np.ndarray:
        """The line continued at its far end, bending on like its last part."""
        if len(line) < 6:
            return line
        d = np.diff(line, axis=0)
        h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        k = min(len(h) - 1, 10)
        bend = float(np.clip((h[-1] - h[-1 - k]) / k, -0.13, 0.13))
        a = h[-3:].mean() + bend * np.arange(1, int(self.MORE / STEP))
        return np.vstack([line, line[-1] + np.cumsum(np.stack([np.cos(a), np.sin(a)], 1) * STEP, 0)])

    def _put_back(self, dashes) -> int:
        """Move the known line onto the dashes that lie near it. Returns how many dashes fit."""
        P = np.array([d[:2] for d in dashes], float) if dashes else np.zeros((0, 2))
        P = P[np.hypot(*P.T) < 0.55] if len(P) else P
        fits = 0
        for reach in (self.MATCH, 0.7 * self.MATCH, 0.5 * self.MATCH):
            if len(P) == 0 or len(self.line) < 5:
                return 0
            j = ((P[:, None] - self.line[None]) ** 2).sum(2).argmin(1)
            T = np.gradient(self.line, axis=0)
            T = T / np.maximum(np.hypot(*T.T), 1e-9)[:, None]
            normal = np.stack([-T[j, 1], T[j, 0]], 1)
            off = ((P - self.line[j]) * normal).sum(1)
            ok = (np.abs(off) < reach) & (j > 0) & (j < len(self.line) - 1)
            fits = int(ok.sum())
            if fits == 0:
                return 0
            p, n, r = P[ok], normal[ok], off[ok]
            c = p.mean(0)
            q = p - c
            # small shift and turn that brings the line to the dashes; careful with only one or two
            J = np.stack([n[:, 0], n[:, 1], -q[:, 1] * n[:, 0] + q[:, 0] * n[:, 1]], 1)
            H = J.T @ J + np.diag([0.15, 0.15, 0.004])
            s = np.linalg.solve(H, J.T @ r)
            t = float(np.clip(s[2], -0.2, 0.2))
            R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            self.line = (self.line - c) @ R.T + c + s[:2]
        return fits

    def update(self, move, seen, dashes=None):
        """move = floor movement since the last picture (FloorOdometry.move), seen = the line of this
        picture on the floor or None, dashes = every dash of the picture (ahead, right, ...).
        Returns the line to drive by when `seen` is nothing or another line, else None."""
        self.age += 1
        if self.line is not None and move is not None:
            self.line = self.line @ move[:, :2].T + move[:, 2]
        seen = _even(seen) if seen is not None and len(seen) >= 2 else None
        if self.line is None or self.age > (self.LONG_MAP if self.mapped else self.LONG):
            if seen is not None:
                self.line, self.age, self.mapped = self._longer(seen), 0, False
            return None
        if seen is not None:
            part = seen[np.hypot(*seen.T) < self.NEAR]
            part = part if len(part) else seen[:3]
            away = np.sqrt(((part[:, None] - self.line[None]) ** 2).sum(2)).min(1)
            if np.median(away) <= self.JUMP:
                self.line, self.age, self.mapped = self._longer(seen), 0, False
                return None
        if self._put_back(dashes) >= 2:
            self.age = max(0, self.age - 2)                         # it is surely still our line
        return self.line

    def know(self, line) -> None:
        """With a map: the whole way in front of the car is known, also what is not seen yet."""
        self.line, self.mapped = np.array(line, float), True

    def tell(self, detector) -> None:
        """Let the detector look for the next row of dashes at the right place."""
        P = self.line[(self.line[:, 0] > 0.04) & (np.hypot(*self.line.T) < 0.5)]
        if len(P) < 6 or not hasattr(detector, "_middle"):
            return
        d = np.gradient(P, axis=0)
        d = d / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
        detector.prev_chain = [(*map(float, P[i]), *map(float, d[i]), 0.05) for i in range(0, len(P), 4)]
        detector._middle, detector._chain_age, detector._gone = P.copy(), 1, 0
        detector._full, detector._full_age = P.copy(), 3
