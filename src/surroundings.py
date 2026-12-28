"""
Surroundings: where is the car on the road, and what comes next?

Every picture answers four questions, in real centimetres and degrees:

    position    how far the middle of the car is from the dashed line   (+ = right of it)
    left/right  how far it is to the left and to the right solid line
    angle       direction of the car compared with the road             (+ = it points to the right)
    ahead       what the camera sees next: straight, left corner or right corner, and how far away

The camera looks forward: the road beside the car is not in the picture any more. The line that was
seen a moment ago is therefore moved along with the car (floor odometry) until it lies under the car.

This only describes the road for the overlay, the log and the page. The steering reads the same line
by itself (controller_simple.py).
"""

from __future__ import annotations

import numpy as np

SCALE = 1.86                         # simulator metres for one real metre
CAMERA = 0.045                       # simulator metres: the camera sits this far in front of the car's middle


class Surroundings:
    HALF_ROAD = 0.11                 # simulator metres, dashed line to solid line, until it was measured
    CORNER = 25.0                    # degrees the visible line must turn to be called a corner

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.under = np.zeros((0, 2))                        # the dashed line close to the car
        self.half = {-1: self.HALF_ROAD, 1: self.HALF_ROAD}  # dashed line to the left / right solid line

    def update(self, move, chain, sides) -> dict | None:
        """move  = floor movement since the last picture (FloorOdometry.move)
        chain = dashes in front of the camera (N x 2: ahead, right) or None
        sides = solid lines: (points, metres to the right of the dashed line)
        Returns the numbers, or None while the line is not known."""
        if move is None:
            self.under = self.under[:0]
        elif len(self.under):
            self.under = self.under @ move[:, :2].T + move[:, 2]
        for _, off in sides:
            side = 1 if off > 0 else -1
            self.half[side] += 0.05 * (float(np.clip(abs(off), 0.08, 0.15)) - self.half[side])
        if chain is not None and len(chain) >= 2:
            # the first two dashes are measured best: keep them, a point every cm
            a, b = chain[0], chain[1]
            t = np.linspace(0.0, 1.0, max(2, int(np.hypot(*(b - a)) / 0.0186)))[:, None]
            new = a + t * (b - a)
            self.under = np.vstack([self.under[self.under[:, 0] < a[0]], new])
        self.under = self.under[(self.under[:, 0] > -0.20) & (np.abs(self.under[:, 1]) < 0.25)][-60:]
        p = self.under
        near = np.abs(p[:, 0] + CAMERA) < 0.06 if len(p) else np.zeros(0, bool)
        if near.sum() < 4:
            if chain is None or len(chain) < 2 or chain[0][0] > 0.20:
                return None
            p, near = np.asarray(chain[:2], float), np.array([True, True])    # just started: straight back
        x, y = p[near, 0] + CAMERA, p[near, 1]
        slope, right = np.polyfit(x, y, 1)                   # the line beside the middle of the car
        angle = float(np.arctan(slope))
        position = -right * np.cos(angle)
        what, far = self._ahead(chain)
        cm = 100.0 / SCALE
        return dict(position=position * cm, left=(self.half[-1] + position) * cm, right=(self.half[1] - position) * cm,
                    angle=-float(np.degrees(angle)), ahead=what, ahead_cm=far * cm)

    def _ahead(self, chain):
        """Straight, or the first corner that is seen, and the way to it."""
        if chain is None or len(chain) < 3:
            return "", 0.0
        d = np.diff(np.asarray(chain, float), axis=0)
        way = float(np.hypot(*chain[0])) + np.cumsum(np.hypot(*d.T))
        turn = np.degrees(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))
        turn -= turn[0]
        big = np.flatnonzero(np.abs(turn) > self.CORNER)
        if not len(big):
            return "straight", float(way[-1])
        first = int(np.flatnonzero(np.abs(turn) > 0.3 * self.CORNER)[0])
        return ("right corner" if turn[big[0]] > 0 else "left corner"), float(way[max(0, first - 1)])
