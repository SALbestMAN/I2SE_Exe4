"""
The car learns about ITSELF while it drives (never about the track).

No car drives exactly straight with the wheel in the middle: this one pulls to the right, 1 to 2
degrees. A program that does not know this comes late into every left turn and early into every
right turn, and swings from side to side when the car is fast.

So with every picture the program compares two things: where the line SHOULD be now, after the wheel
and speed commands it sent, and where the line really is. If the car always ends up a little more to
one side, the number `pull` is corrected a little.

Nothing about the shape of the track is kept, so it works the same on a track it has never seen.
The number changes slowly and only between fixed limits: one bad picture cannot spoil the driving.
"""

from __future__ import annotations

import numpy as np


class CarLearner:
    START = 1.3              # degrees to the right (measured from three races filmed from above)
    LEFT, RIGHT = 1.27, 1.23 # the wheels turn this much more while racing than in the slow circles
                             # written in car.json (measured from above, 27 Dec: 18 and 26 degrees)
    LIMIT = (-1.0, 4.0)      # never outside this
    RATE = 0.004             # part of the error that is corrected with every picture (about 10 s)
    PICTURES = 5             # compare a picture with the one this many pictures earlier
    PLACES = (0.12, 0.22)    # how far ahead the line is compared (simulator metres)

    def __init__(self):
        self.pull = self.START
        self.reset()

    def reset(self) -> None:
        """Forget the last pictures (what was learned about the car stays)."""
        self.lines, self.moves = [], []

    @staticmethod
    def _at(line, ahead):
        """How far to the right the line is, `ahead` metres in front of the car (None = not seen there)."""
        line = line[int(np.argmin(np.hypot(line[:, 0], line[:, 1]))):]
        far = np.flatnonzero(line[:, 0] >= ahead)
        return float(line[far[0], 1]) if len(line) >= 3 and len(far) and line[0, 0] <= ahead else None

    def picture(self, line, wheel_deg: float, step: float, wheelbase: float, delay: float) -> None:
        """Call once per picture.
        line       middle line on the floor (N x 2: ahead, right), or None if the dashes were not seen
        wheel_deg  front wheel angle of the command sent after this picture, without the pull
        step       metres the car drives until the next picture
        delay      pictures between a command and the first picture that shows it"""
        self.lines = (self.lines + [line])[-self.PICTURES - 1:]
        n, late = self.PICTURES, int(round(delay))
        old, now = self.lines[0], self.lines[-1]
        if len(self.lines) > n and old is not None and now is not None and len(self.moves) >= n + late:
            k = len(self.moves) - n - late
            self._compare(old, now, self.moves[k:k + n], wheelbase)
        self.moves = (self.moves + [(wheel_deg, step)])[-40:]

    def _compare(self, old, now, moves, wheelbase) -> None:
        way = sum(m[1] for m in moves)
        if way < 0.04:
            return                                          # hardly moved
        x = y = th = 0.0
        for angle, step in moves:                           # drive the commands on the floor
            x, y = x + step * np.cos(th), y + step * np.sin(th)
            th += step * np.tan(np.radians(angle + self.pull)) / wheelbase
        d = old - (x, y)
        should = np.stack([d[:, 0] * np.cos(th) + d[:, 1] * np.sin(th),
                           -d[:, 0] * np.sin(th) + d[:, 1] * np.cos(th)], 1)
        extra = []
        for ahead in self.PLACES:
            a, b = self._at(should, ahead), self._at(now, ahead)
            if a is None or b is None or abs(b - a) > 0.05:
                return                                      # not seen, or not the same line
            extra.append((a - b) / (ahead + way / 2))       # radians turned more to the right
        error = np.degrees(np.arctan(np.mean(extra) * wheelbase / way))
        self.pull = float(np.clip(self.pull + self.RATE * np.clip(error, -5, 5), *self.LIMIT))
