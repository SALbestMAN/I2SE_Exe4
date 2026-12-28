"""
A corner that is tighter than the car can turn, on a narrow road: at full lock the car would still come out
over the outer solid line. A driver in a narrow street rolls back a little with the wheels turned the other
way: that turns the car further into the corner, and then it fits. This class only decides when.
"""

from __future__ import annotations


class TightTurn:
    OVER = 0.055              # simulator metres beside the dashes at the way out: more does not fit (3 real cm)
    FITS = 0.030              # rolling back until it is expected to come out this near
    SURE = 2                  # pictures in a row that must say so
    LEAST_S, MOST_S = 0.30, 0.80    # seconds of rolling back
    AGAIN_S = 0.70            # not again right after it
    TIMES = 2                 # at most so often in one corner
    NEW_CORNER_S = 2.5        # so long without a tight corner: the next one is a new one

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.back_since, self.ended, self.count, self.times, self.last = None, -9.0, 0, 0, -9.0
        self.first = False           # True in the picture in which it begins to roll back

    def update(self, now: float, out: float | None) -> bool:
        """out = how far beside the dashes the car will come out (TrackMap.comes_out), None = no tight corner
        here. Returns True while it has to roll back."""
        self.first = False
        if out is not None:
            if now - self.last > self.NEW_CORNER_S:
                self.times = 0
            self.last = now
        if self.back_since is not None:
            gone = now - self.back_since
            if gone > self.MOST_S or (gone > self.LEAST_S and (out is None or out < self.FITS)):
                self.back_since, self.ended, self.count = None, now, 0
            return self.back_since is not None
        self.count = self.count + 1 if out is not None and out > self.OVER else 0
        if self.count >= self.SURE and self.times < self.TIMES and now - self.ended > self.AGAIN_S:
            self.back_since, self.times, self.first = now, self.times + 1, True
            return True
        return False
