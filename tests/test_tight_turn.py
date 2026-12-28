"""Stay inside the lines: rolling back a little in a corner that is too tight."""

import unittest

import numpy as np
from helpers import bean_track, drive_on

from tight_turn import TightTurn
from track_map import STEP, TrackMap


class Decide(unittest.TestCase):
    def test_a_corner_that_fits_needs_no_rolling_back(self):
        t = TightTurn()
        self.assertFalse(any(t.update(k * 0.04, 0.03) for k in range(50)))

    def test_rolls_back_until_it_fits(self):
        t = TightTurn()
        said = [t.update(k * 0.04, 0.09 if k < 14 else 0.01) for k in range(30)]
        self.assertFalse(said[0])                       # one picture alone may be wrong
        self.assertTrue(said[1])
        self.assertFalse(said[14])

    def test_never_longer_than_allowed_and_not_again_and_again(self):
        t = TightTurn()
        said = [t.update(k * 0.04, 0.2) for k in range(100)]
        longest = max(len(run) for run in "".join("x" if s else " " for s in said).split())
        self.assertLessEqual(longest * 0.04, t.MOST_S + 0.08)
        self.assertEqual(sum(b and not a for a, b in zip(said, said[1:])), t.TIMES)


class ComesOut(unittest.TestCase):
    def corner(self, radius):
        """The car stands on the dashes at the beginning of a left half circle."""
        m = TrackMap()
        a = np.arange(0, 60) * STEP
        inside = np.minimum(a, np.pi * radius) / radius
        x = radius * np.sin(inside) - np.maximum(0, a - np.pi * radius)
        y = -radius * (1 - np.cos(inside))
        m.line, m.full, m.circle, m.safe_age, m.misfit = np.c_[x, y], np.full(50, -1), (1 / 0.27, 1 / 0.17), 0, 0.05
        return m.comes_out()

    def test_only_a_corner_tighter_than_the_car_comes_out_wide(self):
        self.assertLess(self.corner(0.30), 0.02)
        self.assertGreater(self.corner(0.16), 0.10)

    def test_nothing_to_say_outside_of_such_a_corner(self):
        m = TrackMap()
        for move, line, step, _ in drive_on(bean_track(), 1.6):
            m.picture(move, line, step)
        m.plan(9.0, 9.0)                                # turns so tightly that every corner fits
        self.assertIsNone(m.comes_out())


if __name__ == "__main__":
    unittest.main()
