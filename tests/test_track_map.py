"""The map: empty at every START, closed after one lap, right length, right place."""

import unittest

import numpy as np
from helpers import CM, bean_track, drive_on

from track_map import TrackMap


def drive(m, laps, noise=0.0, blind=(), seed=1):
    """Drives, returns the laps where the map was closed and the final true laps."""
    ready, true = None, 0.0
    for move, line, step, true in drive_on(bean_track(), laps, noise=noise, seed=seed):
        m.picture(move, None if any(a < true < b for a, b in blind) else line, step)
        if m.ready and ready is None:
            ready = true
            m.plan(3.5, 5.0)
    return ready, true


class Map(unittest.TestCase):
    def test_nothing_is_known_at_start(self):
        m = TrackMap()
        self.assertFalse(m.ready)
        self.assertEqual((m.driven, len(m.drawing)), (0.0, 0))

    def test_not_ready_before_the_lap_is_finished(self):
        m = TrackMap()
        ready, _ = drive(m, 0.9)
        self.assertIsNone(ready)

    def test_closed_once_with_the_right_length(self):
        for noise in (0.0, 0.01):
            m = TrackMap()
            ready, true = drive(m, 3.4, noise)
            self.assertIsNotNone(ready)
            self.assertTrue(1.0 <= ready < 1.5, ready)
            self.assertAlmostEqual(m.length / CM, 315, delta=10)
            self.assertAlmostEqual(m.driven, true, delta=0.08)

    def test_place_is_kept_when_the_line_is_not_seen(self):
        m = TrackMap()
        _, true = drive(m, 3.0, 0.005, blind=((2.2, 2.3),))
        self.assertAlmostEqual(m.driven, true, delta=0.1)

    def test_reset_forgets_the_track(self):
        m = TrackMap()
        drive(m, 1.6)
        self.assertTrue(m.ready)
        m.reset()
        self.assertFalse(m.ready)
        self.assertEqual(m.driven, 0.0)

    def test_the_best_way_stays_on_the_road(self):
        m = TrackMap()
        drive(m, 1.6)
        self.assertLess(np.abs(m.best).max(), m.EDGE)


class WideRoad(unittest.TestCase):
    def drive(self, spoil=False):
        m, seen = TrackMap(), []
        rng = np.random.default_rng(3)
        for move, line, step, true in drive_on(bean_track(), 9.0):
            m.corners, m.room = True, 0.035
            if spoil and len(line) > 3:
                line = line + np.c_[np.zeros(len(line)), rng.normal(0, 0.03, len(line))]
            m.picture(move, line, step)
            if m.ready:
                if m.best is None or not seen or seen[-1][1] != m.laps:
                    m.plan(3.5, 5.0)
                m.ahead(line, 1.3)
                seen.append((true, m.laps, m.check(), m.shift() if m.sure else None))
        return m, seen

    def test_a_good_drawing_is_used_and_the_speed_goes_up_one_gear_a_lap(self):
        m, seen = self.drive()
        self.assertTrue(m.sure)
        gears = [m.GEARS.index(s[3]) for s in seen if s[3]]
        self.assertEqual(gears[0], 0)
        self.assertGreater(gears[-1], 2)
        self.assertLessEqual(max(np.diff(gears)), 1)

    def test_laps_are_not_lost_when_the_track_is_drawn_again(self):
        m = TrackMap()
        m.POOR = m.GOOD = -1.0                                 # nothing is good enough
        true = 0.0
        for move, line, step, true in drive_on(bean_track(), 6.8):
            m.corners, m.room = True, 0.035
            m.picture(move, line, step)
            if m.ready:
                if m.best is None:
                    m.plan(3.5, 5.0)
                m.check()
        self.assertGreater(m.tries, 0)
        self.assertAlmostEqual(m.driven, true, delta=0.15)

    def test_the_map_has_no_say_when_the_pictures_do_not_fit_it(self):
        m, _ = self.drive()
        self.assertTrue(m.agrees())
        bent = np.c_[np.linspace(0.1, 0.8, 24), 2.5 * np.linspace(0.1, 0.8, 24) ** 2]
        for _ in range(8):
            m.picture(None, bent, 0.02)
        self.assertFalse(m.agrees())

    def test_a_new_drawing_after_leaving_the_road(self):
        m, _ = self.drive()
        laps = m.driven
        m.draw_again()
        self.assertFalse(m.ready)
        self.assertEqual((m.earlier, m.corners), (laps, True))

    def test_aims_further_in_when_the_car_always_ends_up_too_far_out(self):
        m = TrackMap()
        laps, aims = None, []
        for move, line, step, _ in drive_on(bean_track(), 8.0):
            m.corners, m.room = True, 0.035
            line = line + [0.0, 0.04]                       # the dashes are to the right: the car is too far left
            m.picture(move, line, step)
            if m.ready:
                if m.best is None or m.laps != laps:
                    laps = m.laps
                    m.plan(3.5, 5.0)
                    aims.append(float(np.median(m.aim)))
                m.ahead(line, 1.3)
                m.check()
        self.assertGreater(aims[-1], 0.03)                  # ... so it aims to the right
        self.assertLessEqual(np.abs(m.aim).max(), m.MOST_BROAD)
        self.assertTrue(all(b >= a - 1e-6 for a, b in zip(aims, aims[1:])))


if __name__ == "__main__":
    unittest.main()
