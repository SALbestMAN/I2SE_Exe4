"""The race itself: clock, laps, warm-up lap, settings."""

import os
import tempfile
import time
import unittest

import helpers  # noqa: F401
import control_page
from control_page import Race


class RaceTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.settings, control_page.SETTINGS = control_page.SETTINGS, os.path.join(self.folder.name, "settings.json")
        self.race = Race("white", 100, 60, 60)
        self.race.connected, self.race.mode = True, "map"

    def tearDown(self):
        control_page.SETTINGS = self.settings
        self.folder.cleanup()

    def test_no_start_without_a_car(self):
        self.race.connected = False
        self.race.start()
        self.assertEqual(self.race.state, "READY")

    def test_without_warm_up_the_clock_runs_at_once(self):
        self.race.start()
        self.assertFalse(self.race.warming)
        self.race.t_start -= 5
        self.assertAlmostEqual(self.race.view()["time"], 5, delta=0.5)
        self.race.lap(1, time.time())                    # here the warm-up lap is lap 1
        self.assertEqual(self.race.laps, 1)

    def test_warm_up_time_and_laps_do_not_count(self):
        r = self.race
        r.warmup = True
        r.start()
        r.t_start -= 12
        self.assertTrue(r.warming)
        self.assertEqual(r.view()["time"], 0.0)
        now = time.time()
        r.begin(now, 1.04)
        self.assertEqual((r.warming, r.laps, r.laps_before), (False, 0, 1.04))
        self.assertLess(r.view()["time"], 0.5)
        r.lap(int(5.03 - r.laps_before), now + 26)       # skipped pictures: laps are never counted twice
        self.assertEqual(r.laps, 3)

    def test_the_race_begins_only_once(self):
        r = self.race
        r.warmup = True
        r.start()
        r.begin(time.time(), 1.0)
        first = r.t_start
        r.begin(first + 20, 5.0)
        self.assertEqual((r.t_start, r.laps_before), (first, 1.0))

    def test_no_warm_up_without_a_map(self):
        self.race.warmup, self.race.mode = True, "camera"
        self.race.start()
        self.assertFalse(self.race.warming)

    def test_lap_times(self):
        r = self.race
        r.start()
        for lap, t in ((1, 109.0), (2, 116.0), (3, 122.5)):
            r.lap(lap, t)
        self.assertEqual((r.laps, r.lap_times[-1]), (3, 6.5))

    def test_settings_are_kept_and_cut_to_the_limits(self):
        self.race.change({"max_speed": 999, "warmup": True, "inside": True, "track": "white"})
        again = Race()
        self.assertEqual((again.max_speed, again.warmup, again.inside), (control_page.TOP, True, True))
        again.change({"max_speed": 30})
        self.assertLessEqual(again.min_speed, again.max_speed)


if __name__ == "__main__":
    unittest.main()
