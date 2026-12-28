"""From the line to Wheel and Speed."""

import unittest

from helpers import seen_line

from controller_simple import Controller, ControllerConfig
from geometry import real_camera
from lane_detection import LaneResult


def after(lane, pictures=25, **settings):
    c = Controller(ControllerConfig(**dict(dict(max_speed=100, min_speed=50), **settings)), real_camera())
    for _ in range(pictures):
        wheel, speed, _ = c.update(lane)
    return wheel, speed, c


class Driving(unittest.TestCase):
    def test_straight_line_straight_wheel_full_speed(self):
        wheel, speed, _ = after(seen_line())
        self.assertAlmostEqual(wheel, 50, delta=3)
        self.assertGreater(speed, 45)

    def test_steers_towards_the_line(self):
        self.assertLess(after(seen_line(-3))[0], 45)
        self.assertGreater(after(seen_line(3))[0], 55)

    def test_steers_into_the_bend_and_slows_down(self):
        straight, bend = after(seen_line(), 60), after(seen_line(bend=2.5), 60)
        self.assertGreater(bend[0], 60)
        self.assertLess(bend[1], straight[1] - 10)

    def test_stops_when_the_line_stays_lost(self):
        _, _, c = after(seen_line(), 40)
        for _ in range(60):
            wheel, speed, _ = c.update(LaneResult(False, "none", None, (424, 239)))
        self.assertLess(speed, 1)

    def test_limits_of_the_map_are_kept(self):
        lane = seen_line(5)
        lane.extra.update(wheel_range=(0.0, 60.0), speed_limit=0.2 * ControllerConfig.max_speed_ms)
        wheel, speed, _ = after(lane, 60)
        self.assertLessEqual(wheel, 60.01)
        self.assertLessEqual(speed, 20.01)


if __name__ == "__main__":
    unittest.main()
