"""The pass criterion of the exercise, in the simulator: one lap in less than 60 s without leaving the road."""

import unittest

from helpers import simulated_car

from controller_simple import Controller, ControllerConfig
from geometry import real_camera
from run_car import detector_for


class OneLap(unittest.TestCase):
    def test_one_clean_lap_in_less_than_a_minute(self):
        car = simulated_car("kidney")
        detector = detector_for("white")
        driver = Controller(ControllerConfig(max_speed=60, min_speed=40, speed_scale=1.0), real_camera())
        frame = car.reset()
        while car.info.time < 60 and car.info.lap < 1:
            wheel, speed, _ = driver.update(detector.detect(frame))
            frame, _ = car.step(wheel, speed)
        self.assertEqual(car.info.lap, 1)
        self.assertEqual(car.info.offroad_count, 0)


if __name__ == "__main__":
    unittest.main()
