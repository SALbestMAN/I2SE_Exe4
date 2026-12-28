"""
Car model: a simple "bicycle model" with the same commands as the real car.

  wheel 0..100%  ->  steering angle  (-max_steer .. +max_steer), 50% = straight
  speed 0..100%  ->  target speed    (0 .. max_speed), forward only

The real car does not react instantly, so:
  * steering turns at a limited rate
  * speed follows the command with a short delay (time constant)

The numbers below are first guesses. When we get the real car we measure its
top speed and turning circle and update them here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class CarConfig:
    # Measured on the real car (15 Dec): 7 cm long, full-lock circle about 3.5 car lengths across
    # (radius ~0.12 m real). In simulator units (x1.86, see photo_track.py) the turning radius is
    # 0.23 m: wheelbase 0.084 m (4.5 cm real) with 20.5 deg full lock.
    wheelbase: float = 0.084       # m, distance between front and rear axle
    width: float = 0.065           # m
    max_steer_deg: float = 20.5    # full lock
    max_steer_left_deg: float = 0.0   # 0 = same as max_steer_deg
    steer_rate_deg: float = 300.0  # how fast the wheels can turn (deg/s)
    max_speed: float = 1.36        # m/s at Speed = 100%  (0.73 m/s real x 1.86)
    speed_tau: float = 0.25        # s, how fast the speed follows the command
    # Toy-car quirks (0 = ideal car). Measure them on the real car.
    throttle_deadzone: float = 0.0 # % : below this throttle the motor does not move the car
    steer_trim_deg: float = 0.0    # the car pulls a little to one side when "straight"
    steer_levels: int = 0          # steering resolution (the UDP byte gives 128 steps); 0 = smooth


class Car:
    def __init__(self, config: CarConfig | None = None):
        self.cfg = config or CarConfig()
        self.x = self.y = self.yaw = 0.0
        self.v = 0.0
        self.steer = 0.0
        self.odometer = 0.0

    def reset(self, x: float, y: float, yaw: float) -> None:
        self.x, self.y, self.yaw = x, y, yaw
        self.v = self.steer = 0.0

    def step(self, wheel: float, speed: float, dt: float) -> None:
        c = self.cfg
        wheel = min(100.0, max(0.0, wheel))
        speed = min(100.0, max(0.0, speed))
        if c.steer_levels:
            step = 100.0 / c.steer_levels
            wheel = round(wheel / step) * step
        if c.throttle_deadzone:
            dz = c.throttle_deadzone
            speed = 0.0 if speed <= dz else (speed - dz) / (100 - dz) * 100
        lock = c.max_steer_left_deg if (wheel < 50 and c.max_steer_left_deg) else c.max_steer_deg
        target_steer = math.radians((wheel - 50) / 50 * lock + c.steer_trim_deg)
        max_d = math.radians(c.steer_rate_deg) * dt
        self.steer += max(-max_d, min(max_d, target_steer - self.steer))
        target_v = speed / 100 * c.max_speed
        self.v += (target_v - self.v) * min(1.0, dt / c.speed_tau)

        # bicycle model (rear axle reference)
        self.x += self.v * math.cos(self.yaw) * dt
        self.y += self.v * math.sin(self.yaw) * dt
        self.yaw += self.v / c.wheelbase * math.tan(self.steer) * dt
        self.odometer += self.v * dt
