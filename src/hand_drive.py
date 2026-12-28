"""
Driving the simulator car by hand, for the game (run_game.py).

The automatic driver gives Wheel and Speed to the toy-car model in sim/car.py. That model turns on the spot,
has a delay and is very fast for a road of 22 cm, so nobody can drive it with keys. Here the keys move the car
like in a racing game: the speed grows slowly, the wheels turn smoothly, and the road helps a little.

    level "easy"    the car follows the road, the keys choose the place on the road
    level "normal"  the car turns only a part of every corner, you steer the rest
    level "hard"    the car helps very little
"""

from __future__ import annotations

import math

import numpy as np

TOP = {"easy": 0.72, "normal": 0.65, "hard": 0.62}       # m/s in the simulator
FOLLOW = {"easy": 1.0, "normal": 0.60, "hard": 0.35}     # how much of a corner the car turns by itself
ANGLE = {"easy": 0.30, "normal": 0.46, "hard": 0.62}     # a held key points the car this far off the road (rad)
GRIP = {"easy": 9.0, "normal": 5.6, "hard": 4.4}         # how quickly the car takes that angle
CENTRE = {"easy": 1.6, "normal": 0.5, "hard": 0.0}       # rad per metre: back to the middle without keys
MAX_TURN = 4.8                                           # sharpest turn: radius of 21 cm


class HandDrive:
    def __init__(self, sim, level: str = "normal"):
        self.sim = sim
        self.level = level if level in TOP else "normal"
        self.keys: set[str] = set()
        self.v = self.turn = self.key = 0.0
        t = sim.track
        yaw = np.unwrap(np.arctan2(t.tangent[:, 1], t.tangent[:, 0]))
        step = 12                                        # 12 points = 6 cm
        ring = np.arange(len(yaw))
        full = round((yaw[-1] - yaw[0]) / (2 * math.pi)) * 2 * math.pi
        ahead = yaw[(ring + step) % len(yaw)] + full * (ring + step >= len(yaw))
        behind = yaw[ring - step] - full * (ring < step)
        self.bend = (ahead - behind) / (2 * step * 0.005)     # turning of the road at every point (1/m)

    def start(self) -> None:
        self.v, self.turn, self.key = max(0.0, min(self.sim.car.v, TOP[self.level])), 0.0, 0.0

    # ------------------------------------------------------------------
    def _road(self) -> tuple[float, float, float]:
        """Turning of the road just ahead, place beside the middle line, angle to the road."""
        car, t = self.sim.car, self.sim.track
        i, lat = t.locate(car.x, car.y, hint=self.sim.idx)
        n = len(self.bend)
        a = i + int(max(0.0, self.v) * 0.16 / 0.005)
        bend = float(np.mean(self.bend[np.arange(a, a + 14) % n]))
        tx, ty = t.tangent[i]
        off = math.atan2(math.sin(car.yaw - math.atan2(ty, tx)), math.cos(car.yaw - math.atan2(ty, tx)))
        return bend, float(lat), off

    def step(self, _wheel: float, _speed: float, dt: float) -> None:
        """Takes the place of Car.step while a person drives."""
        car, k = self.sim.car, self.keys
        bend, lat, angle = self._road()
        side = ("d" in k) - ("a" in k)
        # the key fades in and out, so a short tap is a small correction
        rate = 5.5 if side and side * self.key >= 0 else 9.0
        self.key += max(-rate * dt, min(rate * dt, side - self.key))

        half = self.sim.track.cfg.road_width / 2
        out = max(0.0, abs(lat) - (half - 0.02))
        top = TOP[self.level] * (1.0 if out <= 0 else 0.45)
        if "w" in k and "s" not in k:
            push = 0.62 * (1 - max(0.0, self.v) / top) + 0.05 if self.v < top else -0.9
        elif k & {"s", "x"}:
            push = -1.5 if self.v > 0.02 else (-0.35 if self.v > -0.16 else 0.0)
        else:
            push = -0.22 * math.copysign(1, self.v) if abs(self.v) > 0.01 else 0.0
        self.v += push * dt
        if not k & {"w", "s", "x"} and abs(self.v) < 0.012:
            self.v = 0.0

        if self.v < 0.03 or abs(angle) > 1.0:            # turned around or rolling back: only the keys
            want = 4.2 * self.key
        else:
            aim = ANGLE[self.level] * self.key - CENTRE[self.level] * (1 - abs(self.key)) * lat
            room = half - 0.034 - abs(lat)               # to the side line, seen from the outer wheel
            if lat * aim > 0:                            # going out: less and less angle near the line
                aim *= max(0.0, min(1.0, room / (0.045 if self.level != "hard" else 0.02)))
            if room < 0:                                 # over the line: point back to the road
                aim -= math.copysign(min(0.4, -room * 7.0), lat)
            want = FOLLOW[self.level] * bend + GRIP[self.level] * (aim - angle)
        want = max(-MAX_TURN, min(MAX_TURN, want))
        self.turn += (want - self.turn) * min(1.0, dt / 0.07)
        car.yaw += self.v * self.turn * dt
        car.x += self.v * math.cos(car.yaw) * dt
        car.y += self.v * math.sin(car.yaw) * dt
        car.v = self.v

    @property
    def wheel(self) -> float:
        return 50.0 + 50.0 * self.turn / MAX_TURN

    @property
    def speed(self) -> float:
        return min(100.0, 100.0 * max(0.0, self.v) / TOP[self.level])
