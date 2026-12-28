"""
Speed keeper: drive at a chosen REAL speed (cm/s), smoothly.

The camera measures the real speed, but that measurement is about 0.2 s old, and the motor itself
needs about a third of a second to follow. Waiting for the camera would always be too late: the car
would swing between too slow and too fast. So the keeper carries a small model of the motor:

  steps needed = friction + turned wheels brake the car + wanted speed

The numbers were measured on the real car (recordings of 25 Dec, 05:34-05:43). The model says how fast the
car is NOW; the camera corrects the model, and mostly its friction, which changes with the battery
and with the paper.
"""

from __future__ import annotations


class SpeedKeeper:
    GAIN = 0.020             # m/s for each throttle step above the friction
    TAU = 0.25               # s, how slowly the car follows the motor
    FRICTION = 8.0          # throttle steps lost on a straight (corrected while driving)
    TURN_FRICTION = 2.3      # more steps lost with the wheels fully turned
    RESPONSE = 0.1           # s, how quickly a speed error is corrected
    LEARN = 60.0              # how fast friction follows the camera (steps per second per m/s)
    TRUST = 3.5              # how fast the model's speed follows the camera (1/s)
    MAX_STEPS = 40           # never more than this up to 0.3 m/s (speed 40%) ...
    MORE_STEPS = 60.0        # ... and this many more for each m/s above it (100% = the car's full power)
    TOO_FAST = 0.04          # m/s above the wanted speed: from here on the motor gets less and less ...
    LET_GO = 0.10            # ... and nothing at all when it is this much more
    BRAKING = 1.0            # m/s2, how fast the car then slows down (at most)
    STILL = 0.03             # m/s: slower than this is standing (or stuck on the edge of the board)
    PUSH_RATE = 30.0         # car does not move: this many more steps every second ...
    PUSH_MAX = 22.0          # ... up to this

    FRICTION_MAX = 17.0      # more is never true: then the car is stuck or in somebody's hand
    HELD = 0.10              # m/s: slower than this nothing is learned
    CALM, FASTER = 0.32, 0.25  # m/s at START, and how much more after every second
    WINDOW = 5               # pictures that are measured together (0.2 s)
    ODD = 8                  # a sudden "you stand still" from the camera is believed after so many in a row

    def __init__(self, start: int, delay: float = 0.20):
        self.start = start                    # throttle steps above stop that start the car
        self.delay = delay
        self.friction = self.FRICTION
        self.reset()

    def reset(self) -> None:
        # what was learned while the car was stuck or in somebody's hand must not come into the next drive
        self.friction = self.FRICTION
        self.t_start = None                   # when this drive began
        self.t_last = None
        self.speed = 0.0                      # m/s, the model: speed of the car now
        self.past = []                        # (time, model speed)
        self.moves = []                       # (time, metres, seconds) from the camera
        self.steps = []                       # the last pictures: (metres or None, seconds)
        self.uneven = 1.2                     # way of WINDOW pictures / (WINDOW x usual step)
        self.real = None                      # m/s, last measured speed
        self.odd = 0                          # measurements in a row that cannot be true
        self.braking = False
        self.push = 0.0                       # more steps while the car stands still
        self.err = 0.0                        # rounding rest: 17.3 = mostly 17, sometimes 18

    def throttle(self, now: float, target: float, turned: float) -> int:
        """Throttle steps above stop for this moment. target = wanted speed in real m/s,
        turned = how far the wheels are turned (0 = straight, 1 = full lock)."""
        dt = 0.0 if self.t_last is None else min(0.2, max(0.0, now - self.t_last))
        self.t_last = now
        if target <= 0:
            self.t_start, self.push = None, 0.0
            self.speed = max(0.0, self.speed - 1.0 * dt)
            self.past = self.past[-60:] + [(now, self.speed)]
            return 0
        if self.t_start is None:
            self.t_start, self.moves, self.steps, self.real = now, [], [], None
        # a calm start: full speed only after a second
        target = min(target, self.CALM + self.FASTER * (now - self.t_start))
        lost = self.friction + self.TURN_FRICTION * turned
        want = target + self.TAU * (target - self.speed) / self.RESPONSE
        steps = lost + max(0.0, want) / self.GAIN
        # a standing car needs a stronger push to start rolling
        standing = self.real is None or self.real < self.STILL
        if standing and now - self.t_start < self.delay + 0.1:
            steps = max(steps, self.start + 2 + self.TURN_FRICTION * turned)
        elif standing and self.moves and now - self.moves[-1][0] < 0.3:
            self.push = min(self.PUSH_MAX, self.push + self.PUSH_RATE * dt)
            steps = max(steps, self.start) + self.push
        else:
            self.push = 0.0
        most = self.MAX_STEPS + self.MORE_STEPS * max(0.0, target - 0.3)
        steps = min(steps, most + self.push) + self.err
        over = self.speed - target - self.TOO_FAST
        self.braking = not standing and over > 0
        if self.braking:                      # before a corner
            steps *= max(0.0, 1.0 - over / self.LET_GO)
        out = int(round(steps))
        self.err = steps - out
        # the model drives along with the real car
        self.speed += max(-self.BRAKING, (self.GAIN * (out - lost) - self.speed) / self.TAU) * dt
        self.speed = max(0.0, self.speed)
        self.past = self.past[-60:] + [(now, self.speed)]
        return out

    def measured(self, now: float, metres: float | None, seconds: float) -> None:
        """Distance the camera saw since the last picture (None = not measured); corrects the model.

        The pictures do not come evenly: every fifth one is missing, and the time between two of them
        jumps from 0.03 to 0.07 s, not always at the picture where the way jumps too. So one single
        picture says nothing about the speed; the last WINDOW pictures together do."""
        self.steps = self.steps[-(self.WINDOW - 1):] + [(metres, seconds)]
        way = sorted(m for m, _ in self.steps if m is not None)
        if len(self.steps) < self.WINDOW or len(way) < 3:
            return
        usual = way[len(way) // 2]
        # much less than usual comes from a long solid line: moving along it looks like standing still
        way = [m for m in way if m > 0.4 * usual]
        if len(way) == self.WINDOW:
            total = sum(way)
            if usual > 0.002:                 # one longer step in every WINDOW: how much does it add?
                self.uneven += 0.05 * (min(1.4, max(1.0, total / (self.WINDOW * usual))) - self.uneven)
        else:                                 # steps are missing, mostly the longest ones
            total = usual * self.WINDOW * self.uneven
        # after a short stop of the WiFi several pictures come at once: the camera itself never makes
        # more than 30 in a second
        t_sum = max(sum(t for _, t in self.steps), self.WINDOW / 30.0)
        real = total / max(t_sum, 1e-3)
        if self.speed > 0.25:
            real = min(real, self.speed + 0.12)   # it cannot be suddenly much faster either
        # a fast car cannot stop from one picture to the next
        if self.speed > 0.25 and real < 0.5 * self.speed and self.odd < self.ODD:
            self.odd += 1
            return
        self.odd = 0
        self.moves = [(now, total, t_sum)]
        self.real = real
        if self.t_start is None or now - self.t_start < self.delay + 0.15:
            return                            # the picture does not show this drive yet
        then = now - self.delay - t_sum / 2   # the moment the pictures show
        old = [v for t, v in self.past if t <= then]
        error = self.real - (old[-1] if old else 0.0)
        seconds = t_sum / self.WINDOW
        self.speed = max(0.0, self.speed + self.TRUST * error * seconds)
        if not self.braking and self.real > self.HELD:
            self.friction -= self.LEARN * error * seconds
        self.friction = min(self.FRICTION_MAX, max(0.0, self.friction))


class LineRecovery:
    """The road is out of sight: stop, let the video catch up, and roll back until it is in the
    picture again. In a sharp turn it backs up with the wheels turned the OTHER way, like a driver
    in a narrow street (three-point turn): this turns the car further into the corner. Otherwise it
    rolls back the way it came."""

    SETTLE_S = 0.35          # s standing still, so the picture shows where the car really is
    BACK_S = 1.0             # s, longest way back
    TURN_BACK_S = 0.6        # s, shortest way back in a three-point turn
    TRIES = 6                # in a row, then give up

    @staticmethod
    def back_wheel(held: float) -> float:
        """Wheel for rolling back, when `held` was the wheel going forward."""
        return (0.0 if held > 50 else 100.0) if abs(held - 50) > 30 else held

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.phase, self.until, self.tries, self.good = "drive", 0.0, 0, 0

    def update(self, now: float, seen: bool, stopped_blind: bool, held: float = 50.0) -> str:
        """Returns what to do now: 'drive', 'wait', 'back' or 'lost'."""
        self.good = self.good + 1 if seen else 0
        if self.phase == "drive":
            if self.good > 60:
                self.tries = 0
            if stopped_blind:
                if self.tries >= self.TRIES:
                    return "lost"
                self.phase, self.until = "wait", now + self.SETTLE_S
                self.tries += 1
        elif self.phase == "wait" and now >= self.until:
            if self.good >= 4:
                self.phase = "drive"
            else:
                self.phase, self.until = "back", now + self.BACK_S
        elif self.phase == "back" and (now >= self.until or (self.good >= 3 and (
                abs(held - 50) <= 30 or now > self.until - self.BACK_S + self.TURN_BACK_S))):
            self.phase, self.until = "wait", now + self.SETTLE_S
            if self.good < 3:
                self.tries += 1
                if self.tries > self.TRIES:
                    self.phase = "drive"
                    return "lost"
        return self.phase
