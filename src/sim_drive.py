"""
Drive the simulated car yourself with the keyboard (no autonomous driving).
Use it to see the simulator, try the tracks, and feel how the car reacts.

    python src/sim_drive.py
    python src/sim_drive.py --track class_mat
    python src/sim_drive.py --track serpentine --style mat --real

Keys (click the window first):
    W  faster          S  slower          X  stop
    A  steer left      D  steer right     (hold the key; it straightens when released)
    K  next track      T  paper / mat     L  change delay (0 / 60 / 120 / 200 ms)
    R  restart         Q  quit
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from sim import track_library
from sim.simulator import EffectsConfig, SimConfig, Simulator
from sim.track import TrackConfig

FONT = cv2.FONT_HERSHEY_SIMPLEX


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--track", default="kidney", help="track name, 'random', or a JSON file"
    )
    ap.add_argument("--style", default="paper", choices=["paper", "mat"])
    ap.add_argument(
        "--real",
        action="store_true",
        help="delay, noise, blur, camera look, toy-car quirks",
    )
    args = ap.parse_args()

    cfg = SimConfig()
    cfg.respawn_after_offroad = False  # you are driving: no teleporting
    cfg.track = TrackConfig(name=args.track, style=args.style)
    if args.real:
        cfg.effects = EffectsConfig(delay_ms=120, noise=4, blur=True, camera_look=True)
        cfg.car.throttle_deadzone, cfg.car.steer_trim_deg, cfg.car.steer_levels = (
            12.0,
            1.5,
            128,
        )
    sim = Simulator(cfg)
    frame = sim.reset()

    wheel, speed, hold, trail = 50.0, 0.0, 0, []
    while True:
        frame, info = sim.step(wheel, speed)
        trail = (trail + [(sim.car.x, sim.car.y)])[-400:]

        # screen: camera left, top view right, numbers below
        cam = frame.copy()
        cv2.putText(
            cam,
            f"Wheel {wheel:.0f}%   Speed {speed:.0f}%",
            (15, 30),
            FONT,
            0.7,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            cam,
            f"Wheel {wheel:.0f}%   Speed {speed:.0f}%",
            (15, 30),
            FONT,
            0.7,
            (80, 255, 80),
            2,
            cv2.LINE_AA,
        )
        top = sim.top_view(trail, size_h=cam.shape[0])
        board = np.hstack([cam, top])
        bar = np.full((70, board.shape[1], 3), (32, 30, 28), np.uint8)
        state = "OFF THE ROAD" if info.offroad else ""
        cv2.putText(
            bar,
            f"{sim.track.display_name}   laps {info.lap}   lap time {info.lap_time:.1f} s   "
            f"off-road {info.offroad_count}   {info.speed:.2f} m/s   delay {cfg.effects.delay_ms:.0f} ms"
            f"   {state}",
            (12, 28),
            FONT,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            bar,
            "W/S faster/slower  X stop  A/D steer (hold)  K next track  T paper/mat  "
            "L delay  R restart  Q quit",
            (12, 56),
            FONT,
            0.5,
            (120, 220, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.imshow("Simulator - manual driving", np.vstack([board, bar]))

        key = cv2.waitKey(max(1, int(1000 / cfg.fps) - 8)) & 0xFF
        if 65 <= key <= 90:  # CAPS LOCK
            key += 32
        if hold > 0:  # steering springs back to straight
            hold -= 1
            if hold == 0:
                wheel = 50.0

        if key in (ord("q"), 27):
            break
        elif key == ord("w"):
            speed = min(100.0, speed + 10)
        elif key == ord("s"):
            speed = max(0.0, speed - 10)
        elif key == ord("x"):
            speed = 0.0
        elif key in (ord("a"), ord("d")):
            wheel, hold = (15.0 if key == ord("a") else 85.0), 6
        elif key in (ord("k"), ord("t"), ord("l"), ord("r")):
            if key == ord("k"):
                names = track_library.available()
                cur = cfg.track.name if cfg.track.name in names else names[0]
                sim.set_track(
                    TrackConfig(
                        name=names[(names.index(cur) + 1) % len(names)],
                        style=cfg.track.style,
                    )
                )
            elif key == ord("t"):
                style = "mat" if cfg.track.style == "paper" else "paper"
                sim.set_track(
                    TrackConfig(name=cfg.track.name, style=style, seed=cfg.track.seed)
                )
            elif key == ord("l"):
                steps = [0, 60, 120, 200]
                cur = int(cfg.effects.delay_ms)
                cfg.effects.delay_ms = (
                    steps[(steps.index(cur) + 1) % len(steps)] if cur in steps else 0
                )
            frame = sim.reset()
            wheel, speed, hold, trail = 50.0, 0.0, 0, []
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
