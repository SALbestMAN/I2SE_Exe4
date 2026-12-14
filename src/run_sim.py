"""
Drive the simulated car with our real detection + controller code.

    python src/run_sim.py                          # window, paper track, 60 s race
    python src/run_sim.py --style mat --track serpentine
    python src/run_sim.py --track random --seed 7         # a random track
    python src/run_sim.py --track tracks/my_track.json    # a track made with the editor
    python src/run_sim.py --list                          # all tracks
    python src/run_sim.py --delay 150 --noise 6 --blur   # make it harder, like the real world
    python src/run_sim.py --real                          # everything we know about the real car
    python src/run_sim.py --headless --record      # no window, save videos + CSV

Keys in the window:
    SPACE pause    R restart    K next track    T switch paper/mat    N noise+blur on/off
    L change delay (0 / 60 / 120 / 200 ms)    M manual driving    Q quit

Manual driving (after pressing M):
    W faster    S slower    X stop    A / D steer left / right (hold the key; it straightens when released)

Outputs (with --record) in recordings/sim_<track>_<style>/:
    original.mp4   what the simulated camera saw
    overlay.mp4    the same with the middle line and Wheel / Speed
    dashboard.mp4  camera + top view + lap info (good for the demo)
    commands.csv   time, frame, wheel, speed
    summary.txt    laps, lap times, road departures
"""

from __future__ import annotations

import argparse
import csv
import os
import time

import cv2
import numpy as np

from controller import Controller, ControllerConfig
from lane_detection import LaneDetector
from overlay import draw_overlay
from sim.simulator import EffectsConfig, SimConfig, Simulator
from sim import track_library
from sim.track import TrackConfig

FONT = cv2.FONT_HERSHEY_SIMPLEX


def fmt(t):
    return "--" if t is None else f"{t:.2f} s"


def dashboard(overlay_img, top, info, effects, manual, paused):
    """Camera view on the left, top view on the right, numbers at the bottom."""
    h = overlay_img.shape[0]
    W = overlay_img.shape[1] + top.shape[1] + 30
    canvas = np.full((h + 150, W, 3), (32, 30, 28), np.uint8)
    canvas[10 : 10 + h, 10 : 10 + overlay_img.shape[1]] = overlay_img
    x2 = 20 + overlay_img.shape[1]
    canvas[10 : 10 + h, x2 : x2 + top.shape[1]] = top
    laps_per_min = info.lap / info.time * 60 if info.time > 1 else 0.0
    stats = [
        ("Time", f"{info.time:5.1f} s"),
        ("Laps", str(info.lap)),
        ("Lap time", fmt(info.lap_time)),
        ("Best lap", fmt(info.best_lap)),
        ("Laps / min", f"{laps_per_min:.1f}"),
        ("Off-road", str(info.offroad_count)),
        ("Car speed", f"{info.speed:.2f} m/s"),
        ("Delay", f"{effects.delay_ms:.0f} ms"),
    ]
    step = (W - 40) // len(stats)
    for i, (k, v) in enumerate(stats):
        x0 = 20 + i * step
        cv2.putText(
            canvas, k, (x0, h + 45), FONT, 0.55, (170, 170, 170), 1, cv2.LINE_AA
        )
        col = (80, 80, 255) if (k == "Off-road" and info.offroad) else (255, 255, 255)
        cv2.putText(canvas, v, (x0, h + 80), FONT, 0.8, col, 2, cv2.LINE_AA)
    mode = (
        "MANUAL: W faster  S slower  A/D steer (hold)  X stop"
        if manual
        else "AUTONOMOUS"
    )
    if paused:
        mode += "  [PAUSED]"
    keys = f"{mode}    SPACE pause  R restart  K next track  T paper/mat  N noise  L delay  M manual  Q quit"
    cv2.putText(canvas, keys, (20, h + 128), FONT, 0.5, (120, 220, 255), 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--track",
        default="kidney",
        help="built-in name, 'random', or a JSON file (see --list)",
    )
    ap.add_argument("--seed", type=int, default=None, help="seed for --track random")
    ap.add_argument(
        "--list", action="store_true", help="list available tracks and exit"
    )
    ap.add_argument("--style", default="paper", choices=["paper", "mat"])
    ap.add_argument("--seconds", type=float, default=60.0, help="race length")
    ap.add_argument("--delay", type=float, default=0.0, help="command delay in ms")
    ap.add_argument("--noise", type=float, default=0.0, help="image noise (try 6)")
    ap.add_argument("--blur", action="store_true", help="motion blur")
    ap.add_argument(
        "--real",
        action="store_true",
        help="closest to the real car: camera look, 120 ms delay, noise, blur, "
        "throttle dead zone, steering trim and steps",
    )
    ap.add_argument("--headless", action="store_true", help="no window (fast)")
    ap.add_argument("--record", action="store_true", help="save videos + CSV")
    ap.add_argument("--out", default="recordings")
    ap.add_argument(
        "--controller",
        default="pursuit",
        choices=["pursuit", "simple"],
        help="pursuit = default (floor coordinates + delay compensation); simple = first version",
    )
    args = ap.parse_args()
    if args.list:
        print("Available tracks:", ", ".join(track_library.available()))
        return

    cfg = SimConfig()
    cfg.track = TrackConfig(name=args.track, style=args.style, seed=args.seed)
    cfg.effects = EffectsConfig(delay_ms=args.delay, noise=args.noise, blur=args.blur)
    if args.real:
        cfg.effects = EffectsConfig(
            delay_ms=args.delay or 120,
            noise=args.noise or 4,
            blur=True,
            camera_look=True,
        )
        cfg.car.throttle_deadzone, cfg.car.steer_trim_deg, cfg.car.steer_levels = (
            12.0,
            1.5,
            128,
        )
    sim = Simulator(cfg)
    detector = LaneDetector()

    def make_controller():
        if args.controller == "simple":
            import controller_simple

            return controller_simple.Controller()
        return Controller(ControllerConfig(latency_s=cfg.effects.delay_ms / 1000))

    controller = make_controller()
    frame = sim.reset()
    fps = cfg.fps

    writers, log, csv_file, out_dir = {}, None, None, None
    if args.record:
        out_dir = os.path.join(args.out, f"sim_{sim.track.display_name}_{args.style}")
        os.makedirs(out_dir, exist_ok=True)
        csv_file = open(os.path.join(out_dir, "commands.csv"), "w", newline="")
        log = csv.writer(csv_file)
        log.writerow(["time", "frame", "wheel", "speed"])

    def write(name, img):
        if not args.record:
            return
        if name not in writers:
            h, w = img.shape[:2]
            writers[name] = cv2.VideoWriter(
                os.path.join(out_dir, f"{name}.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (w, h),
            )
        writers[name].write(img)

    trail, manual, paused = [], False, False
    m_wheel, m_speed, steer_hold = 50.0, 0.0, 0
    t_proc, n_proc = 0.0, 0
    info = sim.info
    try:
        while info.time < args.seconds:
            if not paused:
                t0 = time.perf_counter()
                lane = detector.detect(frame)
                wheel, speed, cinfo = controller.update(lane)
                t_proc += time.perf_counter() - t0
                n_proc += 1
                if manual:
                    wheel, speed = m_wheel, m_speed
                vis = draw_overlay(frame, lane, wheel, speed, cinfo)

                if log:
                    log.writerow(
                        [f"{info.time:.3f}", info.frame, f"{wheel:.1f}", f"{speed:.1f}"]
                    )
                write("original", frame)
                write("overlay", vis)

                frame, info = sim.step(wheel, speed)
                trail.append((sim.car.x, sim.car.y))
                trail = trail[-400:]

            if not args.headless or args.record:
                board = dashboard(
                    vis, sim.top_view(trail), info, cfg.effects, manual, paused
                )
                write("dashboard", board)
            if args.headless:
                continue

            cv2.imshow("Simulator (Q to quit)", board)
            key = cv2.waitKey(max(1, int(1000 / fps) - 8)) & 0xFF
            if 65 <= key <= 90:  # CAPS LOCK on -> treat as lower case
                key += 32

            # manual steering springs back to straight when A / D is not pressed
            if manual and steer_hold > 0:
                steer_hold -= 1
                if steer_hold == 0:
                    m_wheel = 50.0

            # --- manual driving keys first, so they never trigger anything else ---
            if manual and key in (ord("w"), ord("s"), ord("a"), ord("d"), ord("x")):
                if key == ord("w"):
                    m_speed = min(100.0, m_speed + 10)
                elif key == ord("s"):
                    m_speed = max(0.0, m_speed - 10)
                elif key == ord("x"):
                    m_speed = 0.0
                else:  # A = left, D = right (hold to keep turning)
                    m_wheel = 15.0 if key == ord("a") else 85.0
                    steer_hold = 6
            elif key in (ord("q"), 27):
                break
            elif key == ord(" "):
                paused = not paused
            elif key == ord("m"):
                manual = not manual
                m_wheel, m_speed, steer_hold = 50.0, 0.0, 0
                sim.cfg.respawn_after_offroad = (
                    not manual
                )  # no teleporting while you drive
            elif key in (ord("r"), ord("t"), ord("l"), ord("n"), ord("k")):
                if key == ord("t"):
                    style = "mat" if cfg.track.style == "paper" else "paper"
                    sim.set_track(
                        TrackConfig(
                            name=cfg.track.name, style=style, seed=cfg.track.seed
                        )
                    )
                elif key == ord("k"):
                    names = track_library.available()
                    cur = cfg.track.name if cfg.track.name in names else names[0]
                    nxt = names[(names.index(cur) + 1) % len(names)]
                    sim.set_track(TrackConfig(name=nxt, style=cfg.track.style))
                elif key == ord("l"):
                    steps = [0, 60, 120, 200]
                    cur = int(cfg.effects.delay_ms)
                    cfg.effects.delay_ms = (
                        steps[(steps.index(cur) + 1) % len(steps)]
                        if cur in steps
                        else 0
                    )
                elif key == ord("n"):
                    on = cfg.effects.noise == 0
                    cfg.effects.noise, cfg.effects.blur = (
                        (6.0, True) if on else (0.0, False)
                    )
                frame = sim.reset()
                detector.reset()
                controller = make_controller()
                m_wheel, m_speed, steer_hold = 50.0, 0.0, 0
                trail, info = [], sim.info
    finally:
        for w in writers.values():
            w.release()
        if csv_file:
            csv_file.close()
        cv2.destroyAllWindows()

    laps_per_min = info.lap / info.time * 60 if info.time > 0 else 0
    e = cfg.effects
    summary = (
        f"controller={args.controller} track={sim.track.display_name} style={args.style} delay={e.delay_ms:.0f}ms noise={e.noise} "
        f"blur={e.blur} real={args.real}\n"
        f"time={info.time:.1f}s laps={info.lap} laps_per_min={laps_per_min:.2f} "
        f"best_lap={fmt(info.best_lap)} offroad={info.offroad_count}\n"
        f"lap_times={[round(t, 2) for t in info.lap_times]}\n"
        f"processing={1000 * t_proc / max(1, n_proc):.1f} ms/frame"
    )
    print(summary)
    if out_dir:
        with open(os.path.join(out_dir, "summary.txt"), "w") as f:
            f.write(summary + "\n")


if __name__ == "__main__":
    main()
