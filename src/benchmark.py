"""
Simulator benchmark: drive many tracks under several conditions and score the result.

Two groups of tracks:
  * TRAIN  - tracks we may look at while tuning the driver
  * TEST   - held-out tracks, used only to report the result (like an unknown track in class)

Conditions:
  * clean  - perfect camera, no delay (upper bound)
  * real   - closest to the real car (120 ms delay, noise, blur, camera look, toy-car quirks)
  * hard   - worse than expected (200 ms delay, more noise, darker room, bigger steering trim)

Per run we measure laps, best lap, how often the car left the road, the mean distance from
the middle line and the mean speed. The ideal lap time (raceline.py) is the reference.

Usage:
    python3 src/benchmark.py                         # TEST tracks, all conditions
    python3 src/benchmark.py --suite train --cond real
    python3 src/benchmark.py --suite all --seconds 30 --jobs 2
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from controller import Controller, ControllerConfig  # noqa: E402
from lane_detection import LaneDetector, DetectorConfig  # noqa: E402
from sim.simulator import Simulator, SimConfig, EffectsConfig  # noqa: E402
from sim.track import TrackConfig  # noqa: E402

TRACKS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tracks"
)

# (track, style, seed)
TRAIN = [
    ("oval", "paper", None),
    ("kidney", "mat", None),
    ("chicane", "paper", None),
    ("serpentine", "mat", None),
    ("random", "paper", 1),
    ("random", "mat", 2),
    ("random", "paper", 3),
    ("random", "mat", 4),
]
TEST = [
    ("grand_prix", "paper", None),
    ("speedway", "mat", None),
    (os.path.join(TRACKS_DIR, "class_mat.json"), "mat", None),
    ("random", "paper", 101),
    ("random", "mat", 102),
    ("random", "paper", 103),
    ("random", "mat", 104),
]

CONDITIONS = {
    "clean": dict(
        delay_ms=0,
        noise=0,
        blur=False,
        camera_look=False,
        brightness=1.0,
        deadzone=0,
        trim=0,
        levels=0,
    ),
    "real": dict(
        delay_ms=120,
        noise=4,
        blur=True,
        camera_look=True,
        brightness=1.0,
        deadzone=12,
        trim=1.5,
        levels=128,
    ),
    "hard": dict(
        delay_ms=200,
        noise=7,
        blur=True,
        camera_look=True,
        brightness=0.75,
        deadzone=15,
        trim=3.0,
        levels=128,
    ),
}


CAMERA_SIZE = None  # (width, height) to render smaller while training; None = real size


def make_sim(track, style, seed, cond) -> Simulator:
    c = CONDITIONS[cond]
    cfg = SimConfig()
    if CAMERA_SIZE:
        from sim.camera import CameraConfig

        cfg.camera = CameraConfig(width=CAMERA_SIZE[0], height=CAMERA_SIZE[1])
    cfg.track = TrackConfig(name=track, style=style, seed=seed)
    cfg.effects = EffectsConfig(
        delay_ms=c["delay_ms"],
        noise=c["noise"],
        blur=c["blur"],
        brightness=c["brightness"],
        camera_look=c["camera_look"],
    )
    cfg.car.throttle_deadzone, cfg.car.steer_trim_deg, cfg.car.steer_levels = (
        c["deadzone"],
        c["trim"],
        c["levels"],
    )
    return Simulator(cfg)


def run_episode(
    track,
    style,
    seed,
    cond,
    seconds=60.0,
    ctrl_params: dict | None = None,
    det_params: dict | None = None,
) -> dict:
    """Drive one race and return the measurements. Used by the benchmark and by training."""
    sim = make_sim(track, style, seed, cond)
    ccfg = ControllerConfig(latency_s=CONDITIONS[cond]["delay_ms"] / 1000)
    if ctrl_params:
        ccfg = replace(ccfg, **ctrl_params)
    dcfg = DetectorConfig()
    if det_params:
        dcfg = replace(dcfg, **det_params)
    det, ctl = LaneDetector(dcfg), Controller(ccfg)
    frame = sim.reset()
    info = sim.info
    lat, spd, t_proc = [], [], 0.0
    while info.time < seconds:
        t0 = time.perf_counter()
        wheel, speed, _ = ctl.update(det.detect(frame))
        t_proc += time.perf_counter() - t0
        frame, info = sim.step(wheel, speed)
        lat.append(abs(info.lateral))
        spd.append(info.speed)
    laps = info.lap + info.progress  # count the unfinished lap too
    return dict(
        track=sim.track.display_name,
        style=style,
        cond=cond,
        laps=float(laps),
        laps_per_min=float(laps * 60 / seconds),
        best_lap=info.best_lap,
        offroad=int(info.offroad_count),
        lateral_cm=float(np.mean(lat) * 100),
        speed_ms=float(np.mean(spd)),
        ms_per_frame=1000 * t_proc / max(1, info.frame),
    )


def score(r: dict) -> float:
    """One number per run: laps per minute, minus a penalty for leaving the road.
    Leaving the road is much worse than being slow (it ends a real race)."""
    return r["laps_per_min"] - 1.0 * r["offroad"]


def ideal_lap(track, style, seed) -> float | None:
    try:
        import raceline

        sim = make_sim(track, style, seed, "clean")
        r = raceline.ideal_lap(sim.track, sim.cfg.car.max_speed, sim.cfg.car.width)
        return min(r["center_lap_s"], r["raceline_lap_s"])
    except Exception:
        return None


def _job(a):
    return run_episode(*a)


def run_suite(
    tracks, conds, seconds, jobs, ctrl_params=None, det_params=None
) -> list[dict]:
    args = [
        (t, s, sd, c, seconds, ctrl_params, det_params)
        for c in conds
        for (t, s, sd) in tracks
    ]
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            return list(ex.map(_job, args))
    return [_job(a) for a in args]


def report(rows, tracks) -> str:
    ideal = {}
    for t, s, sd in tracks:
        sim_name = make_sim(t, s, sd, "clean").track.display_name
        ideal[sim_name] = ideal_lap(t, s, sd)
    out = [
        "| Track | Style | Condition | Laps/min | Best lap (s) | Ideal lap (s) | Off-road | "
        "From middle (cm) | Speed (m/s) | Score |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        il = ideal.get(r["track"])
        out.append(
            f"| {r['track']} | {r['style']} | {r['cond']} | {r['laps_per_min']:.2f} | "
            f"{r['best_lap'] or 0:.2f} | {il or 0:.2f} | {r['offroad']} | "
            f"{r['lateral_cm']:.1f} | {r['speed_ms']:.2f} | {score(r):.2f} |"
        )
    out += [
        "",
        "| Condition | Laps/min (mean) | Off-road (total) | Runs without off-road | Score (mean) |",
        "|---|---:|---:|---:|---:|",
    ]
    for c in dict.fromkeys(r["cond"] for r in rows):
        rs = [r for r in rows if r["cond"] == c]
        out.append(
            f"| {c} | {np.mean([r['laps_per_min'] for r in rs]):.2f} | "
            f"{sum(r['offroad'] for r in rs)} | {sum(r['offroad'] == 0 for r in rs)}/{len(rs)} | "
            f"{np.mean([score(r) for r in rs]):.2f} |"
        )
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="test", choices=["train", "test", "all"])
    ap.add_argument(
        "--cond", default="all", help="clean, real, hard or all (comma separated)"
    )
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="benchmark_results.md")
    args = ap.parse_args()
    tracks = {"train": TRAIN, "test": TEST, "all": TRAIN + TEST}[args.suite]
    conds = list(CONDITIONS) if args.cond == "all" else args.cond.split(",")
    t0 = time.time()
    rows = run_suite(tracks, conds, args.seconds, args.jobs)
    text = (
        f"# Simulator Benchmark ({args.suite} tracks, {args.seconds:.0f} s per race)\n\n"
        + report(rows, tracks)
    )
    print(text)
    print(f"\n{len(rows)} races in {time.time() - t0:.0f} s")
    with open(args.out, "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
