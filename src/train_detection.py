"""
Training the lane detection on the hand-labeled real frames.

The detector has about a dozen thresholds (how different a colour must be to count as
"not road", how elongated a dash must be, how far apart two dashes may be, ...).
This script searches for the values that put the detected middle line closest to the
labels, with the same CMA-ES search as train.py.

Honest split: the labeled frames of the TUNING videos are used for the search;
the HELD-OUT videos (same list as eval_real.py) only report the result.

Not trained: how much of the image is searched (roi_top). A smaller search area would hide
frames from the score but also show the car less of the road ahead, so it is a design choice.

Score of a parameter set: mean error in cm over the tuning frames, where a frame counts at
most 10 cm (a missed or wrong line counts 10). Lower is better.

With --sim, the score also includes automatically labeled simulator frames
(src/sim_labels.py, training tracks only): half the score from real frames, half from
simulator frames. Many more labeled frames make overfitting much less likely.

Usage:
    python3 src/sim_labels.py make --set train --per-track 30     # once, for --sim
    python3 src/train_detection.py --sim                 # cache frames (once), then train
    python3 src/train_detection.py --generations 5
Result: training/detection_params.json (+ training/detection_log.csv)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lane_detection import LaneDetector, DetectorConfig  # noqa: E402
from geometry import CameraGeometry  # noqa: E402
import eval_real as ER  # noqa: E402
from train import CMAES  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS = os.path.join(ROOT, "labels", "labels.json")
CACHE = os.path.join(ROOT, "labels", "cache")
OUT = os.path.join(ROOT, "training")
HELD_OUT = {"2026110811251900", "5", "8"}
CONTEXT = 15  # frames before the labeled one (the detector learns the road colour)
CAP_CM = 10.0

SPACE = {
    "color_threshold": (20.0, 90.0),
    "line_threshold": (15.0, 50.0),
    "min_run_frac": (0.05, 0.30),
    "dash_contrast": (15.0, 60.0),
    "dash_min_elong": (1.0, 3.0),
    "dash_angle": (12.0, 40.0),
    "dash_max_gap": (2.0, 7.0),
    "dash_ring_chroma": (12.0, 45.0),
    "side_dL": (20.0, 80.0),
    "side_dC": (4.0, 40.0),
    "edge_weight": (0.0, 1.0),
    "dash_max_len": (0.3, 1.0),
    "dash_min_gap": (0.05, 0.6),
    "enclosed_dash_w": (0.15, 0.5),
}
NAMES = list(SPACE)
LO = np.array([SPACE[n][0] for n in NAMES])
HI = np.array([SPACE[n][1] for n in NAMES])


def to_params(z):
    x = LO + np.clip(z, 0, 1) * (HI - LO)
    return {n: round(float(v), 4) for n, v in zip(NAMES, x)}


def to_unit(p):
    return np.array([(p[n] - SPACE[n][0]) / (SPACE[n][1] - SPACE[n][0]) for n in NAMES])


# ----------------------------------------------------------------------------- data
def build_cache(frames) -> None:
    """Store the labeled frame and the frames before it, already at the detector's size."""
    os.makedirs(CACHE, exist_ok=True)
    w = DetectorConfig().work_width
    for i, f in enumerate(frames):
        out = os.path.join(CACHE, f"{i:03d}.npz")
        if os.path.exists(out):
            continue
        cap = cv2.VideoCapture(
            os.path.join(ROOT, f["video"])
            if not os.path.isabs(f["video"])
            else f["video"]
        )
        start = max(0, f["frame"] - CONTEXT)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        imgs, shape = [], None
        for _ in range(start, f["frame"] + 1):
            ok, im = cap.read()
            if not ok:
                break
            shape = im.shape[:2]
            imgs.append(
                cv2.resize(
                    im,
                    (w, int(round(shape[0] * w / shape[1]))),
                    interpolation=cv2.INTER_AREA,
                )
            )
        if not imgs:
            raise SystemExit(
                f"Cannot read {f['video']} frame {f['frame']} - are the videos in videos/?"
            )
        np.savez(out, imgs=np.array(imgs), shape=np.array(shape))
        if i % 20 == 0:
            print(f"  cached {i + 1}/{len(frames)}", flush=True)


_FRAMES = None


def _frames():
    global _FRAMES
    if _FRAMES is None:
        _FRAMES = json.load(open(LABELS))["frames"]
    return _FRAMES


def frame_error(i: int, params: dict) -> tuple[float | None, bool]:
    """Error (cm, capped) of one labeled frame, or None for a 'no road' frame."""
    f = _frames()[i]
    d = np.load(os.path.join(CACHE, f"{i:03d}.npz"))
    det = LaneDetector(replace(DetectorConfig(), **params))
    res = None
    for im in d["imgs"]:
        res = det.detect(im)
    has = f["points"] is not None and len(f["points"]) >= 2
    if not has:
        return None, res.path is not None
    if res.path is None:
        return CAP_CM, False
    c = ER.compare(
        res, f["points"], tuple(int(v) for v in d["shape"]), CameraGeometry()
    )
    if not c or not np.isfinite(c[1]):
        return CAP_CM, True
    return min(float(c[1]), CAP_CM), True


def _job(a):
    return frame_error(*a)


def video_of(f) -> str:
    return os.path.splitext(os.path.basename(f["video"]))[0]


def _sim_job(a):
    import sim_labels

    return sim_labels.sample_error(*a)


def sim_score(pool, params: dict, files: list[str]) -> float:
    res = list(pool.map(_sim_job, [(f, params) for f in files], chunksize=8))
    e = np.array([x for x, _ in res if np.isfinite(x)])
    return float(e.mean())


def score(pool, params: dict, ids: list[int]) -> dict:
    res = list(pool.map(_job, [(i, params) for i in ids], chunksize=8))
    errs = np.array([e for e, _ in res if e is not None])
    return dict(
        mean_cm=float(errs.mean()),
        median_cm=float(np.median(errs)),
        good=float(np.mean(errs < 3.0)),
        n=len(errs),
    )


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=20)
    ap.add_argument("--popsize", type=int, default=12)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument(
        "--sim",
        action="store_true",
        help="also score on simulator frames (sim_labels/train)",
    )
    args = ap.parse_args()
    sim_files = []
    if args.sim:
        folder = os.path.join(ROOT, "sim_labels", "train")
        sim_files = sorted(
            os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".npz")
        )[::2]
        print(f"Using {len(sim_files)} simulator frames as well")

    def total(pool, p):
        r = score(pool, p, tune)["mean_cm"]
        return r if not sim_files else 0.5 * r + 0.5 * sim_score(pool, p, sim_files)

    frames = _frames()
    print("Preparing frames (first run only) ...")
    build_cache(frames)
    tune = [i for i, f in enumerate(frames) if video_of(f) not in HELD_OUT]
    held = [i for i, f in enumerate(frames) if video_of(f) in HELD_OUT]
    os.makedirs(OUT, exist_ok=True)

    start = {n: getattr(DetectorConfig(), n) for n in NAMES}
    es = CMAES(to_unit(start), sigma=0.15, popsize=args.popsize, seed=1)
    with ProcessPoolExecutor(args.jobs) as pool, open(
        os.path.join(OUT, "detection_log.csv"), "w", newline=""
    ) as lf:
        log = csv.writer(lf)
        log.writerow(
            ["generation", "best_mean_cm", "pop_mean_cm", "best_so_far_cm"] + NAMES
        )
        s0 = total(pool, start)
        best = dict(mean_cm=s0, params=start)
        print(f"start: score {s0:.2f} cm")
        log.writerow(
            [0, round(s0, 3), round(s0, 3), round(s0, 3)] + [start[n] for n in NAMES]
        )
        for _ in range(args.generations):
            t0 = time.time()
            xs = es.ask()
            pop = [to_params(x) for x in xs]
            res = [total(pool, p) for p in pop]
            es.tell(xs, [-r for r in res])  # CMAES maximises
            k = int(np.argmin(res))
            if res[k] < best["mean_cm"]:
                best = dict(mean_cm=res[k], params=pop[k])
            log.writerow(
                [
                    es.gen,
                    round(res[k], 3),
                    round(float(np.mean(res)), 3),
                    round(best["mean_cm"], 3),
                ]
                + [best["params"][n] for n in NAMES]
            )
            lf.flush()
            print(
                f"generation {es.gen}: best {res[k]:.2f} cm  mean {np.mean(res):.2f}  "
                f"best so far {best['mean_cm']:.2f}  ({time.time() - t0:.0f} s)",
                flush=True,
            )

        report = {}
        for name, p in (("before", start), ("after", best["params"])):
            report[name] = {
                "tuning": score(pool, p, tune),
                "held_out": score(pool, p, held),
            }
    json.dump(
        dict(params=best["params"], report=report),
        open(os.path.join(OUT, "detection_params.json"), "w"),
        indent=2,
    )
    for name in ("before", "after"):
        for part in ("tuning", "held_out"):
            r = report[name][part]
            print(
                f"{name:6} {part:8}: mean {r['mean_cm']:.2f} cm  median {r['median_cm']:.2f} cm  "
                f"good {r['good']:.0%}  ({r['n']} frames)"
            )


if __name__ == "__main__":
    main()
