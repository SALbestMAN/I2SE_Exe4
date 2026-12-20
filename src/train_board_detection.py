"""
Train the lane-detection thresholds for the real track boards, on automatically labeled
simulator frames of the three boards (src/sim_labels.py, set "boards"). Same CMA-ES search
as train.py. Result: training/board_detection_params.json (used by run_car.py when present).

    python3 src/sim_labels.py make --set boards --per-track 150     # once
    python3 src/train_board_detection.py --generations 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_labels as S                                  # noqa: E402
from train import CMAES                                  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPACE = {
    "color_threshold":  (20.0, 90.0),
    "line_threshold":   (10.0, 50.0),
    "line_kernel":      (7, 21),
    "dash_kernel":      (9, 31),
    "dash_contrast":    (15.0, 60.0),
    "dash_min_elong":   (1.0, 2.5),
    "dash_max_elong":   (4.0, 15.0),
    "dash_angle":       (15.0, 45.0),
    "dash_max_gap":     (2.0, 7.0),
    "dash_max_len":     (0.3, 1.2),
    "enclosed_dash_w":  (0.15, 0.6),
    "edge_weight":      (0.0, 1.0),
    "min_run_frac":     (0.05, 0.3),
}
INTS = {"line_kernel", "dash_kernel"}
NAMES = list(SPACE)
LO = np.array([SPACE[n][0] for n in NAMES], float)
HI = np.array([SPACE[n][1] for n in NAMES], float)


def to_params(z):
    x = LO + np.clip(z, 0, 1) * (HI - LO)
    p = dict(S.BOARD_DETECTOR)
    for n, v in zip(NAMES, x):
        p[n] = int(round(v)) | 1 if n in INTS else round(float(v), 4)    # kernels: odd sizes
    return p


def to_unit(p):
    return np.array([(p[n] - SPACE[n][0]) / (SPACE[n][1] - SPACE[n][0]) for n in NAMES])


def score(pool, params, files):
    res = list(pool.map(S._err, [(f, params) for f in files], chunksize=8))
    e = np.array([x for x, _ in res if np.isfinite(x)])
    return float(e.mean()), float(np.mean(e < 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--popsize", type=int, default=12)
    args = ap.parse_args()
    folder = os.path.join(S.OUT, "boards")
    files = sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".npz"))
    tune, check = files[0::2], files[1::2]                 # half to search, half to check
    from lane_detection import DetectorConfig
    d = DetectorConfig()
    start = {n: getattr(d, n) for n in NAMES}
    start.update({k: v for k, v in S.BOARD_DETECTOR.items() if k in start})
    for n in NAMES:
        start[n] = float(np.clip(start[n], *SPACE[n]))
    es = CMAES(to_unit(start), sigma=0.2, popsize=args.popsize, seed=3)
    with ProcessPoolExecutor(os.cpu_count() or 1) as pool:
        p0 = to_params(to_unit(start))
        best = dict(cm=score(pool, p0, tune)[0], params=p0)
        print(f"start: {best['cm']:.2f} cm on the search half", flush=True)
        for _ in range(args.generations):
            t0 = time.time()
            xs = es.ask()
            pop = [to_params(x) for x in xs]
            res = [score(pool, p, tune)[0] for p in pop]
            es.tell(xs, [-r for r in res])
            k = int(np.argmin(res))
            if res[k] < best["cm"]:
                best = dict(cm=res[k], params=pop[k])
            print(f"generation {es.gen}: best {res[k]:.2f} cm  mean {np.mean(res):.2f}  "
                  f"best so far {best['cm']:.2f}  ({time.time() - t0:.0f} s)", flush=True)
        before, after = score(pool, p0, check), score(pool, best["params"], check)
    print(f"check half: before {before[0]:.2f} cm ({before[1]:.0%} good)  after {after[0]:.2f} cm ({after[1]:.0%} good)")
    os.makedirs(os.path.join(ROOT, "training"), exist_ok=True)
    json.dump(dict(params=best["params"], check_before=before, check_after=after),
              open(os.path.join(ROOT, "training", "board_detection_params.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
