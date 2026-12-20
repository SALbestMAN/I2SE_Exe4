"""
Training: learn the driving parameters of the controller in the simulator.

The driver is a model with a few numbers ("weights") that decide how it drives:
how far ahead it looks, how fast it may go, how much it slows down in turns, ...
Training searches for the numbers that give the most laps with no off-road,
on many tracks and under realistic, varied conditions (domain randomization):

  * 15 training tracks (fixed shapes + random tracks, paper and mat, + 3 real boards from photos)
  * every track gets its own conditions: delay 90-160 ms, noise, blur, steering trim,
    throttle dead zone, darker or brighter room
  * search method: CMA-ES (an evolution strategy): each generation tries a population of
    parameter sets around the current best guess, keeps the best half, and moves and
    reshapes the search toward them

The held-out tracks of benchmark.py (including the class mat) are never used here.

Usage:
    python3 src/train.py                         # train (about an hour on 2 cores)
    python3 src/train.py --generations 4         # quick try
    python3 src/train.py --resume                # continue from training/state.json
Result: training/best_params.json  (+ training/log.csv, one line per generation)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from controller import ControllerConfig                       # noqa: E402
import benchmark as B                                          # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUT = os.path.join(ROOT, "training")

# parameter: (low, high)  -- the search space
SPACE = {
    "lookahead_min":    (0.08, 0.35),
    "lookahead_per_ms": (0.00, 0.40),
    "lookahead_curve":  (0.0, 3.0),
    "a_lat":            (0.8, 4.0),
    "a_brake":          (0.5, 3.0),
    "min_speed":        (12.0, 40.0),
    "max_speed":        (60.0, 100.0),
    "speed_up_rate":    (1.0, 10.0),
    "wheel_rate":       (10.0, 60.0),
    "edge_turn_speed":  (12.0, 50.0),
}
NAMES = list(SPACE)
LO = np.array([SPACE[n][0] for n in NAMES])
HI = np.array([SPACE[n][1] for n in NAMES])

# training tracks: (track, style, seed, conditions)
def _cond(delay, noise, trim, deadzone, brightness):
    return dict(delay_ms=delay, noise=noise, blur=True, camera_look=True, brightness=brightness,
                deadzone=deadzone, trim=trim, levels=128)

TRAIN = [
    ("oval", "paper", None,        _cond(120, 4, 1.5, 12, 1.0)),
    ("kidney", "mat", None,        _cond(160, 6, -2.0, 15, 0.85)),
    ("chicane", "paper", None,     _cond(90, 3, 1.0, 10, 1.1)),
    ("serpentine", "mat", None,    _cond(120, 4, 2.5, 12, 1.0)),
    ("random", "paper", 1,         _cond(160, 5, -1.0, 12, 0.9)),
    ("random", "mat", 2,           _cond(120, 4, 1.5, 12, 1.0)),
    ("random", "paper", 3,         _cond(90, 6, 2.0, 15, 1.0)),
    ("random", "mat", 4,           _cond(140, 4, -1.5, 10, 0.8)),
    ("random", "mat", 5,           _cond(100, 5, 1.0, 12, 1.15)),
    ("random", "mat", 6,           _cond(160, 3, -2.5, 15, 1.0)),
    ("random", "paper", 7,         _cond(120, 4, 0.0, 12, 0.85)),
    ("random", "mat", 8,           _cond(120, 6, 2.0, 12, 1.0)),
    # the real track boards, made from photos (src/photo_track.py)
    (os.path.join(ROOT, "tracks", "pink11.json"), "pink", None, _cond(120, 4, 1.5, 12, 1.0)),
    (os.path.join(ROOT, "tracks", "pink4.json"), "pink", None,  _cond(150, 5, -1.5, 12, 0.85)),
    (os.path.join(ROOT, "tracks", "white1.json"), "paper", None, _cond(100, 4, 2.0, 12, 1.1)),
]

SECONDS = 30.0
FAST_CAMERA = (424, 239)   # half resolution while training: 3x faster, same results (checked)


def fitness_of(rows) -> float:
    """Laps per minute minus 2 for every time the car left the road, averaged over tracks."""
    return float(np.mean([r["laps_per_min"] - 2.0 * r["offroad"] for r in rows]))


DET_PARAMS = None        # detection settings for training (the boards use the car's settings)


def _episode(job):
    track, style, seed, cond, params = job
    B.CONDITIONS["_train"] = cond
    B.CAMERA_SIZE = FAST_CAMERA
    return B.run_episode(track, style, seed, "_train", SECONDS, ctrl_params=params, det_params=DET_PARAMS)


def evaluate(pool, population: list[dict]) -> list[float]:
    jobs = [(t, s, sd, c, p) for p in population for (t, s, sd, c) in TRAIN]
    rows = list(pool.map(_episode, jobs))
    n = len(TRAIN)
    return [fitness_of(rows[i * n:(i + 1) * n]) for i in range(len(population))]


def to_params(z: np.ndarray) -> dict:
    x = LO + np.clip(z, 0, 1) * (HI - LO)
    return {n: round(float(v), 4) for n, v in zip(NAMES, x)}


def to_unit(params: dict) -> np.ndarray:
    return np.array([(params[n] - SPACE[n][0]) / (SPACE[n][1] - SPACE[n][0]) for n in NAMES])


class CMAES:
    """Small CMA-ES (Hansen) in the unit cube. Enough for 10 parameters."""

    def __init__(self, x0: np.ndarray, sigma: float, popsize: int, seed: int = 0):
        n = len(x0)
        self.n, self.mean, self.sigma, self.lam = n, x0.astype(float), sigma, popsize
        self.mu = popsize // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1 / np.sum(self.w ** 2)
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0, np.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chin = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))
        self.pc, self.ps, self.C = np.zeros(n), np.zeros(n), np.eye(n)
        self.rng = np.random.default_rng(seed)
        self.gen = 0

    def ask(self) -> list[np.ndarray]:
        self.D2, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(self.D2, 1e-20))
        self.z = self.rng.standard_normal((self.lam, self.n))
        self.y = self.z @ np.diag(self.D) @ self.B.T
        return [np.clip(self.mean + self.sigma * y, 0, 1) for y in self.y]

    def tell(self, xs: list[np.ndarray], fitness: list[float]) -> None:
        order = np.argsort(fitness)[::-1]                        # we maximise
        y = np.array([(xs[i] - self.mean) / self.sigma for i in order[:self.mu]])
        old = self.mean
        self.mean = old + self.sigma * (self.w @ y)
        yw = (self.mean - old) / self.sigma
        Cinv_sqrt = self.B @ np.diag(1 / self.D) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * (Cinv_sqrt @ yw)
        self.gen += 1
        hs = np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) / self.chin < 1.4 + 2 / (self.n + 1)
        self.pc = (1 - self.cc) * self.pc + hs * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        rank_mu = (y.T * self.w) @ y
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * (np.outer(self.pc, self.pc) + (not hs) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * rank_mu)
        self.sigma *= np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chin - 1))
        self.sigma = float(min(self.sigma, 0.5))

    def state(self) -> dict:
        return dict(mean=self.mean.tolist(), sigma=self.sigma, C=self.C.tolist(), pc=self.pc.tolist(),
                    ps=self.ps.tolist(), gen=self.gen)

    def load(self, s: dict) -> None:
        self.mean, self.sigma, self.C = np.array(s["mean"]), s["sigma"], np.array(s["C"])
        self.pc, self.ps, self.gen = np.array(s["pc"]), np.array(s["ps"]), s["gen"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=12)
    ap.add_argument("--popsize", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sigma", type=float, default=0.2, help="starting search step (0..1 of each range)")
    ap.add_argument("--boards-only", action="store_true", help="train only on the real boards (photo tracks)")
    args = ap.parse_args()
    if args.boards_only:
        TRAIN[:] = [t for t in TRAIN if str(t[0]).endswith(".json")]
        global DET_PARAMS
        from sim_labels import BOARD_DETECTOR
        DET_PARAMS = dict(BOARD_DETECTOR)
        print(f"Training on {len(TRAIN)} real boards only")
    os.makedirs(OUT, exist_ok=True)

    start = {n: getattr(ControllerConfig(), n) for n in NAMES}          # current hand-made values
    es = CMAES(to_unit(start), sigma=args.sigma, popsize=args.popsize)
    best = dict(fitness=-1e9, params=start)
    state_file = os.path.join(OUT, "state.json")
    if args.resume and os.path.exists(state_file):
        s = json.load(open(state_file))
        es.load(s["es"])
        best = s["best"]
    log_path = os.path.join(OUT, "log.csv")
    new_log = not (args.resume and os.path.exists(log_path))

    with ProcessPoolExecutor(args.jobs) as pool, open(log_path, "w" if new_log else "a", newline="") as lf:
        log = csv.writer(lf)
        if new_log:
            log.writerow(["generation", "best_fitness", "mean_fitness", "sigma", "best_so_far"] + NAMES)
            f0 = evaluate(pool, [start])[0]                              # the starting point, for reference
            best = dict(fitness=f0, params=start)
            print(f"start: fitness {f0:.2f}  (laps/min - 2 x off-road, mean of {len(TRAIN)} tracks)")
            log.writerow([0, round(f0, 3), round(f0, 3), es.sigma, round(f0, 3)] + [start[n] for n in NAMES])
        for _ in range(args.generations):
            t0 = time.time()
            xs = es.ask()
            pop = [to_params(x) for x in xs]
            fit = evaluate(pool, pop)
            es.tell(xs, fit)
            i = int(np.argmax(fit))
            if fit[i] > best["fitness"]:
                best = dict(fitness=fit[i], params=pop[i])
            log.writerow([es.gen, round(max(fit), 3), round(float(np.mean(fit)), 3), round(es.sigma, 4),
                          round(best["fitness"], 3)] + [best["params"][n] for n in NAMES])
            lf.flush()
            json.dump(dict(es=es.state(), best=best), open(state_file, "w"))
            json.dump(best, open(os.path.join(OUT, "best_params.json"), "w"), indent=2)
            print(f"generation {es.gen}: best {max(fit):.2f}  mean {np.mean(fit):.2f}  "
                  f"best so far {best['fitness']:.2f}  sigma {es.sigma:.3f}  ({time.time() - t0:.0f} s)",
                  flush=True)
    print("Best parameters:", json.dumps(best["params"], indent=2))


if __name__ == "__main__":
    main()
