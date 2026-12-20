"""
Automatic labels from the simulator.

In the simulator we know exactly where the middle line is. This script places the car at
many random spots of many tracks (random position across the road, random heading),
drives it a few frames with a perfect "teacher" driver (so the picture has the right
motion blur and the detector has its usual short history), and stores:
    * the camera frames (at the detector's working size)
    * the TRUE middle line ahead of the car, in floor coordinates (metres)

Then the detector can be scored on thousands of frames with no hand labeling:
    error = mean distance (cm, on the floor) between the true middle line and the detected
            one, measured along the true line from 10 to 60 cm ahead of the camera, only where
            that part of the line is inside the camera view. Capped at 15 cm per point.
The distance is measured on the floor along the line, so U-turns and lines that run sideways
are scored correctly (unlike a row-by-row image comparison).

Usage:
    python3 src/sim_labels.py make --set train --per-track 40     # create samples
    python3 src/sim_labels.py make --set test  --per-track 40
    python3 src/sim_labels.py eval --set test                      # score the current detector
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import benchmark as B                                          # noqa: E402
from geometry import CameraGeometry                            # noqa: E402
from lane_detection import LaneDetector, DetectorConfig        # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "sim_labels")
TRACKS_DIR = os.path.join(ROOT, "tracks")
CAM_FWD = 0.05
CONTEXT = 12
S_FROM, S_TO, S_STEP, CAP = 0.10, 0.60, 0.05, 0.15

# training tracks for the detector = the controller's training tracks; test = held-out ones
SETS = {
    "train": [("oval", "paper", None), ("kidney", "mat", None), ("chicane", "paper", None),
              ("serpentine", "mat", None)] + [("random", st, s) for s, st in
                                              zip(range(1, 13), ["paper", "mat"] * 6)],
    "test": [("grand_prix", "paper", None), ("speedway", "mat", None),
             (os.path.join(TRACKS_DIR, "class_mat.json"), "mat", None),
             ("random", "paper", 101), ("random", "mat", 102), ("random", "paper", 103),
             ("random", "mat", 104)],
    # the real boards (photo tracks), with more samples each
    "boards": [(os.path.join(TRACKS_DIR, n + ".json"), st, None)
               for n, st in (("pink11", "pink"), ("pink4", "pink"), ("white1", "paper"))],
}
# detection settings used by the car on the boards (src/run_car.py)
BOARD_DETECTOR = dict(road_width_m=0.22, road_width_tol=1.2, dash_max_elong=6.5, dash_min_elong=1.4,
                      board_mode=True)


# ----------------------------------------------------------------------------- geometry
def true_line(sim, ahead=1.0):
    """True middle line ahead of the camera: arrays (forward, right) in metres, from the
    point nearest to the camera onward."""
    car = sim.car
    c, s = math.cos(car.yaw), math.sin(car.yaw)
    cx, cy = car.x + CAM_FWD * c, car.y + CAM_FWD * s
    center = sim.track.center
    n = len(center)
    i0, _ = sim.track.locate(cx, cy, hint=sim.idx)
    idx = [(i0 + j) % n for j in range(int(ahead / 0.005))]
    p = center[idx]
    dx, dy = p[:, 0] - cx, p[:, 1] - cy
    return dx * c + dy * s, -dx * s + dy * c


def visible(cam: CameraGeometry, fw, rt):
    """Is a floor point inside the camera picture?"""
    ok = fw > 0.04
    u = np.full(fw.shape, -1.0)
    xd, yd = np.where(ok, rt / np.maximum(fw, 1e-3), 0), np.where(ok, cam.height_m / np.maximum(fw, 1e-3), 0)
    xu, yu = xd, yd
    for _ in range(3):
        r2 = (xu ** 2 + yu ** 2) / ((cam.width / 2 / cam.f) ** 2)
        xu, yu = xd / (1 + cam.distortion * r2), yd / (1 + cam.distortion * r2)
    u = xu * cam.f + cam.width / 2
    v = yu * cam.f + cam.horizon * cam.height
    return ok & (u >= 0) & (u < cam.width) & (v < cam.height) & (v > cam.horizon * cam.height + 2)


# ----------------------------------------------------------------------------- making samples
def _make_track(job):
    (track, style, seed), per_track, set_name, k0 = job
    rng = np.random.default_rng(hash((str(track), style, seed, set_name)) % (2 ** 32))
    sim = B.make_sim(track, style, seed, "real")
    sim.cfg.respawn_after_offroad = False
    n = len(sim.track.center)
    w = DetectorConfig().work_width
    out = []
    for k in range(per_track):
        i = int(rng.integers(n))
        x, y = sim.track.center[i]
        tx, ty = sim.track.tangent[i]
        nx, ny = sim.track.normal[i]
        off = rng.uniform(-0.07, 0.07)
        yaw = math.atan2(ty, tx) + math.radians(rng.uniform(-15, 15))
        sim.reset()
        sim.car.reset(float(x + nx * off), float(y + ny * off), yaw)
        sim.idx = i
        speed = rng.uniform(25, 60)
        frames = []
        for _ in range(CONTEXT):
            fw, rt = true_line(sim, 0.4)
            j = int(np.argmin(np.abs(np.hypot(fw, rt) - 0.2)))
            alpha = math.atan2(rt[j], max(fw[j], 1e-3))
            steer = math.degrees(math.atan(2 * 0.07 * math.sin(alpha) / 0.2))
            wheel = 50 + steer / 30 * 50
            frame, _ = sim.step(wheel, speed)
            H0, W0 = frame.shape[:2]
            frames.append(cv2.resize(frame, (w, int(round(H0 * w / W0))), interpolation=cv2.INTER_AREA))
        fw, rt = true_line(sim)
        name = f"{set_name}_{k0 + k:05d}"
        np.savez_compressed(os.path.join(OUT, set_name, name + ".npz"), imgs=np.array(frames),
                            shape=np.array([H0, W0]), fw=fw.astype(np.float32), rt=rt.astype(np.float32),
                            track=str(sim.track.display_name), style=style)
        out.append(name)
    return out


def make(set_name: str, per_track: int, jobs: int) -> None:
    os.makedirs(os.path.join(OUT, set_name), exist_ok=True)
    tracks = SETS[set_name]
    work = [(t, per_track, set_name, i * per_track) for i, t in enumerate(tracks)]
    with ProcessPoolExecutor(jobs) as ex:
        n = sum(len(r) for r in ex.map(_make_track, work))
    print(f"{n} samples in {os.path.join(OUT, set_name)}")


# ----------------------------------------------------------------------------- scoring
def _seg_dist(p, a, b):
    """Distance from points p (N,2) to the polyline with vertices a->b segments (M,2)."""
    ab = b - a
    t = np.clip(((p[:, None, :] - a[None]) * ab[None]).sum(-1) / np.maximum((ab ** 2).sum(-1), 1e-12)[None], 0, 1)
    q = a[None] + t[..., None] * ab[None]
    return np.sqrt(((p[:, None, :] - q) ** 2).sum(-1)).min(1)


def sample_error(path_name: str, params: dict | None = None, cam=CameraGeometry()) -> tuple[float, str]:
    d = np.load(path_name)
    det = LaneDetector(replace(DetectorConfig(), **params) if params else DetectorConfig())
    res = None
    for im in d["imgs"]:
        res = det.detect(im)
    fw, rt = d["fw"], d["rt"]
    s = np.r_[0, np.cumsum(np.hypot(np.diff(fw), np.diff(rt)))]
    targets = np.arange(S_FROM, S_TO + 1e-6, S_STEP)
    idx = np.searchsorted(s, targets).clip(0, len(s) - 1)
    gt = np.stack([fw[idx], rt[idx]], 1)
    vis = visible(cam, gt[:, 0], gt[:, 1])
    if not vis.any():
        return float("nan"), str(d["track"])
    gt = gt[vis]
    if res is None or res.path is None or len(res.path) < 2:
        return CAP * 100, str(d["track"])
    W, H = res.work_size
    pf, pr = cam.to_ground_from(res.path[:, 0], res.path[:, 1], W, H)
    ok = np.isfinite(pf) & (pf > 0) & (pf < 3)
    if ok.sum() < 2:
        return CAP * 100, str(d["track"])
    P = np.stack([pf[ok], pr[ok]], 1)
    dist = np.minimum(_seg_dist(gt, P[:-1], P[1:]), CAP)
    return float(dist.mean() * 100), str(d["track"])


def _err(a):
    return sample_error(*a)


def evaluate(set_name: str, params: dict | None = None, jobs: int = 2, files=None):
    folder = os.path.join(OUT, set_name)
    files = files or sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".npz"))
    with ProcessPoolExecutor(jobs) as ex:
        res = list(ex.map(_err, [(f, params) for f in files], chunksize=8))
    return res


def summary(res) -> str:
    errs = np.array([e for e, _ in res if np.isfinite(e)])
    by = {}
    for e, t in res:
        if np.isfinite(e):
            by.setdefault(t, []).append(e)
    lines = [f"all: {len(errs)} frames  mean {errs.mean():.2f} cm  median {np.median(errs):.2f} cm  "
             f"good (<3 cm) {np.mean(errs < 3):.0%}"]
    for t, v in sorted(by.items()):
        v = np.array(v)
        lines.append(f"  {t:14} {len(v):4}  mean {v.mean():5.2f} cm  good {np.mean(v < 3):.0%}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "eval"])
    ap.add_argument("--set", default="test", choices=list(SETS))
    ap.add_argument("--per-track", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    if args.cmd == "make":
        make(args.set, args.per_track, args.jobs)
    else:
        print(summary(evaluate(args.set, jobs=args.jobs)))


if __name__ == "__main__":
    main()
