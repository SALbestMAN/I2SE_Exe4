"""
Track library: where tracks come from.

A track can be made in three ways:

1. POINTS - a list of (x, y) points in metres. A smooth curve is drawn through them.
       {"points": [[1.0, 0.6], [3.0, 0.6], ...]}

2. DRIVE  - like driving a car on paper: go straight, turn left / right with a radius.
       {"start": [0.75, 2.6, 0],                 # x, y (m), heading (deg, 0 = right, -90 = up)
        "drive": [["F", 2.6],                     # forward 2.6 m
                  ["L", 90, 0.35],                # turn left 90 deg, radius 0.35 m
                  ["R", 180, 0.33], ...]}         # turn right 180 deg, radius 0.33 m
   Turns have an exact radius, so this is the best way to copy a real track.

3. RANDOM - a new random closed track every time (good for testing and training).

4. PHOTO  - a real track: a top-down photo of the mat plus its middle line as points.
       {"image": "class_mat.png", "area": [1.6, 2.344], "road_width": 0.27, "points": [...]}
   The camera then sees the real mat (colours, curbs, start line). See tracks/class_mat.json.

Tracks are saved as JSON files in the `tracks/` folder, so they can be shared and
added to the repo. `python src/track_editor.py` draws a new track with the mouse.
"""

from __future__ import annotations

import glob
import json
import math
import os

import numpy as np

TRACKS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tracks")

BUILTIN: dict[str, dict] = {
    # --- simple loops ---------------------------------------------------------
    "oval": {"points": [(1.0, 0.6), (3.0, 0.6), (3.6, 1.0), (3.6, 2.0), (3.0, 2.4),
                        (1.0, 2.4), (0.4, 2.0), (0.4, 1.0)]},
    "kidney": {"points": [(1.0, 0.6), (2.0, 0.55), (3.0, 0.6), (3.55, 1.1), (3.5, 1.9), (3.0, 2.4),
                          (2.6, 2.42), (2.0, 2.12), (1.4, 2.42), (1.0, 2.4), (0.5, 1.9), (0.45, 1.1)]},
    "chicane": {"points": [(0.9, 0.6), (1.8, 0.6), (2.4, 0.9), (3.0, 0.65), (3.5, 0.85), (3.6, 1.6),
                           (3.4, 2.3), (2.6, 2.45), (2.0, 2.2), (1.4, 2.45), (0.7, 2.3), (0.4, 1.5),
                           (0.5, 0.85)]},
    # --- race tracks ------------------------------------------------------------
    # Winding track with many U-turns, like the mat in the assignment photo.
    "serpentine": {"start": (0.75, 2.6, 0), "drive": [
        ("F", 2.6), ("L", 90, 0.35), ("F", 1.5),
        ("L", 180, 0.33), ("F", 1.15), ("R", 180, 0.33), ("F", 1.15),
        ("L", 180, 0.33), ("F", 1.15), ("R", 180, 0.33), ("F", 1.15),
        ("L", 180, 0.33), ("F", 1.5), ("L", 90, 0.35)]},
    # Long straight, hairpin, S-bends, fast sweeper.
    "grand_prix": {"area": (4.8, 3.0), "start": (0.85, 0.45, 0), "drive": [
        ("F", 3.0), ("R", 90, 0.45), ("F", 0.35),
        ("R", 180, 0.35), ("F", 0.15), ("L", 180, 0.35),       # hairpin + counter-hairpin
        ("F", 0.7), ("R", 90, 0.4), ("F", 0.35),
        ("L", 45, 0.4), ("R", 90, 0.4), ("L", 45, 0.4),        # S-bend
        ("F", 0.119), ("R", 90, 0.45), ("F", 0.9), ("R", 90, 0.4)]},
    # Fast flowing track with a double-apex corner.
    "speedway": {"start": (1.0, 0.45, 0), "drive": [
        ("F", 2.0), ("R", 60, 0.6), ("R", 30, 0.6), ("F", 0.6), ("R", 90, 0.45),
        ("F", 0.4), ("R", 30, 0.5), ("L", 60, 0.5), ("R", 30, 0.5),
        ("F", 0.588), ("R", 45, 0.5), ("F", 0.3), ("R", 45, 0.5), ("F", 0.388), ("R", 90, 0.55)]},
}


# ----------------------------------------------------------------------------
def drive_to_points(start, program, step: float = 0.01) -> np.ndarray:
    """Turn a DRIVE program into dense points. Returns (N, 2) array."""
    x, y, h = start[0], start[1], math.radians(start[2])
    pts = [(x, y)]
    for cmd in program:
        if cmd[0] == "F":
            n = max(1, int(cmd[1] / step))
            for _ in range(n):
                x += math.cos(h) * cmd[1] / n
                y += math.sin(h) * cmd[1] / n
                pts.append((x, y))
        else:
            ang, r = math.radians(cmd[1]), cmd[2]
            sign = -1 if cmd[0] == "L" else 1          # y points down: left = heading decreases
            n = max(2, int(ang * r / step))
            for _ in range(n):
                h += sign * ang / n
                x += math.cos(h) * ang * r / n
                y += math.sin(h) * ang * r / n
                pts.append((x, y))
    pts = np.array(pts)
    gap = float(np.linalg.norm(pts[-1] - pts[0]))
    if gap > 0.05:
        print(f"WARNING: the drive program ends {gap:.2f} m away from its start. The loop is closed with a "
              f"short straight; adjust the lengths if the track looks wrong.")
    return pts[:-1] if gap < 0.02 else pts


def random_points(seed: int | None = None, area=(4.0, 3.0)) -> np.ndarray:
    """A random closed track. The distance from the centre is a sum of a few smooth waves,
    so the loop gets bulges, dents and S-bends but never sharp corners. Tracks that are
    still not drivable are rejected by Track, which then tries the next seed."""
    rng = np.random.default_rng(seed)
    th = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    r = np.ones_like(th)
    for k in (2, 3, 4, 5, 6):
        r += rng.uniform(0.25, 1.0) * (0.75 / k) * np.cos(k * th + rng.uniform(0, 2 * np.pi))
    r = np.maximum(r, 0.25)
    r = 0.15 + 0.85 * r / r.max()
    cx, cy = area[0] / 2, area[1] / 2
    ax, ay = area[0] / 2 - 0.3, area[1] / 2 - 0.3
    return np.stack([cx + ax * r * np.cos(th), cy + ay * r * np.sin(th)], 1)


def load(name_or_path: str, seed: int | None = None):
    """Return (description dict, display name) for a built-in name, 'random', or a JSON file."""
    if name_or_path == "random":
        return {"points": random_points(seed).tolist()}, f"random{'' if seed is None else seed}"
    if name_or_path in BUILTIN:
        return BUILTIN[name_or_path], name_or_path
    path = name_or_path
    if not os.path.exists(path):
        path = os.path.join(TRACKS_DIR, name_or_path if name_or_path.endswith(".json") else name_or_path + ".json")
    with open(path) as f:
        desc = json.load(f)
    if "image" in desc:                      # photo of a real track, next to the JSON file
        desc["image_path"] = os.path.join(os.path.dirname(os.path.abspath(path)), desc["image"])
    return desc, os.path.splitext(os.path.basename(path))[0]


def to_points(desc: dict) -> np.ndarray:
    if "drive" in desc:
        return drive_to_points(desc["start"], desc["drive"])
    return np.asarray(desc["points"], dtype=float)


def save(desc: dict, name: str) -> str:
    os.makedirs(TRACKS_DIR, exist_ok=True)
    path = os.path.join(TRACKS_DIR, name + ".json")
    with open(path, "w") as f:
        json.dump(desc, f, indent=1)
    return path


def available() -> list[str]:
    files = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(TRACKS_DIR, "*.json")))
    return list(BUILTIN) + [f for f in files if f not in BUILTIN] + ["random"]
