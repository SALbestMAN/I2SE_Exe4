"""
Track: the shape of the road and the top-down picture of it.

A track is a closed loop (in metres). The loop is the MIDDLE LINE of the road.
Where tracks come from (built-in, JSON files, random, the editor): see track_library.py.

Two styles, like the real tracks we have:
  "paper"  white paper, solid black side lines, dashed black middle line
  "mat"    dark asphalt, white side lines, dashed white middle line, green around
  "pink"   pink board, solid black side lines, dashed black middle line
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import track_library

@dataclass
class TrackConfig:
    name: str = "kidney"        # built-in name, "random", or path / name of a JSON file in tracks/
    seed: int | None = None     # for "random"
    style: str = "paper"        # "paper" | "mat" | "pink"
    road_width: float = 0.22    # m, between the centres of the two side lines
    line_width: float = 0.009   # m
    dash_length: float = 0.03   # m
    dash_gap: float = 0.05      # m
    area: tuple = (4.0, 3.0)    # m, size of the floor area
    mpp: float = 0.0025         # metres per pixel of the top-down map


def _catmull_rom_closed(pts: np.ndarray, samples_per_seg: int = 200) -> np.ndarray:
    """Smooth closed curve through all control points."""
    n = len(pts)
    out = []
    for i in range(n):
        p0, p1, p2, p3 = pts[(i - 1) % n], pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        t = np.linspace(0, 1, samples_per_seg, endpoint=False)[:, None]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return np.vstack(out)


def _resample(curve: np.ndarray, step: float) -> np.ndarray:
    """Points every `step` metres along a closed curve."""
    closed = np.vstack([curve, curve[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    new_s = np.arange(0, s[-1], step)
    return np.stack([np.interp(new_s, s, closed[:, 0]), np.interp(new_s, s, closed[:, 1])], 1)


class Track:
    def __init__(self, config: TrackConfig | None = None, points=None):
        self.cfg = cfg = config or TrackConfig()
        from_library = points is None
        self.photo = None
        if from_library:
            desc, self.display_name = track_library.load(cfg.name, cfg.seed)
            if "image_path" in desc:
                self.photo = cv2.imread(desc["image_path"])
                if self.photo is None:
                    raise FileNotFoundError(desc["image_path"])
            points = track_library.to_points(desc)
            if "road_width" in desc:
                cfg.road_width = float(desc["road_width"])
            if "area" in desc:
                cfg.area = tuple(desc["area"])
        else:
            self.display_name = cfg.name
        ctrl = np.asarray(points, dtype=float)
        curve = ctrl if len(ctrl) > 150 else _catmull_rom_closed(ctrl)   # dense = already smooth
        self.center = _resample(curve, 0.005)                             # middle line, 5 mm steps
        d = np.roll(self.center, -1, 0) - np.roll(self.center, 1, 0)
        self.tangent = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.normal = np.stack([-self.tangent[:, 1], self.tangent[:, 0]], 1)  # points to the right
        self.length = len(self.center) * 0.005
        self.min_radius = self._min_radius()
        self.problems = self.check()
        if self.problems and cfg.name == "random" and from_library and getattr(self, "_tries", 0) < 200:
            # random track not drivable -> try the next seed
            self._tries = getattr(self, "_tries", 0) + 1
            if not hasattr(self, "_asked_seed"):
                self._asked_seed = cfg.seed
            cfg.seed = (cfg.seed or 0) + 1000
            self.__init__(cfg)
            return
        if hasattr(self, "_asked_seed"):
            self.display_name = f"random{'' if self._asked_seed is None else self._asked_seed}"
            cfg.seed = self._asked_seed
        for p in self.problems:
            print(f"WARNING ({self.display_name}): {p}")
        self.map = self._draw()

    def check(self) -> list[str]:
        """Things that make a track impossible to drive or draw."""
        cfg, out = self.cfg, []
        if self.photo is not None:
            return out                 # a real track is what it is: no design checks
        if self.min_radius < cfg.road_width:
            out.append(f"a turn has radius {self.min_radius:.2f} m, tighter than the road width "
                       f"({cfg.road_width} m). Make that turn wider.")
        # two parts of the road too close to each other (overlap)
        c = self.center[::4]
        n = len(c)
        d = np.sqrt(((c[:, None, :] - c[None, :, :]) ** 2).sum(-1))
        idx = np.arange(n)
        along = np.abs(idx[:, None] - idx[None, :]) * 0.02
        along = np.minimum(along, self.length - along)
        close = (d < cfg.road_width + 0.06) & (along > 0.6)
        if close.any():
            i = int(np.argwhere(close)[0][0])
            out.append(f"two parts of the road touch near ({c[i, 0]:.2f}, {c[i, 1]:.2f}) m. Move them apart.")
        m = 0.15 + cfg.road_width / 2
        if (self.center[:, 0].min() < m or self.center[:, 1].min() < m or
                self.center[:, 0].max() > cfg.area[0] - m or self.center[:, 1].max() > cfg.area[1] - m):
            out.append(f"the road goes outside the {cfg.area[0]} x {cfg.area[1]} m floor area.")
        return out

    def _min_radius(self) -> float:
        """Smallest turn radius along the middle line (m)."""
        k = 20                                   # compare tangents 10 cm apart
        t0, t1 = self.tangent, np.roll(self.tangent, -k, 0)
        ang = np.arccos(np.clip((t0 * t1).sum(1), -1, 1))
        return float((k * 0.005) / max(ang.max(), 1e-6))

    # ------------------------------------------------------------------
    def start_pose(self) -> tuple[float, float, float]:
        x, y = self.center[0]
        tx, ty = self.tangent[0]
        return float(x), float(y), float(np.arctan2(ty, tx))

    def locate(self, x: float, y: float, hint: int | None = None) -> tuple[int, float]:
        """Nearest middle-line index and signed distance from it (+ = right of the line)."""
        n = len(self.center)
        if hint is None:
            idx = np.arange(n)
        else:
            idx = (hint + np.arange(-120, 121)) % n            # search only nearby
        d = self.center[idx] - (x, y)
        i = int(idx[np.argmin((d ** 2).sum(1))])
        lat = float(np.dot((x, y) - self.center[i], self.normal[i]))
        return i, lat

    # ------------------------------------------------------------------
    def _draw(self) -> np.ndarray:
        cfg = self.cfg
        W, H = int(cfg.area[0] / cfg.mpp), int(cfg.area[1] / cfg.mpp)
        if self.photo is not None:     # real track: the photo IS the floor
            return cv2.resize(self.photo, (W, H), interpolation=cv2.INTER_CUBIC)
        P = lambda a: np.round(a / cfg.mpp * 16).astype(np.int32)      # 4-bit sub-pixel for smooth lines
        sh = 4
        lw = max(1, int(round(cfg.line_width / cfg.mpp)))
        half = cfg.road_width / 2

        if cfg.style in ("paper", "pink"):
            img = np.full((H, W, 3), (70, 95, 125), np.uint8)             # wooden floor
            m = int(0.15 / cfg.mpp)
            sheet = (236, 238, 240) if cfg.style == "paper" else (178, 142, 228)   # white / pink board
            cv2.rectangle(img, (m, m), (W - m, H - m), sheet, -1)
            line = (25, 25, 25)
        else:
            img = np.full((H, W, 3), (95, 110, 120), np.uint8)
            m = int(0.10 / cfg.mpp)
            cv2.rectangle(img, (m, m), (W - m, H - m), (55, 140, 60), -1)   # green mat
            road = int(round((cfg.road_width + cfg.line_width * 3) / cfg.mpp))
            cv2.polylines(img, [P(self.center)], True, (58, 54, 52), road, cv2.LINE_AA, sh)
            line = (235, 235, 235)

        for side in (+1, -1):
            cv2.polylines(img, [P(self.center + side * self.normal * half)], True, line, lw, cv2.LINE_AA, sh)

        period = cfg.dash_length + cfg.dash_gap
        s = np.arange(len(self.center)) * 0.005
        on = (s % period) < cfg.dash_length
        starts = np.flatnonzero(on & ~np.roll(on, 1))
        for a in starts:
            b = a
            while on[(b + 1) % len(on)] and b - a < 400:
                b += 1
            seg = self.center[np.arange(a, b + 1) % len(self.center)]
            cv2.polylines(img, [P(seg)], False, line, lw, cv2.LINE_AA, sh)

        return img
