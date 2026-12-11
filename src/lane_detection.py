"""
Lane detection: find the MIDDLE LINE of the road in one FPV frame.

Works on both track types we have:
  * white paper with black lines   (bright road, dark lines)
  * dark mat with white lines      (dark road, bright lines / colourful borders)

We never hard-code a colour. Instead we look at the road right in front of
the car, remember its colour, and treat everything that looks different
(edge lines, borders, floor) as "not road".

Steps (KISS):
  1. Keep only the bottom part of the image (the road).
     The top is walls, people and tables.
  2. "Not road" = pixels whose colour is far from the road colour
     + thin lines that contrast with the road (black-hat / top-hat).
  3. Small "not road" blobs are the DASHES of the middle line -> we count
     them as road, so the two lanes become one drivable area.
  4. Keep the drivable area that touches the car (bottom of the image).
  5. Walk up the image row by row: the middle of the road in each row is a
     point of the middle line. In a curve the rows shift sideways, so the
     line bends with the road -- even in sharp 90-degree turns.
  6. If one side of the road is outside the camera view, use the learned
     road width to place the middle point.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class DetectorConfig:
    work_width: int = 320          # frames are resized to this width (speed!)
    roi_top: float = 0.56          # road area starts at this fraction of height
    color_threshold: float = 38.0  # colour distance (Lab) that counts as "not road"
    line_kernel: int = 11          # ~2x line thickness in work pixels
    line_threshold: int = 30       # contrast for thin lines
    dash_max_h: float = 0.30       # blobs shorter than this (x ROI height) ...
    dash_max_w: float = 0.18       # ... and narrower than this (x width) are dashes
    row_step: int = 2              # scan every N-th row
    min_run_frac: float = 0.12     # road narrower than this (x expected width) = end
    horizon: float = 0.52          # horizon row (fraction of height), set by camera tilt
    road_width_k: float = 3.0      # road width growth (px per row below horizon, at width 320)
    road_learn_rate: float = 0.25  # how fast the remembered road colour adapts
    hold_frames: int = 10          # keep last line this long when road is lost


@dataclass
class LaneResult:
    found: bool
    source: str                         # "road" | "memory" | "none"
    path: np.ndarray | None             # Nx2 array of (x, y) middle-line points, near -> far
    work_size: tuple = (0, 0)
    roi_y0: int = 0
    road_mask: np.ndarray | None = None # ROI-sized drivable area (debug)
    nonroad: np.ndarray | None = None   # ROI-sized obstacles/lines (debug)
    road_is_bright: bool = True
    extra: dict = field(default_factory=dict)

    def point_at(self, y: float) -> tuple[float, float] | None:
        """Middle-line point at image row y (or the farthest point if the line ends below y)."""
        if self.path is None or len(self.path) == 0:
            return None
        ys = self.path[:, 1]
        if y <= ys.min():                    # line ends before y -> farthest point
            return tuple(self.path[-1])
        idx = int(np.argmin(np.abs(ys - y)))
        return tuple(self.path[idx])


class LaneDetector:
    def __init__(self, config: DetectorConfig | None = None):
        self.cfg = config or DetectorConfig()
        self.road_lab: np.ndarray | None = None
        self.prev_path: np.ndarray | None = None
        self.missed = 0
        # road width model: width(y) = k * (y - y_h)   (flat ground, pinhole camera)
        self.k: float | None = None
        self.y_h: float | None = None

    def reset(self) -> None:
        self.__init__(self.cfg)

    # ------------------------------------------------------------------
    def _expected_width(self, y: float) -> float | None:
        if self.k is None:                     # start from the default road width
            self.k = self.cfg.road_width_k * self.cfg.work_width / 320
            self.y_h = None
        if self.y_h is None:
            return None
        return max(0.0, self.k * (y - self.y_h))

    def _update_width_model(self, ys, widths, H):
        """Road width in pixels grows linearly below the horizon: w = k * (y - y_h).
        The horizon row is fixed by the camera mount; we only learn k."""
        if len(ys) < 6:
            return
        ys, widths = np.asarray(ys, float), np.asarray(widths, float)
        y_h = self.cfg.horizon * H
        ok = ys > y_h + 5
        if ok.sum() < 6:
            return
        k_def = self.cfg.road_width_k * self.cfg.work_width / 320
        k = float(np.clip(np.median(widths[ok] / (ys[ok] - y_h)), 0.5 * k_def, 2.0 * k_def))
        self.y_h = y_h
        self.k = 0.92 * self.k + 0.08 * k

    # ------------------------------------------------------------------
    def _refine_with_frame_width(self, rows, path, fit_y, fit_w, W):
        """Second pass: rows where one road edge is outside the image were placed using
        the road width. Use the width measured in THIS frame (rows where both edges are
        visible) instead of the long-term average, so the two kinds of rows agree."""
        if len(fit_y) < 5 or not rows:
            return path
        fy, fw = np.asarray(fit_y), np.asarray(fit_w)
        ok = fy > self.y_h + 5
        if ok.sum() < 5:
            return path
        k = float(np.median(fw[ok] / (fy[ok] - self.y_h)))
        ys = np.array([r_[0] for r_ in rows])
        mids = np.full(len(rows), np.nan)
        for i, ((y, l, r, tl, tr), (mid, _)) in enumerate(zip(rows, path)):
            ew = k * (y - self.y_h)
            if tl and tr:
                continue                      # both edges outside the image: unknown here
            if not tl and not tr:
                mid = (l + r) / 2
                if (r - l) > 1.6 * ew:        # leak through a gap in an edge line
                    mid = min((l + ew / 2, r - ew / 2), key=lambda m_: abs(m_ - path[i][0]))
            elif tl:
                mid = r - ew / 2
            elif tr:
                mid = l + ew / 2
            mids[i] = mid
        known = ~np.isnan(mids)
        if known.sum() >= 3 and not known.all():
            # rows with no visible edge: continue the line from the nearest rows that have one
            kn = np.flatnonzero(known)
            first = kn[:10]
            a, b = np.polyfit(ys[first], mids[first], 1)
            for i in np.flatnonzero(~known):
                mids[i] = a * ys[i] + b if i < kn[0] else np.interp(ys[i], ys[kn][::-1], mids[kn][::-1])
        elif not known.any():
            return path
        out, c = [], None
        for y, mid in zip(ys, mids):
            if c is not None:
                mid = float(np.clip(mid, c - W * 0.06, c + W * 0.06))
            c = mid
            out.append((mid, y))
        return out

    # ------------------------------------------------------------------
    def _snap_to_dashes(self, p, dashes, road, y0):
        """The dashes ARE the middle line. If we see dashes close to our path,
        shift the path smoothly so it passes through them."""
        if not dashes:
            return p
        matched = []
        for dx, dy in dashes:
            i = int(np.argmin(np.abs(p[:, 1] - dy)))
            if abs(p[i, 1] - dy) > 4:
                continue
            ew = self._expected_width(dy)
            tol = 0.25 * ew if ew else 0.08 * road.shape[1]
            if abs(dx - p[i, 0]) < tol:
                matched.append((dy, dx - p[i, 0]))
        if len(matched) < 2:
            return p
        my = np.array([m[0] for m in matched])
        mr = np.array([m[1] for m in matched])
        p = p.copy()
        if len(matched) >= 3 and np.ptp(my) > 5:
            a, b = np.polyfit(my, mr, 1)          # shift that changes smoothly with distance
            shift = a * p[:, 1] + b
        else:
            shift = np.full(len(p), float(np.median(mr)))
        lim = 0.25 * np.array([self._expected_width(y) or 0 for y in p[:, 1]])
        p[:, 0] += np.clip(shift, -lim, lim)
        return p

    # ------------------------------------------------------------------
    def detect(self, frame_bgr: np.ndarray) -> LaneResult:
        cfg = self.cfg
        H0, W0 = frame_bgr.shape[:2]
        W = cfg.work_width
        H = int(round(H0 * W / W0))
        img = cv2.resize(frame_bgr, (W, H), interpolation=cv2.INTER_AREA)
        y0 = int(H * cfg.roi_top)
        if self.y_h is None:
            self.y_h = cfg.horizon * H
            self._expected_width(H)            # initialise k
        roi = cv2.GaussianBlur(img[y0:], (5, 5), 0)
        rh = roi.shape[0]

        # ---- 1. road colour (sampled in front of the car) ----
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.int16)
        cx = int(self.prev_path[0, 0]) if self.prev_path is not None else W // 2
        cx = int(np.clip(cx, W // 6 + 1, W - W // 6 - 1))
        x1, x2 = max(0, cx - W // 6), min(W, cx + W // 6)
        patch = lab[int(rh * 0.6):, x1:x2].reshape(-1, 3)
        sample = np.median(patch, axis=0)
        if self.road_lab is None:
            self.road_lab = sample.astype(np.float32)
        else:
            self.road_lab += cfg.road_learn_rate * (sample - self.road_lab)
        road_lab = self.road_lab
        road_is_bright = road_lab[0] > 120

        # ---- 2. "not road" mask ----
        # Brightness: only "the wrong way" counts. On a bright road only DARKER things
        # are not-road (glare is fine); on a dark road only BRIGHTER things (shadows are fine).
        # Colour: the road is grey/white/black, so anything more COLOURFUL than the road
        # (wooden floor, grass, red-white curbs, water) is not-road. Hue does not matter.
        rl = road_lab.astype(np.int16)
        dL = (rl[0] - lab[..., 0]) if road_is_bright else (lab[..., 0] - rl[0])
        dL = np.clip(dL, 0, 255)
        chroma = np.abs(lab[..., 1] - 128) + np.abs(lab[..., 2] - 128)
        road_chroma = abs(int(rl[1]) - 128) + abs(int(rl[2]) - 128)
        dC = np.clip(chroma - road_chroma, 0, 255)
        dist = (0.8 * dL + 1.5 * dC).astype(np.float32)
        nonroad = (dist > cfg.color_threshold).astype(np.uint8) * 255

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.line_kernel, cfg.line_kernel))
        hat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT if road_is_bright else cv2.MORPH_TOPHAT, k)
        nonroad |= (hat > cfg.line_threshold).astype(np.uint8) * 255
        nonroad = cv2.morphologyEx(nonroad, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

        # ---- 3. dashes (small blobs) are part of the road ----
        n, labels, stats, cents = cv2.connectedComponentsWithStats(nonroad, connectivity=8)
        hgt, wid = stats[:, cv2.CC_STAT_HEIGHT], stats[:, cv2.CC_STAT_WIDTH]
        top = stats[:, cv2.CC_STAT_TOP]
        small = (hgt < cfg.dash_max_h * rh) & (wid < cfg.dash_max_w * W)
        # The dash right under the camera looks huge (low camera). A narrow blob that touches
        # the bottom but not the image sides is still a dash, not a side line.
        left = stats[:, cv2.CC_STAT_LEFT]
        near_dash = (top + hgt >= rh - 1) & (top > 0.15 * rh) & (wid < 0.22 * W) & \
                    (left > 0) & (left + wid < W - 1)
        small |= near_dash
        small[0] = False
        dash_ids = np.nonzero(small)[0]
        keep = ~small
        keep[0] = False
        barrier = keep[labels].astype(np.uint8) * 255
        is_dash = small & (stats[:, cv2.CC_STAT_AREA] > 4) & \
            (stats[:, cv2.CC_STAT_AREA] > 0.35 * stats[:, cv2.CC_STAT_WIDTH] * stats[:, cv2.CC_STAT_HEIGHT])
        dashes = [(float(cents[i][0]), float(cents[i][1] + y0)) for i in np.nonzero(is_dash)[0]]

        # ---- 4. drivable area connected to the car ----
        free = cv2.bitwise_not(barrier)
        n2, lab2 = cv2.connectedComponents(free, connectivity=4)
        # the road component with the most pixels in the band just in front of the car
        band = lab2[int(rh * 0.7):, max(0, cx - W // 4):min(W, cx + W // 4)]
        ids, counts = np.unique(band[band > 0], return_counts=True)
        seed_x = int(np.clip(cx, 0, W - 1))
        if len(ids):
            seed = ids[np.argmax(counts)]
            road = (lab2 == seed).astype(np.uint8)
        else:
            road = np.zeros_like(free)

        # ---- 5. walk up the rows ----
        path, fit_y, fit_w, rows = [], [], [], []
        c = float(seed_x)
        for ry in range(rh - 1, -1, -cfg.row_step):
            row = road[ry]
            xs = np.flatnonzero(row)
            if len(xs) == 0:
                if path:
                    break
                continue                     # road starts a bit higher up

            # runs of consecutive road pixels
            splits = np.flatnonzero(np.diff(xs) > 1)
            starts = np.r_[xs[0], xs[splits + 1]]
            ends = np.r_[xs[splits], xs[-1]]
            inside = np.nonzero((starts <= c) & (ends >= c))[0]
            if len(inside):
                j = inside[0]
            else:
                gap = np.minimum(np.abs(starts - c), np.abs(ends - c))
                j = int(np.argmin(gap))
                if path and gap[j] > W * 0.08:
                    break
            l, r = float(starts[j]), float(ends[j])
            y_full = ry + y0
            ew = self._expected_width(y_full)
            touch_l, touch_r = l <= 0, r >= W - 1
            if ew is not None and (r - l) < cfg.min_run_frac * ew and len(path) > 5:
                break
            if not touch_l and not touch_r:
                fit_y.append(y_full)              # both edges visible: measure the width
                fit_w.append(r - l)
            if ew is not None and (r - l) > 1.6 * ew and not (touch_l and touch_r):
                # road area leaked through a gap in an edge line -> trust the side near us
                cand = [l + ew / 2, r - ew / 2]
                mid = min(cand, key=lambda m: abs(m - c))
            elif not touch_l and not touch_r:
                mid = (l + r) / 2
            elif ew is not None and touch_l and not touch_r:
                mid = r - ew / 2
            elif ew is not None and touch_r and not touch_l:
                mid = l + ew / 2
            else:
                mid = (l + r) / 2
            # don't jump more than a little per row
            if path:
                mid = float(np.clip(mid, c - W * 0.06, c + W * 0.06))
            elif not len(inside):
                c = mid                      # first row: jump onto the road
            c = mid
            path.append((mid, float(y_full)))
            rows.append((float(y_full), l, r, touch_l, touch_r))

        self._update_width_model(fit_y, fit_w, H)
        path = self._refine_with_frame_width(rows, path, fit_y, fit_w, W)

        res = LaneResult(False, "none", None, (W, H), y0, road, barrier, road_is_bright,
                         extra={"dashes": dashes})
        if len(path) >= 6:
            p = np.array(path, dtype=np.float32)
            # smooth along the line
            kx = np.ones(5) / 5
            p[:, 0] = np.convolve(np.pad(p[:, 0], 2, mode="edge"), kx, mode="valid")
            p = self._snap_to_dashes(p, dashes, road, y0)
            k9 = np.ones(9) / 9
            p[:, 0] = np.convolve(np.pad(p[:, 0], 4, mode="edge"), k9, mode="valid")
            res.path, res.found, res.source = p, True, "road"
            self.prev_path, self.missed = p, 0
        else:
            self.missed += 1
            if self.prev_path is not None and self.missed <= cfg.hold_frames:
                res.path, res.source = self.prev_path, "memory"
            else:
                self.prev_path = None
        return res
