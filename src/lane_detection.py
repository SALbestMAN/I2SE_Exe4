"""
Lane detection: find the MIDDLE LINE of the road in one FPV frame.

Works on both track types we have:
  * white paper with black lines   (bright road, dark lines)
  * dark mat with white lines      (dark road, bright lines / colourful borders)

We never hard-code a colour. Instead we look at the road right in front of
the car, remember its colour, and treat everything that looks different
(edge lines, borders, floor) as "not road".

Two methods, the first one wins when it sees the line:

A. DASHED LINE (main method, measured best on the real videos)
  1. Find thin marks that contrast with the road (top-hat / black-hat),
     are elongated, not colourful, and not too long for their distance.
  2. Pieces of a solid line (collinear, almost touching) are thrown away.
  3. Link the dashes into a line: the next dash lies along the direction of
     this dash, a few dash lengths away, no bigger, and no solid line in between.
  4. Take the line that starts near the car (bottom of the image) and is
     closest to where the line was in the last frame.

B. ROAD AREA (fallback, and used for the far part of the line)
  1. "Not road" = pixels whose colour is far from the road colour in front
     of the car + thin lines that contrast with the road.
  2. Small blobs (dashes) count as road, so both lanes become one area.
  3. Walk up the rows of the area that touches the car; the middle of each
     row is a point of the middle line. If one road edge is outside the
     image, the learned road width places the point.

If A and B agree, B is used (it reaches farther and is smoother).
If they disagree, A is used (B is fooled by white paper outside the track
and by neighbouring roads on the mat).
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
    road_width_tol: float = 2.0    # the learned road width stays within road_width_m / tol .. * tol
    road_width_m: float = 0.25     # starting guess of the road width (m); learned while driving
    road_learn_rate: float = 0.25  # how fast the remembered road colour adapts
    hold_frames: int = 10          # keep last line this long when road is lost
    dash_kernel: int = 13          # dashes thinner than this (work px) stand out
    dash_contrast: float = 35.0    # min contrast of a dash against the road
    dash_min_area: int = 5         # smaller blobs are noise
    dash_min_elong: float = 1.8    # dash length / thickness
    dash_angle: float = 28.0       # max angle (deg) between a dash and the line to the next dash
    dash_max_gap: float = 4.0      # max gap to the next dash (x dash length)
    dash_ring_chroma: float = 28.0 # surroundings coloured unlike the road (curbs, grass) = not a middle dash
    min_chain: int = 3             # dashes needed to trust the dashed line
    side_dL: float = 45.0          # beside a middle dash: road brightness within this
    side_dC: float = 22.0          # ... and road colour within this
    edge_weight: float = 0.4       # a mark without road on both sides counts this much
    dash_max_len: float = 0.6      # a dash is shorter than this (x road width at its row)
    dash_min_steep: float = 0.0   # the first dash of a line goes up the image at least this much (sin)
    enclosed_dash_w: float = 0.3   # enclosed mark narrower than this (x road width) = dash
    coloured_road: float = 18.0   # road chroma above this = coloured board (pink): colour test both ways
    dash_max_elong: float = 99.0   # longer and thinner than this = piece of a solid line (6.5 on the boards)
    use_edge_lines: bool = False   # boards: no dashed line -> follow the nearest solid line at half a road width
    edge_min_len: float = 0.25     # a solid line is at least this long (x image width)
    # --- board mode (black lines on one colour; used by the car on the boards) ---
    board_mode: bool = False
    board_fallback: bool = True     # no dashes seen: try the road-area method (False = keep the last dashes)
    board_start_angle: float = 90.0  # deg: the first dash must point roughly forward (not a piece of a crossing line)
    board_edge_cut: bool = False    # a mark cut by the picture's left/right/bottom edge is not a dash
                                    # (a solid line cut by the edge looks short); bottom-centre is kept
    board_try: int = 1              # nearest start candidates tried (longest chain wins)
    board_jump: float = 0.0         # metres: a new line whose start is this far sideways from the last
                                    # one is not trusted at once (the dashed line cannot jump); 0 = off
    board_jump_frames: int = 6      # ...accepted anyway after this many frames in a row
    board_side_min: float = 0.22    # m, a mark longer than this is a side line
    board_black: float = 0.70       # a mark must be darker than this part of the board around it
    board_jump_side: float = 0.08   # m, a row of dashes this far from the last line is not believed (2-5 pictures)
    board_dark: float = 0.6         # beside a dash it is at least this bright (part of the board's brightness)
    board_agree: float = 0.08       # m, dashes further than this from the middle given by a side line are not dashes
    board_max_sat: int = 255        # marks more coloured than this are ignored (255 = off)
    board_three: bool = False       # follow the ROAD from all three lines (dashed middle + both solid sides)
    board_half_width: float = 0.11  # metres (sim scale): middle -> side line; learned while driving
    board_track_step: float = 0.02  # path tracker step
    board_track_radius: float = 0.06
    board_memory: int = 10          # frames the last dashed line is kept when no dashes are seen
    board_kernel: int = 21         # marks thinner than this (work px) stand out
    board_contrast: float = 35.0   # how much darker than the board a mark must be
    board_max_dist: float = 0.6    # m, farther marks are too small to measure
    board_dash_min: float = 0.008  # m, a dash is at least this long on the floor
    board_dash_max: float = 0.085  # m, ... and at most this long (solid lines are longer)
    board_dash_width: float = 0.035  # m, ... and at most this wide
    board_start_dist: float = 0.30 # m, the first dash is at most this far ahead
    board_start_side: float = 0.14 # m, ... and this far to the side of where the line was
    board_min_gap: float = 0.012   # m, dashes have a gap at least this long (a broken solid line has less)
    board_link_max: float = 0.14   # m, the next dash is at most this far
    board_turn_deg: float = 55.0   # the line may bend this much from dash to dash
    dash_min_gap: float = 0.25     # dashes have a gap of at least this (x dash length)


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
        self.prev_chain = None
        self.polarity: float | None = None          # > 0: dark lines on a light road
        self.prev_path: np.ndarray | None = None
        self.missed = 0
        self._chain_age = 99
        # road width model: width(y) = k * g(y), k = road width in metres and g(y) = pixels per
        # metre (sideways) at image row y, from the camera model (lens distortion included)
        self.k: float | None = None
        self.y_h: float | None = None
        self._g: np.ndarray | None = None

    def reset(self) -> None:
        self.__init__(self.cfg)

    # ------------------------------------------------------------------
    def _make_g(self, W: int, H: int) -> None:
        from geometry import CameraGeometry
        cam = CameraGeometry()
        g = np.zeros(H)
        for v in range(H):
            fw, _ = cam.to_ground(cam.width / 2, (v + 0.5) * cam.height / H)
            if not np.isfinite(fw) or fw <= 0:
                continue
            us = []
            for r in (-0.5, 0.5):
                xd, yd = r / fw, cam.height_m / fw
                xu, yu = xd, yd
                for _ in range(4):
                    r2 = (xu ** 2 + yu ** 2) / ((cam.width / 2 / cam.f) ** 2)
                    xu, yu = xd / (1 + cam.distortion * r2), yd / (1 + cam.distortion * r2)
                us.append(xu * cam.f + cam.width / 2)
            g[v] = (us[1] - us[0]) * W / cam.width
        self._g = g
        self.y_h = float(np.argmax(g > 0)) if (g > 0).any() else cam.horizon * H

    def g(self, y):
        yi = np.clip(np.asarray(y, float), 0, len(self._g) - 1).astype(int)
        return self._g[yi]

    def _expected_width(self, y: float) -> float | None:
        if self.k is None:                     # start from the default road width
            self.k = self.cfg.road_width_m
        if self._g is None:
            return None
        return float(self.k * self.g(y))

    def _update_width_model(self, ys, widths, H):
        """Learn the road width in metres from rows where both edges are visible."""
        if len(ys) < 6 or self._g is None:
            return
        ys, widths = np.asarray(ys, float), np.asarray(widths, float)
        gy = self.g(ys)
        ok = (ys > self.y_h + 5) & (gy > 0)
        if ok.sum() < 6:
            return
        tol = self.cfg.road_width_tol
        k = float(np.clip(np.median(widths[ok] / gy[ok]), self.cfg.road_width_m / tol, self.cfg.road_width_m * tol))
        self.k = 0.92 * self.k + 0.08 * k

    # ------------------------------------------------------------------
    def _refine_with_frame_width(self, rows, path, fit_y, fit_w, W):
        """Second pass: rows where one road edge is outside the image were placed using
        the road width. Use the width measured in THIS frame (rows where both edges are
        visible) instead of the long-term average, so the two kinds of rows agree."""
        if len(fit_y) < 5 or not rows or self.y_h is None:
            return path
        fy, fw = np.asarray(fit_y), np.asarray(fit_w)
        ok = fy > self.y_h + 5
        if ok.sum() < 5:
            return path
        gy = self.g(fy[ok])
        tol = self.cfg.road_width_tol
        k = float(np.clip(np.median(fw[ok] / np.maximum(gy, 1e-6)), self.cfg.road_width_m / tol, self.cfg.road_width_m * tol))
        ys = np.array([r_[0] for r_ in rows])
        mids = np.full(len(rows), np.nan)
        for i, ((y, l, r, tl, tr), (mid, _)) in enumerate(zip(rows, path)):
            ew = k * float(self.g(y))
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
    def _find_dashes(self, roi, lab, road_is_bright, y0=0, road_lab=None):
        """Middle-line dash candidates: thin, elongated marks that contrast with the road
        (bright on a dark mat, dark on white paper) and are surrounded by plain road."""
        cfg = self.cfg
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.dash_kernel, cfg.dash_kernel))
        hat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT if not road_is_bright else cv2.MORPH_BLACKHAT, k)
        thr = max(cfg.dash_contrast, 0.35 * float(np.percentile(hat, 99.5)))
        m = (hat > thr).astype(np.uint8)
        chroma = (np.abs(lab[..., 1] - 128) + np.abs(lab[..., 2] - 128)).astype(np.float32)
        m[chroma > cfg.dash_ring_chroma] = 0                 # dashes are white or black, never colourful
        # colour difference from the road (a coloured board, e.g. pink, is still plain road)
        if road_lab is not None:
            dcol = (np.abs(lab[..., 1] - float(road_lab[1])) + np.abs(lab[..., 2] - float(road_lab[2]))).astype(np.float32)
        else:
            dcol = chroma
        n, labels, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
        rh, W = m.shape
        out = []
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < cfg.dash_min_area or area > 0.02 * rh * W:
                continue
            x, y, w, h = stats[i, :4]
            if w > 0.3 * W or h > 0.6 * rh:
                continue
            ys, xs = np.nonzero(labels[y:y + h, x:x + w] == i)
            pts = np.stack([xs + x, ys + y], 1).astype(np.float32)
            c = pts.mean(0)
            cov = np.cov((pts - c).T) if len(pts) > 2 else np.eye(2)
            ev, evec = np.linalg.eigh(cov)
            ev = np.maximum(ev, 1e-3)
            elong = float(np.sqrt(ev[1] / ev[0]))
            if elong < cfg.dash_min_elong or elong > cfg.dash_max_elong:
                continue                                     # a blob, or a long thin piece of a solid line
            u = evec[:, 1]
            if u[1] > 0:
                u = -u                                       # point "up the image"
            length = 4.0 * float(np.sqrt(ev[1]))
            ew = self._expected_width(float(c[1]) + y0)
            if ew and length > cfg.dash_max_len * ew:          # a piece of a solid line, not a dash
                continue
            # surroundings must be plain road, not grass / curbs / wood
            x1, y1 = max(0, x - 3), max(0, y - 3)
            x2, y2 = min(W, x + w + 3), min(rh, y + h + 3)
            ring = (labels[y1:y2, x1:x2] != i)
            if float(np.mean(dcol[y1:y2, x1:x2][ring])) > cfg.dash_ring_chroma * 0.8:
                continue
            side = 1.0 if road_lab is None or self._road_on_both_sides(
                lab, c, u, length, ew, road_lab, road_is_bright) else self.cfg.edge_weight
            out.append((float(c[0]), float(c[1]), float(u[0]), float(u[1]), length, side))
        return out

    @staticmethod
    def _crosses(barrier, a, b):
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) + 1
        if n < 4:
            return False
        xs = np.linspace(a[0], b[0], n)[1:-1].round().astype(int)
        ys = np.linspace(a[1], b[1], n)[1:-1].round().astype(int)
        h, w = barrier.shape
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        if not ok.any():
            return False
        return bool(np.mean(barrier[ys[ok], xs[ok]] > 0) > 0.2)

    def _road_on_both_sides(self, lab, c, u, length, ew, road_lab, road_is_bright):
        """A middle dash has road on its left AND on its right. A piece of an edge line or
        curb has something else (grass, floor, kerb colour, the other road colour) on one side."""
        rh, W = lab.shape[:2]
        nrm = np.array([-u[1], u[0]])
        off = max(4.0, 0.12 * ew) if ew else 6.0
        ok = 0
        for sgn in (-1, 1):
            q = c + sgn * off * nrm
            x, y = int(round(q[0])), int(round(q[1]))
            if x < 0 or x >= W or y < 0 or y >= rh:
                ok += 1                                       # outside the image: no evidence
                continue
            win = lab[max(0, y - 1):y + 2, max(0, x - 2):x + 3].reshape(-1, 3).astype(np.float32)
            m = np.median(win, axis=0)
            dL = (road_lab[0] - m[0]) if road_is_bright else (m[0] - road_lab[0])
            dC = abs(m[1] - road_lab[1]) + abs(m[2] - road_lab[2])
            if dL < self.cfg.side_dL and dC < self.cfg.side_dC:
                ok += 1
        return ok == 2

    def _chain_dashes(self, dashes, rh, W, prev_x, barrier=None):
        """Link dashes into dashed lines: the next dash lies roughly along the direction of
        this dash (and of itself), a few dash lengths away and not bigger.
        The chosen line must start near the car (bottom of the image)."""
        cfg = self.cfg
        if len(dashes) < 2:
            return None
        D = sorted(dashes, key=lambda d: -d[1])               # bottom first
        cosmax = np.cos(np.radians(cfg.dash_angle))
        solid = set()
        for i in range(len(D)):
            for j in range(i + 1, len(D)):
                xi, yi, uxi, uyi, li = D[i][:5]
                xj, yj, uxj, uyj, lj = D[j][:5]
                dist = float(np.hypot(xj - xi, yj - yi))
                if dist < 1e-3:
                    continue
                vx, vy = (xj - xi) / dist, (yj - yi) / dist
                gap = dist - (li + lj) / 2
                if abs(vx * uxi + vy * uyi) > cosmax and abs(vx * uxj + vy * uyj) > cosmax \
                        and gap < cfg.dash_min_gap * min(li, lj):
                    solid.update((i, j))                      # pieces of one solid line
        D = [d for k, d in enumerate(D) if k not in solid]
        n = len(D)
        if n < 2:
            return None
        # possible links i -> j (distance, size and "no solid line in between" checks)
        links = [[] for _ in range(n)]
        cos_loose = np.cos(np.radians(cfg.dash_angle + 15))
        for i in range(n):
            xi, yi, uxi, uyi, li = D[i][:5]
            for j in range(n):
                if j == i:
                    continue
                xj, yj, uxj, uyj, lj = D[j][:5]
                dx, dy = xj - xi, yj - yi
                dist = float(np.hypot(dx, dy))
                gap = dist - (li + lj) / 2                     # empty space between the dashes
                if dist < 1e-3 or gap > cfg.dash_max_gap * max(min(li, lj), 3.0) or dist > 0.4 * W:
                    continue
                if gap < -0.2 * li:                           # overlapping: same mark
                    continue
                vx, vy = dx / dist, dy / dist
                if abs(vx * uxj + vy * uyj) < cos_loose:      # the next dash points along the link
                    continue
                if lj > 1.4 * li + 3:                         # farther dashes look smaller
                    continue
                if barrier is not None and self._crosses(barrier, (xi + vx * 0.6 * li, yi + vy * 0.6 * li),
                                                           (xj - vx * 0.6 * lj, yj - vy * 0.6 * lj)):
                    continue                                  # a solid line is in between
                links[i].append((dist, j, vx, vy))

        def walk(i):
            """Follow the line: the next dash must lie along the current direction, which
            starts as the first dash's direction and then follows the links (so the
            line may bend, as in a U-turn)."""
            ch, seen = [i], {i}
            dx_, dy_ = D[i][2], D[i][3]
            while len(ch) < 30:
                best = None
                for dist, j, vx, vy in links[ch[-1]]:
                    if j in seen or vx * dx_ + vy * dy_ < cosmax:
                        continue
                    if best is None or dist < best[0]:
                        best = (dist, j, vx, vy)
                if best is None:
                    break
                _, j, vx, vy = best
                uxj, uyj = D[j][2], D[j][3]
                if uxj * vx + uyj * vy < 0:
                    uxj, uyj = -uxj, -uyj
                dx_, dy_ = vx + uxj, vy + uyj                 # new direction: link + dash
                nrm = np.hypot(dx_, dy_) or 1.0
                dx_, dy_ = dx_ / nrm, dy_ / nrm
                ch.append(j)
                seen.add(j)
            return ch

        scored = []
        for i in range(n):
            if D[i][1] < 0.4 * rh:                            # must start near the car
                continue
            if abs(D[i][3]) < cfg.dash_min_steep:             # first dash must point away from the car
                continue
            ch = walk(i)
            if len(ch) < 2:
                continue
            x0, y0_, ux, uy, l0 = D[ch[0]][:5]
            xb = x0 - (rh - 1 - y0_) * ux / uy if uy < -0.3 else x0
            score = sum(D[k][5] for k in ch) + 2.0 * y0_ / rh
            ref = prev_x if prev_x is not None else W / 2
            score -= abs(xb - ref) / (0.3 * W)
            scored.append((score, ch))
        if not scored:
            return None
        scored.sort(key=lambda t: -t[0])
        return [D[i] for i in scored[0][1]]

    def _chain_path(self, chain, rh, y0, W):
        """Polyline through the dashes, from the bottom of the image to the last dash."""
        pts = []
        x0, y0_, ux, uy, l0 = chain[0][:5]
        if uy < -0.25:                                        # continue the first dash down to the car
            t = (rh - 1 - y0_) / -uy
            t = min(t, 3 * rh)
            pts.append((x0 - ux * t, rh - 1.0))
        for (x, y, ux, uy, l, *_) in chain:
            pts.append((x, y))
        p = np.array(pts, np.float32)
        p[:, 1] += y0
        # densify (about every 2 px)
        out = [p[0]]
        for a, b in zip(p[:-1], p[1:]):
            n = max(1, int(np.hypot(*(b - a)) / 2))
            for t in np.linspace(0, 1, n + 1)[1:]:
                out.append(a + (b - a) * t)
        return np.array(out, np.float32)

    def _region_path(self, path, dashes, road, y0):
        if len(path) < 6:
            return None
        p = np.array(path, dtype=np.float32)
        kx = np.ones(5) / 5
        p[:, 0] = np.convolve(np.pad(p[:, 0], 2, mode="edge"), kx, mode="valid")
        p = self._snap_to_dashes(p, dashes, road, y0)
        k9 = np.ones(9) / 9
        p[:, 0] = np.convolve(np.pad(p[:, 0], 4, mode="edge"), k9, mode="valid")
        return p

    def _agree(self, region, dash_path):
        """Same line? Compare where both have rows (dash line taken while it goes up)."""
        d = dash_path
        keep = [0]
        for k in range(1, len(d)):
            if d[k, 1] < d[keep[-1], 1] - 0.3:
                keep.append(k)
        d = d[keep]
        if len(d) < 3:
            return False
        ys = d[:, 1]
        lo, hi = max(ys.min(), region[:, 1].min()), min(ys.max(), region[:, 1].max())
        if hi - lo < 0.5 * (ys.max() - ys.min()):
            return False
        yy = np.linspace(lo, hi, 12)
        xr = np.interp(yy, region[::-1, 1], region[::-1, 0])
        xd = np.interp(yy, ys[::-1], d[::-1, 0])
        tol = np.array([0.15 * (self._expected_width(y) or 20) + 2 for y in yy])
        return bool(np.mean(np.abs(xr - xd) < tol) > 0.8)

    def _splice(self, dash_path, region):
        """The dashes end before the road does: continue the line with the shape of the
        road area beyond the last dash (shifted to join it), so the car still sees far."""
        if region is None or len(dash_path) < 2:
            return dash_path
        end = dash_path[-1]
        d = dash_path[-1] - dash_path[max(0, len(dash_path) - 6)]
        if d[1] > -0.5 * abs(d[0]):                       # the dashes do not go up the image
            return dash_path
        above = region[region[:, 1] < end[1] - 1]
        if len(above) < 4:
            return dash_path
        x_at = float(np.interp(end[1], region[::-1, 1], region[::-1, 0]))
        ew = self._expected_width(end[1]) or 20
        if abs(x_at - end[0]) > 0.5 * ew:                    # a different road: do not join
            return dash_path
        ext = above.copy()
        ext[:, 0] += end[0] - x_at
        return np.vstack([dash_path, ext]).astype(np.float32)

    @staticmethod
    def _smooth(p, n=7):
        if len(p) < n:
            return p
        k = np.ones(n) / n
        q = p.copy()
        for c in (0, 1):
            q[:, c] = np.convolve(np.pad(p[:, c], n // 2, mode="edge"), k, mode="valid")
        q[0] = p[0]
        return q

    # ------------------------------------------------------------------
    def _edge_path(self, roi, y0, W, H, road_is_bright):
        """Middle line from the nearest SOLID side line: on the floor (metres), the middle line
        runs half a road width beside it, on the car's side. Works when the dashes cannot be
        linked (tight turns on the boards, blur), because the side lines are long and clear."""
        cfg = self.cfg
        from geometry import CameraGeometry
        cam = getattr(self, "_cam", None) or CameraGeometry()
        self._cam = cam
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.line_kernel, cfg.line_kernel))
        hat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT if road_is_bright else cv2.MORPH_TOPHAT, k)
        m = (hat > cfg.line_threshold).astype(np.uint8)
        n, lb, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        best = None
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < 25 or max(w, h) < cfg.edge_min_len * W:
                continue
            ys, xs = np.nonzero(lb == i)
            if len(xs) > 400:
                sel = np.linspace(0, len(xs) - 1, 400).astype(int)
                xs, ys = xs[sel], ys[sel]
            fw, rt = cam.to_ground_from(xs.astype(float), (ys + y0).astype(float), W, H)
            ok = np.isfinite(fw) & (fw > 0.02) & (fw < 0.9)
            if ok.sum() < 10:
                continue
            fw, rt = fw[ok], rt[ok]
            r = np.hypot(fw, rt)
            near = r < np.percentile(r, 25) + 0.02
            d_near = float(np.median(np.abs(rt[near])))
            if best is None or d_near < best[0]:
                best = (d_near, fw, rt, r)
        if best is None:
            return None
        _, fw, rt, r = best
        # the line as a polyline from near to far (bins of 2 cm of distance from the camera)
        bins = np.arange(r.min(), r.max() + 0.02, 0.02)
        pts = []
        for b0 in bins:
            sel = (r >= b0) & (r < b0 + 0.02)
            if sel.sum() >= 2:
                pts.append((float(np.mean(fw[sel])), float(np.mean(rt[sel]))))
        if len(pts) < 3:
            return None
        P = np.array(pts)
        d = np.gradient(P, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        nrm = np.stack([-d[:, 1], d[:, 0]], 1)                 # left normal (forward, right) frame
        # the car (origin) is on the road: offset toward the car's side of the nearest point
        side = 1.0 if np.dot(nrm[0], -P[0]) > 0 else -1.0
        half = 0.5 * (self.k or cfg.road_width_m)
        C = P + side * half * nrm
        C = C[C[:, 0] > 0.03]
        if len(C) < 2:
            return None
        u, v = cam.from_ground(C[:, 0], C[:, 1], W, H)
        path = np.stack([u, v], 1).astype(np.float32)
        ok = np.isfinite(path).all(1) & (path[:, 1] > y0) & (path[:, 1] < H + 40)
        path = path[ok]
        return path if len(path) >= 2 else None

    # ------------------------------------------------------------------
    def _detect_board(self, img, roi, y0, W, H, road_is_bright) -> LaneResult:
        """Track boards (black lines on one colour). Every black mark is measured ON THE FLOOR
        (metres, measured camera): a dash is short, a side line is long - near or far, on every
        board. The dashes in a row are the middle of the road. In a tight corner the dashes leave
        the picture, but a side line is still visible: then the middle is half a road beside it."""
        cfg = self.cfg
        from geometry import real_camera
        cam = getattr(self, "_cam", None) or real_camera()
        self._cam = cam
        res = LaneResult(False, "none", None, (W // 2, H // 2), y0 // 2, None, None, road_is_bright, extra={})
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cfg.board_kernel + 1, 2 * cfg.board_kernel + 1))
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        colourful = None
        if not road_is_bright:
            gray = 255 - gray                           # white lines on a black mat: look at the negative
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            colourful = (hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 90)     # curbs, grass, sand
        hat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
        m = (hat > cfg.board_contrast).astype(np.uint8)
        # is the board coloured (pink)? Seen from the picture itself, whatever was typed at the start
        redness = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)[:, :, 1]
        now_red = float(np.median(redness[redness.shape[0] // 3:]))
        if getattr(self, "_red", None) is None or self._chain_age == 0:
            self._red = now_red if getattr(self, "_red", None) is None else 0.9 * self._red + 0.1 * now_red
        coloured = self._red > 138
        if cfg.board_max_sat < 255 and not coloured:
            # the lines are BLACK: coloured marks (blue tape on paper seams, a red sign) are not
            sat = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1]
            m[sat > cfg.board_max_sat] = 0
        n, lb, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        dashes = []                                     # (forward, right, dir_f, dir_r, length)
        lines = []                                      # floor points of the long marks (side lines)
        self._firm = getattr(self, "_firm", 0)         # pictures in a row with a clear row of dashes
        ahead = self._middle_ahead()                    # the middle line of the last picture
        self._light = getattr(self, "_light", 0.0)     # brightness of the board
        solid_mask = np.zeros_like(m)                   # a row of dashes never crosses these
        self._solid_mask, self._solid_size = solid_mask, (W, H, y0)
        for i in range(1, n):
            if st[i, 4] < 10:
                continue
            # a line of the board is black and has the board on both sides. A gap between floor
            # tiles is only a little darker than the tiles
            bx, by, bw, bh = st[i, :4]
            x1, x2, y1, y2 = max(0, bx - 6), min(W, bx + bw + 6), max(0, by - 6), min(lb.shape[0], by + bh + 6)
            own = lb[y1:y2, x1:x2] == i
            ring = (cv2.dilate(own.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & (lb[y1:y2, x1:x2] == 0)
            if ring.sum() < 10:
                continue
            around = float(np.median(gray[y1:y2, x1:x2][ring]))
            core = float(np.percentile(gray[y1:y2, x1:x2][own], 15))
            if core > cfg.board_black * around and not coloured:
                continue
            if colourful is not None and float(colourful[y1:y2, x1:x2][ring].mean()) > 0.06:
                continue                                # a white piece of a red-white curb, or grass beside it
            if coloured and float(np.median(redness[y1:y2, x1:x2][ring])) < 134:
                continue                                # beside the pink board
            ys, xs = np.nonzero(own)
            ys, xs = ys + y1, xs + x1
            fw, rt = cam.to_ground_from(xs.astype(float), (ys + y0).astype(float), W, H)
            ok = np.isfinite(fw) & (fw > 0.02) & (fw < cfg.board_max_dist)
            if ok.sum() < 3:
                continue
            P = np.stack([fw[ok], rt[ok]], 1)
            c = P.mean(0)
            ev, evec = np.linalg.eigh(np.cov((P - c).T) + 1e-9 * np.eye(2))
            length, width = 4 * np.sqrt(max(ev[1], 0)), 4 * np.sqrt(max(ev[0], 0))
            if cfg.board_dash_max < length < 0.6 and ahead is not None and self._firm >= 3 \
                    and getattr(self, "_chain_age", 99) <= 1 \
                    and not self._known_side(P):
                # dashes painted so close that they touch look like one long line. It lies where the
                # middle was a moment ago (a side line is half a road away): cut it into dashes
                near = P[P[:, 0] < 0.6]
                if len(near) >= 8:
                    gap = np.sqrt(((near[::3, None] - ahead[None]) ** 2).sum(2)).min(1)
                    if float(np.median(gap)) < 0.025:
                        T = self._trace(P)
                        if T is not None:
                            if np.hypot(*T[0]) > np.hypot(*T[-1]):
                                T = T[::-1]
                            for q in range(0, len(T) - 3, 5):
                                e = T[min(q + 4, len(T) - 1)] - T[q]
                                L = float(np.hypot(*e))
                                if L > 0.03:
                                    c = T[q:q + 5].mean(0)
                                    dashes.append((float(c[0]), float(c[1]), float(e[0] / L), float(e[1] / L), 0.5 * L))
                            continue
            if length > cfg.board_dash_max or ok.mean() < 0.6:
                if length > cfg.board_side_min:
                    solid_mask[lb == i] = 1
                    lines.append(P[:: max(1, len(P) // 200)])
                continue
            if length < cfg.board_dash_min or width > cfg.board_dash_width:
                continue                                # noise, or a blob (a sign, a shoe)
            d = evec[:, 1]
            if d[0] < 0:
                d = -d                                  # point away from the car
            beside_mark = self._light_beside(gray, c, d, W, H, y0)
            if not coloured and beside_mark and self._light and min(beside_mark) < cfg.board_dark * self._light:
                continue                                # something dark next to it: a shoe, not a dash
            cut = st[i, 1] + st[i, 3] >= lb.shape[0] - 1
            if width > 0.6 * length or (cut and width > 0.35 * length):
                d = np.array([0.0, 0.0])                # as wide as long, or mostly out of the picture:
                                                        # direction unknown
            dashes.append((float(c[0]), float(c[1]), float(d[0]), float(d[1]), float(length)))
        # short pieces of a broken side line: in line with a neighbour and (almost) touching it
        # (dashes that lie where the middle was a moment ago are kept, also when they almost touch:
        # some boards have them painted that close)
        solid = set()
        on_middle = [ahead is not None and getattr(self, "_chain_age", 99) <= 3 and
                     float(np.hypot(ahead[:, 0] - d[0], ahead[:, 1] - d[1]).min()) < 0.03 for d in dashes]
        for i in range(len(dashes)):
            for j in range(i + 1, len(dashes)):
                fi, ri, dfi, dri, li = dashes[i]
                fj, rj, dfj, drj, lj = dashes[j]
                dist = float(np.hypot(fj - fi, rj - ri))
                if dist < 1e-6:
                    continue
                vx, vy = (fj - fi) / dist, (rj - ri) / dist
                if abs(vx * dfi + vy * dri) > 0.94 and abs(vx * dfj + vy * drj) > 0.94 \
                        and dist - (li + lj) / 2 < cfg.board_min_gap:
                    if not (on_middle[i] or on_middle[j]):
                        solid.update((i, j))
        dashes = [d for k_, d in enumerate(dashes) if k_ not in solid]
        res.extra["dashes_floor"], res.extra["lines_floor"] = dashes, lines
        self._label_lines(lines)
        beside = self._path_beside_line(lines)          # the middle, seen from a side line
        chain = self._link_floor_dashes(dashes)
        F = R = None
        last = getattr(self, "_middle", None)
        self._gone = 0 if last is None else getattr(self, "_gone", 0)
        if chain is not None and last is not None and len(last) >= 2 and self._gone < (2 if len(chain) >= 4 else 5):
            # the line cannot jump sideways from one picture to the next
            C = np.array([(f, r) for f, r, *_ in chain])[:3]
            ext = ahead
            gap = np.sqrt(((C[:, None] - ext[None]) ** 2).sum(2)).min(1)
            if float(np.median(gap)) > cfg.board_jump_side:
                chain = None
                self._gone += 1
            else:
                self._gone = 0
        if chain is not None:
            C = np.array([(f, r) for f, r, *_ in chain])
            if beside is not None and len(chain) < 3:
                # only a few dashes: they must agree with the side line, or they are something else
                gap = np.sqrt(((C[:3, None] - beside[None]) ** 2).sum(2)).min(1)
                if float(np.median(gap)) > cfg.board_agree and C[0, 0] < beside[:, 0].max() + 0.1:
                    chain = None
                    self.prev_chain = None
        if chain is not None:
            # continue from the car to the first dash along the first dash's direction
            f0, r0, df, dr, _ = chain[0]
            if len(C) >= 2:
                df, dr = C[1] - C[0]
            elif self._line_before() is not None:
                # one dash alone does not say which way the road goes: the line seen before does
                B = self._line_before()
                j = min(int(np.hypot(B[:, 0] - f0, B[:, 1] - r0).argmin()), len(B) - 2)
                wf, wr = B[j + 1] - B[j]
                if df * wf + dr * wr < 0 or (df == 0 and dr == 0):
                    df, dr = (-df, -dr) if df or dr else (wf, wr)
            nrm = np.hypot(df, dr)
            df, dr = (df / nrm, dr / nrm) if nrm > 0 else (1.0, 0.0)
            back = min(0.25, max(0.0, f0 - 0.04) / max(df, 0.3))
            C = np.vstack([(f0 - df * back, r0 - dr * back), C])
            if len(chain) == 1:
                C = np.vstack([C, C[-1] + 0.03 * np.array([df, dr])])
            if len(chain) < 3 and self._line_before() is not None:
                # the rest is out of the picture (tight corner), but it was seen a moment ago
                B = self._line_before()
                j = int(np.hypot(*(B - C[-1]).T).argmin())
                rest = B[j + 1:] + (C[-1] - B[j])
                if float(np.hypot(*(C[-1] - B[j]))) < 0.05 and len(rest) >= 2:
                    C = np.vstack([C, rest[1::2]])
            seg = np.r_[0, np.cumsum(np.hypot(*np.diff(C, axis=0).T))]
            t = np.arange(0, seg[-1] + 1e-6, 0.01)      # a point every cm
            F, R = np.interp(t, seg, C[:, 0]), np.interp(t, seg, C[:, 1])
            self.prev_chain, res.source = chain, "dashes"
            if len(chain) >= 3:
                self._full, self._full_age = np.stack([F, R], 1), 0
            self._firm = min(6, self._firm + 1) if len(chain) >= 3 else max(0, self._firm - 1)
            if len(chain) >= 3:                         # how bright the board is, from its own dashes
                now = [x for f_, r_, df_, dr_, _ in chain[:4] for x in self._light_beside(
                    gray, np.array([f_, r_]), np.array([df_, dr_]), W, H, y0)]
                if now:
                    level = float(np.median(now))
                    self._light = level if not self._light else 0.9 * self._light + 0.1 * level
        elif beside is not None:
            F, R, res.source = beside[:, 0], beside[:, 1], "side line"
            self._firm = 0
        if F is None:
            self._middle = None if getattr(self, "_chain_age", 99) > cfg.board_memory else getattr(self, "_middle", None)
            before = self._line_before()
            res.extra["remembered"] = self._middle if before is None else before      # moved along with the car (odometry)
            return res
        self._middle = np.stack([F, R], 1)
        if res.source == "dashes" and len(chain) >= 3:
            self._label_lines(lines, self._middle)
        u, v = cam.from_ground(np.maximum(F, 0.03), R, *res.work_size)
        path = np.stack([u, v], 1).astype(np.float32)
        path = path[np.isfinite(path).all(1)]
        if len(path) < 2:
            res.source = "none"
            return res
        res.path, res.found = path, True
        res.extra["path_floor"] = self._middle
        self.prev_path, self.missed = path, 0
        return res

    def _known_side(self, P) -> bool:
        """Is this long mark a side line that was already known in the last pictures?"""
        for Q, _ in getattr(self, "_sides", []):
            d = np.sqrt(((P[::5, None] - Q[None, ::3]) ** 2).sum(2)).min(1)
            if np.mean(d < 0.03) > 0.4 and (d < 0.03).sum() >= 4:
                return True
        return False

    def _light_beside(self, gray, c, d, W, H, y0) -> list[float]:
        """Brightness of the floor 2.7 cm to the left and right of a dash (inside the picture)."""
        out = []
        if not (d[0] or d[1]):
            return out
        for e in (-0.05, 0.05):
            u, v = self._cam.from_ground(np.array([max(c[0] - e * d[1], 0.03)]), np.array([c[1] + e * d[0]]), W, H)
            u, v = int(u[0]), int(v[0] - y0)
            if 2 <= u < W - 2 and 2 <= v < gray.shape[0] - 2:
                out.append(float(np.median(gray[v - 2:v + 3, u - 2:u + 3])))
        return out

    def moved(self, move) -> None:
        """The car moved since the last picture (2x3 matrix from odometry.py): move the remembered
        lines the same way. Without this a fast turn looks like a line that jumped sideways."""
        if move is None:
            return
        def go(P):
            return P @ move[:, :2].T + move[:, 2]
        if getattr(self, "_middle", None) is not None:
            self._middle = go(self._middle)
        if getattr(self, "_full", None) is not None:
            self._full, self._full_age = go(self._full), self._full_age + 1
        self._sides = [(go(P), off) for P, off in getattr(self, "_sides", [])]
        chain = getattr(self, "prev_chain", None)
        if chain:
            C = go(np.array([d[:2] for d in chain], float))
            self.prev_chain = [(float(c[0]), float(c[1]), *d[2:]) for c, d in zip(C, chain)]

    def _line_before(self):
        """The last line with at least three dashes, if it was seen less than half a second ago
        (moved along with the car)."""
        full = getattr(self, "_full", None)
        return full if full is not None and self._full_age <= 12 else None

    def _middle_ahead(self):
        """The middle line of the last picture, continued straight on for 40 cm."""
        last = getattr(self, "_middle", None)
        if last is None or len(last) < 2:
            return None
        way = last[-1] - last[max(0, len(last) - 5)]
        way = way / max(1e-6, float(np.hypot(*way)))
        return np.vstack([last, last[-1] + np.arange(0.02, 0.4, 0.02)[:, None] * way])

    def _label_lines(self, lines, middle=None) -> None:
        """Remember which side line is the LEFT one and which is the RIGHT one.
        With the middle known: from its place beside the middle. Without: the same line as in the
        last picture (it moves only a little from picture to picture)."""
        cfg = self.cfg
        if middle is not None:
            g = np.gradient(middle, axis=0)
            g /= np.maximum(1e-6, np.hypot(g[:, 0], g[:, 1]))[:, None]
            known = []
            for P in lines:
                d = np.sqrt(((P[:, None] - middle[None]) ** 2).sum(2))
                j = d.argmin(1)
                near = (d[np.arange(len(P)), j] < 1.7 * cfg.board_half_width) & (j > 0) & (j < len(middle) - 1)
                if near.sum() < 8:
                    continue
                v = P[near] - middle[j[near]]
                side = v[:, 1] * g[j[near], 0] - v[:, 0] * g[j[near], 1]          # + = right of the middle
                off = float(np.median(side))
                if float(np.percentile(np.abs(side - off), 80)) > 0.035:
                    continue                            # not parallel to the middle: another line
                if 0.6 * cfg.board_half_width < abs(off) < 1.5 * cfg.board_half_width:
                    # the real distance is remembered too: not every board has the same road width
                    known.append((P, off))
            if known:
                self._sides = known
            return
        old, new = getattr(self, "_sides", []), []
        for P in lines:
            for Q, off in old:
                d = np.sqrt(((P[::3, None] - Q[None, ::3]) ** 2).sum(2)).min(1)
                if np.mean(d < 0.045) > 0.4 and (d < 0.045).sum() >= 4:
                    new.append((P, off))
                    break
        self._sides = new
        if not new and getattr(self, "_middle", None) is not None and getattr(self, "_chain_age", 99) <= 3:
            # no side line known: the place of the middle a moment ago tells which one this is
            self._label_lines(lines, self._middle)

    def _path_beside_line(self, lines):
        """The middle of the road from the best known side line: the same curve, moved half a
        road towards the inside. None if no known side line is visible."""
        cfg = self.cfg
        best = None
        last = getattr(self, "_middle", None)
        for P, off in getattr(self, "_sides", []):
            T = self._trace(P)
            if T is None:
                continue
            g = np.gradient(T, axis=0)
            g /= np.maximum(1e-6, np.hypot(g[:, 0], g[:, 1]))[:, None]
            # which way along the line? The way the road went in the last picture
            if last is None or len(last) < 3:
                continue
            gl = np.gradient(last, axis=0)
            gl /= np.maximum(1e-6, np.hypot(gl[:, 0], gl[:, 1]))[:, None]
            def fit(T, g):
                M = T - off * np.stack([-g[:, 1], g[:, 0]], 1)
                d = np.sqrt(((M[:, None] - last[None]) ** 2).sum(2))
                j = d.argmin(1)
                d = d[np.arange(len(M)), j]
                near = d <= np.sort(d)[min(len(d) - 1, 7)]
                return M, float(np.median(d[near])) - 0.05 * float(np.mean((g[near] * gl[j[near]]).sum(1)))
            (M, c1), (M2, c2) = fit(T, g), fit(T[::-1], -g[::-1])
            if c2 < c1:
                M, c1 = M2, c2
            if c1 > 0.03:
                continue                                # does not continue the road we were on
            # the car and the road are on the same side of a side line
            j = int(np.hypot(M[:, 0], M[:, 1]).argmin())
            way = np.linspace(0.0, 1.0, 20)[:, None] * M[j]
            if np.sqrt(((way[:, None] - T[None]) ** 2).sum(2)).min() < 0.02:
                continue
            keep = np.r_[True, np.hypot(*np.diff(M, axis=0).T) > 0.004]
            M = M[keep]
            if len(M) >= 5 and (best is None or len(M) > len(best)):
                best = M
        return best

    @staticmethod
    def _trace(P, step: float = 0.02):
        """Points of a line (a cloud) -> ordered points along it, from one end to the other."""
        c = P[np.hypot(P[:, 0], P[:, 1]).argmin()]
        halves = []
        for sign in (1, -1):
            p, out = c.copy(), []
            Q = P[np.hypot(*(P - c).T) < 0.05]
            if len(Q) < 3:
                return None
            d = np.linalg.eigh(np.cov((Q - Q.mean(0)).T) + 1e-12 * np.eye(2))[1][:, 1] * sign
            for _ in range(60):
                v = P - p
                r = np.hypot(v[:, 0], v[:, 1])
                ahead = (r > 0.5 * step) & (r < 2.5 * step) & (v @ d > 0.6 * r)
                if ahead.sum() < 2:
                    break
                q = P[ahead].mean(0)
                w = q - p
                L = np.hypot(*w)
                if L < 1e-4:
                    break
                d = 0.5 * d + 0.5 * w / L
                d /= np.hypot(*d)
                p = q
                out.append(q)
            halves.append(out)
        T = np.array(halves[1][::-1] + [c] + halves[0])
        if len(T) < 5:
            return None
        pad = np.vstack([T[:1], T[:1], T, T[-1:], T[-1:]])       # light smoothing
        return sum(pad[i:len(pad) - 4 + i] for i in range(5)) / 5

    def _link_floor_dashes(self, dashes):
        """Find the row of dashes that belongs to the car's road.

        Every dash near the car is tried as the first one, with every dash ahead of it as the
        second one, and each pair is continued as far as it goes. The best row wins: many dashes,
        close to where the line was, few bends. (The direction of a single dash is NOT trusted:
        a dash that is half out of the picture seems to point sideways.)"""
        cfg = self.cfg
        prev = getattr(self, "prev_chain", None)
        age = getattr(self, "_chain_age", 99)              # pictures since a row was last seen
        self._chain_age = age + 1
        if not dashes:
            return None
        fresh = prev is not None and age < cfg.board_memory
        ref_r = prev[0][1] if fresh else 0.0
        side = cfg.board_start_side if fresh else 2 * cfg.board_start_side
        reach = cfg.board_start_dist if fresh else 1.25 * cfg.board_start_dist
        near = [i for i, d in enumerate(dashes)
                if d[0] < reach and abs(d[1] - ref_r) < side]
        near.sort(key=lambda i: dashes[i][0] + 2.0 * abs(dashes[i][1] - ref_r))
        way = None                                         # direction of the line in the last picture
        if fresh and age <= 3 and len(prev) >= 2:
            way = np.subtract(prev[1][:2], prev[0][:2])
            way = way / max(1e-6, float(np.hypot(*way)))
        rows = []
        for i in near[:3]:
            f0, r0 = dashes[i][:2]
            for j in range(len(dashes)):
                if j == i or not self._can_link(dashes[i], dashes[j]):
                    continue
                dist = float(np.hypot(dashes[j][0] - f0, dashes[j][1] - r0))
                turn = 0.0
                if way is not None:
                    # the line had a direction a moment ago: go on the same way
                    c = ((dashes[j][0] - f0) * way[0] + (dashes[j][1] - r0) * way[1]) / dist
                    if c < 0.3:
                        continue
                    turn = float(np.arccos(min(1.0, c)))
                elif np.hypot(*dashes[j][:2]) < np.hypot(f0, r0) + 0.3 * dist:
                    continue                               # must lead away from the car
                chain = self._grow_chain(dashes, i, j)
                C = np.array([d[:2] for d in chain])
                h = np.unwrap(np.arctan2(*np.diff(C, axis=0).T[::-1]))
                bend = float(np.abs(np.diff(h)).sum()) if len(h) > 1 else 0.0
                cost = (10 * dist + 15 * (f0 + 2 * abs(r0 - ref_r)) + 0.7 * bend + 0.7 * turn
                        - min(len(chain), 4))
                rows.append((cost, len(rows), chain))
        best = min(rows)[2] if rows else None
        if best is None and near and dashes[near[0]][2] + abs(dashes[near[0]][3]) > 0:
            best = [dashes[near[0]]]                       # one dash alone
        if best is not None:
            self._chain_age = 0
        return best

    def _can_link(self, a, b) -> bool:
        """Can dash b be the next one after dash a? Close enough, both dashes lie along the way
        from a to b (a piece of a side line does not), and no solid line in between."""
        cfg = self.cfg
        dx, dy = b[0] - a[0], b[1] - a[1]
        dist = float(np.hypot(dx, dy))
        if not 0.015 < dist <= cfg.board_link_max:
            return False
        for d, sign in ((a, 1), (b, 0)):
            if d[2] == d[3] == 0.0:
                continue
            c = (dx * d[2] + dy * d[3]) / dist
            if abs(c) < np.cos(np.radians(50)):
                return False
        return not self._link_crosses(a, b)

    def _link_crosses(self, a, b) -> bool:
        """True if the way from dash a to dash b crosses a solid line."""
        mask = getattr(self, "_solid_mask", None)
        if mask is None:
            return False
        W, H, y0 = self._solid_size
        t = np.linspace(0.0, 1.0, 25)
        u, v = self._cam.from_ground(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), W, H)
        x = np.clip(np.round(u), 0, W - 1).astype(int)
        y = np.clip(np.round(v) - y0, 0, mask.shape[0] - 1).astype(int)
        return bool(mask[y, x].any())

    def _grow_chain(self, dashes, i0, i1):
        """Continue the row i0 -> i1: again and again the nearest dash ahead within a cone."""
        cfg = self.cfg
        chain, used = [dashes[i0], dashes[i1]], {i0, i1}
        dirf, dirr = dashes[i1][0] - dashes[i0][0], dashes[i1][1] - dashes[i0][1]
        nn = np.hypot(dirf, dirr)
        dirf, dirr = dirf / nn, dirr / nn
        cmax, c_sharp = np.cos(np.radians(cfg.board_turn_deg)), np.cos(np.radians(75.0))
        turning = 0.0                                           # how the row bent so far (+ = right)
        while len(chain) < 25:
            cf, cr = chain[-1][0], chain[-1][1]
            best = None
            for j, (f, r, *_rest) in enumerate(dashes):
                if j in used:
                    continue
                dx, dy = f - cf, r - cr
                dist = float(np.hypot(dx, dy))
                if dist < 0.015 or dist > cfg.board_link_max:
                    continue
                c = (dx * dirf + dy * dirr) / dist
                side = float(np.arcsin(np.clip((dirf * dy - dirr * dx) / dist, -1, 1)))
                if len(chain) >= 3 and abs(turning) > 0.25 and turning * side < 0 and abs(side) > 0.45:
                    continue                                    # a road does not zigzag: something else
                if c < cmax:
                    # in a sharp corner the line bends a lot from dash to dash. That is fine if both
                    # dashes point along the way, and the last dash already turns to the same side
                    a = chain[-1]
                    along = min(abs(dx * a[2] + dy * a[3]), abs(dx * dashes[j][2] + dy * dashes[j][3])) / dist
                    turned = (dirf * a[3] - dirr * a[2]) * np.sign(dirf * a[2] + dirr * a[3])
                    bend = (dirf * dy - dirr * dx) / dist
                    if c < c_sharp or along < 0.8 or turned * np.sign(bend) < 0.12:
                        continue
                if dashes[j][4] < 0.3 * max(q[4] for q in chain):
                    continue                                    # a crumb: dashes of one line are alike
                if (best is None or dist < best[0]) and self._can_link(chain[-1], dashes[j]):
                    best = (dist, j, dx / dist, dy / dist)
            if best is None:
                break
            _, j, vx, vy = best
            turning = 0.5 * turning + float(np.arcsin(np.clip(dirf * vy - dirr * vx, -1, 1)))
            dirf, dirr = 0.5 * dirf + 0.5 * vx, 0.5 * dirr + 0.5 * vy
            nn = np.hypot(dirf, dirr) or 1.0
            dirf, dirr = dirf / nn, dirr / nn
            chain.append(dashes[j])
            used.add(j)
        return chain

    # ------------------------------------------------------------------
    def detect(self, frame_bgr: np.ndarray) -> LaneResult:
        cfg = self.cfg
        H0, W0 = frame_bgr.shape[:2]
        W = cfg.work_width
        H = int(round(H0 * W / W0))
        img = cv2.resize(frame_bgr, (W, H), interpolation=cv2.INTER_AREA)
        y0 = int(H * cfg.roi_top)
        if self._g is None or len(self._g) != H:
            self._make_g(W, H)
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
        # Polarity: are the painted lines darker than the road (paper, pink board) or brighter
        # (mat)? Measured from the thin marks themselves, not from the road brightness alone,
        # because a coloured board (pink) can be fairly dark and still have black lines.
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.line_kernel, cfg.line_kernel))
        dark = float(np.sum(np.clip(cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kk).astype(np.int16) - 25, 0, None)))
        bright = float(np.sum(np.clip(cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kk).astype(np.int16) - 25, 0, None)))
        vote = 0.0 if dark + bright < 1 else (dark - bright) / (dark + bright)
        if road_lab[0] > 170:
            vote = max(vote, 0.5)                  # a very bright road always has dark lines
        elif road_lab[0] < 70:
            vote = min(vote, -0.5)                 # a very dark road always has bright lines
        self.polarity = vote if self.polarity is None else 0.85 * self.polarity + 0.15 * vote
        road_is_bright = self.polarity > 0

        if cfg.board_mode:
            # twice the work size: the small gaps between long dashes must stay visible
            big = cv2.resize(frame_bgr, (2 * W, 2 * H), interpolation=cv2.INTER_AREA)
            r_board = self._detect_board(big, cv2.GaussianBlur(big[2 * y0:], (5, 5), 0), 2 * y0,
                                         2 * W, 2 * H, road_is_bright)
            if r_board.source in ("dashes", "side line"):
                if cfg.board_jump > 0 and getattr(self, "_board_prev", None) is not None \
                        and getattr(self, "_board_lost", 0) == 0:
                    W_, H_ = r_board.work_size
                    cam = self._cam
                    _, r_new = cam.to_ground_from(r_board.path[:1, 0], r_board.path[:1, 1], W_, H_)
                    _, r_old = cam.to_ground_from(self._board_prev[:1, 0], self._board_prev[:1, 1], W_, H_)
                    jumped = np.isfinite(r_new[0]) and np.isfinite(r_old[0]) and abs(r_new[0] - r_old[0]) > cfg.board_jump
                    self._board_jumps = getattr(self, "_board_jumps", 0) + 1 if jumped else 0
                    if jumped and self._board_jumps < cfg.board_jump_frames:
                        r_board.path, r_board.source = self._board_prev, "memory"
                        return r_board              # sudden sideways jump: keep the last line for now
                self._board_prev, self._board_lost = r_board.path, 0
                return r_board                      # the dashed line was found: follow it
            if not cfg.board_fallback:
                # no dashes (tight turn, line out of view): never jump to a solid line or a
                # sign - keep the last dashed line for a moment, then report "lost"
                self._board_lost = getattr(self, "_board_lost", 0) + 1
                prev = getattr(self, "_board_prev", None)
                if prev is not None and self._board_lost <= cfg.board_memory:
                    r_board.path, r_board.found, r_board.source = prev, True, "memory"
                return r_board
            # otherwise (tight turn, line out of view): the usual road-area method below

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
        if road_chroma > cfg.coloured_road:
            # A coloured road (pink board): anything of another colour is not road, also when it
            # is LESS colourful (the grey floor around the board).
            dC = np.abs(lab[..., 1] - rl[1]) + np.abs(lab[..., 2] - rl[2])
        else:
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
        # A mark that road surrounds on the left, right and below (does not touch those image
        # borders) and is much narrower than the road at its row is a middle-line dash, even
        # when it is big because it is close to the camera.
        for i in range(1, n):
            if small[i]:
                continue
            l_, t_, w_, h_ = stats[i, :4]
            if l_ <= 0 or l_ + w_ >= W - 1 or t_ + h_ >= rh - 1 or h_ > 0.7 * rh:
                continue
            ew = self._expected_width(float(t_ + h_ + y0))
            if ew and w_ < cfg.enclosed_dash_w * ew:
                small[i] = True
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
        cand = self._find_dashes(roi, lab, road_is_bright, y0, road_lab)
        prev_x = float(self.prev_path[0, 0]) if self.prev_path is not None else None
        chain = self._chain_dashes(cand, rh, W, prev_x, barrier)
        res.extra["chain"] = chain
        dash_path = None
        if chain is not None and (len(chain) >= cfg.min_chain or chain[0][1] > 0.6 * rh):
            dash_path = self._smooth(self._chain_path(chain, rh, y0, W))
            region = self._region_path(path, dashes, road, y0)
            if region is not None and self._agree(region, dash_path):
                # both methods see the same line: the road area reaches farther and is smoother
                p, src = region, "road+dashes"
            else:
                p, src = self._splice(dash_path, region), "dashes"
            res.path, res.found, res.source = p, True, src
            self.prev_path, self.missed = p, 0
            return res
        if cfg.use_edge_lines:
            ep = self._edge_path(roi, y0, W, H, road_is_bright)
            if ep is not None:
                res.path, res.found, res.source = ep, True, "edge"
                self.prev_path, self.missed = ep, 0
                return res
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
