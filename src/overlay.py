"""Draw the middle line (yellow) and the Wheel / Speed commands on a frame."""

from __future__ import annotations

import cv2
import numpy as np

from lane_detection import LaneResult

YELLOW = (0, 230, 255)
GREEN = (80, 255, 80)
RED = (60, 60, 255)
GREY = (170, 170, 170)
CYAN = (255, 255, 0)


def draw_overlay(
    frame: np.ndarray,
    lane: LaneResult,
    wheel: float,
    speed: float,
    info: dict | None = None,
    debug: bool = False,
) -> np.ndarray:
    out = frame.copy()
    H0, W0 = out.shape[:2]
    W, H = lane.work_size
    s = W0 / W  # work -> original scale
    t = max(1, int(round(W0 / 424)))  # thickness scales with resolution
    y0 = int(round(lane.roi_y0 * s))

    if debug and lane.road_mask is not None:
        size = (W0, H0 - y0)
        road = cv2.resize(lane.road_mask, size, interpolation=cv2.INTER_NEAREST)
        bar = cv2.resize(lane.nonroad, size, interpolation=cv2.INTER_NEAREST)
        roi = out[y0:]
        tint = roi.copy()
        tint[road > 0] = (0, 160, 0)
        tint[bar > 0] = (200, 0, 200)
        cv2.addWeighted(tint, 0.35, roi, 0.65, 0, dst=roi)
        cv2.line(out, (0, y0), (W0, y0), GREY, 1)

    # ---- middle line ----
    if lane.path is not None:
        pts = (lane.path * s).astype(np.int32)
        color = GREY if lane.source == "memory" else YELLOW
        cv2.polylines(out, [pts], False, (0, 0, 0), 4 * t + 3, cv2.LINE_AA)
        cv2.polylines(out, [pts], False, color, 4 * t, cv2.LINE_AA)
        if info and "target" in info:
            tx, ty = info["target"]
            cv2.circle(out, (int(tx * s), int(ty * s)), 6 * t, CYAN, 2 * t, cv2.LINE_AA)

    # ---- steering arrow from bottom centre ----
    base = (W0 // 2, H0 - 3 * t)
    ang = np.deg2rad((wheel - 50) / 50 * 45)  # 0..100% -> -45..+45 deg
    L = H0 * 0.13
    tip = (int(base[0] + L * np.sin(ang)), int(base[1] - L * np.cos(ang)))
    cv2.arrowedLine(out, base, tip, (0, 0, 0), 5 * t, cv2.LINE_AA, tipLength=0.3)
    cv2.arrowedLine(out, base, tip, GREEN, 3 * t, cv2.LINE_AA, tipLength=0.3)

    # ---- text ----
    fs = 0.75 * W0 / 848
    x0, ty0 = int(W0 * 0.72), int(H0 * 0.12)
    lines = [(f"Wheel: {wheel:.0f}%", GREEN), (f"Speed: {speed:.0f}%", GREEN)]
    if lane.source in ("none", "memory"):
        lines.append(("LINE LOST" if lane.source == "none" else "(memory)", RED))
    for i, (txt, col) in enumerate(lines):
        y = int(ty0 + i * 34 * fs / 0.75)
        cv2.putText(
            out,
            txt,
            (x0, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            fs,
            (0, 0, 0),
            4 * t + 1,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            txt,
            (x0, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            fs,
            col,
            max(1, t + 1) // 1,
            cv2.LINE_AA,
        )
    return out
