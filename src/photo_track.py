"""
Make a simulator track from a photo of a real track board.

    python3 src/photo_track.py photo.jpg --name pink4
    python3 src/photo_track.py photo.jpg --name white1 --board 70 100 --road-cm 11.4

What it does:
  1. finds the board in the photo (pink, or white on a grey floor) and its 4 corners
  2. straightens the photo to a top-down view (perspective transform)
  3. finds the two solid side lines (the two longest dark curves on the board)
  4. the middle line = the points at equal distance from both side lines
  5. scales everything to the simulator: the simulator's road is 0.22 m wide, because its
     camera (0.06 m high) was calibrated with the real videos; a real road of about 11-12 cm
     with the real, lower camera looks the same. So the board is scaled by 0.22 / road width.
  6. saves tracks/<name>.json + tracks/<name>.png (with some floor around the board)

Take the photo from straight above, the whole board in the picture.
Check the result: tracks/<name>_check.jpg shows the side lines and the middle line found.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRACKS = os.path.join(ROOT, "tracks")
SIM_ROAD = 0.22          # m, the simulator's road width (see docs/simulation.md, calibration)
PX = 1000                # straightened board width in pixels


def find_board(img):
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (9, 9), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128
    pink = (a > 12).astype(np.uint8)
    white = ((L > 200) & (np.abs(a) + np.abs(b) < 14)).astype(np.uint8)
    kind, m = ("pink", pink) if pink.mean() > white.mean() else ("white", white)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        raise SystemExit("No board found in the photo.")
    i = 1 + int(np.argmax(st[1:, 4]))
    cs, _ = cv2.findContours((lb == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    peri = cv2.arcLength(hull, True)
    ap = None
    for eps in np.linspace(0.005, 0.1, 80):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            break
    if ap is None or len(ap) != 4:
        raise SystemExit("Could not find the 4 corners of the board.")
    p = ap.reshape(-1, 2).astype(np.float32)
    s, d = p.sum(1), p[:, 0] - p[:, 1]
    corners = np.array([p[np.argmin(s)], p[np.argmax(d)], p[np.argmax(s)], p[np.argmin(d)]], np.float32)
    return kind, corners


def straighten(img, corners, board_wh):
    W = PX
    H = int(round(PX * board_wh[1] / board_wh[0]))
    M = cv2.getPerspectiveTransform(corners, np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC)


def _try_lines(board, thr, opening, dil):
    """One attempt: side lines with these settings. Returns (centre, width, spread, lines) or None."""
    H, W = board.shape[:2]
    g = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    m = (bh > thr).astype(np.uint8)
    if opening:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((opening, opening), np.uint8))   # drop pencil marks
    m[:8], m[-8:], m[:, :8], m[:, -8:] = 0, 0, 0, 0
    m = cv2.dilate(m, np.ones((dil, dil), np.uint8))                                    # close small gaps
    n, lb, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 3:
        return None
    order = 1 + np.argsort(-(st[1:, 2] * st[1:, 3]))
    outer, inner = order[0], order[1]

    def fill(i):
        cs, _ = cv2.findContours((lb == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        f = np.zeros((H, W), np.uint8)
        cv2.drawContours(f, [max(cs, key=cv2.contourArea)], -1, 1, -1)
        return f

    A, B = fill(outer), fill(inner)
    if B.sum() < 0.05 * A.sum() or (B & (1 - A)).sum() > 0.01 * B.sum():
        return None                                   # inner line not a loop inside the outer one
    lo, li = (lb == outer).astype(np.uint8), (lb == inner).astype(np.uint8)
    d_in = cv2.distanceTransform(1 - li, cv2.DIST_L2, 5)
    d_out = cv2.distanceTransform(1 - lo, cv2.DIST_L2, 5)
    road = (A > 0) & (B == 0)
    R = ((B > 0) | (road & (d_in < d_out))).astype(np.uint8)
    cs, _ = cv2.findContours(R, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float)
    ci = c.astype(int)
    w = d_in[ci[:, 1], ci[:, 0]] + d_out[ci[:, 1], ci[:, 0]]
    spread = float(np.percentile(w, 90) - np.percentile(w, 10)) / max(float(np.median(w)), 1)
    return c, float(np.median(w)) + dil, spread, lo, li


def middle_line(board):
    """Middle line (closed, ordered, pixels) and the line-to-line road width (pixels).
    Several detection settings are tried (faint lines, pencil marks, small gaps); the one
    whose road width is the most constant along the track wins."""
    best = None
    for thr in (35, 25, 45):
        for opening in (0, 4):
            for dil in (7, 13):
                r = _try_lines(board, thr, opening, dil)
                if r is not None and (best is None or r[2] < best[2]):
                    best = r
    if best is None:
        raise SystemExit("Could not find the two side lines.")
    c, width, spread, lo, li = best
    if spread > 0.35:
        print(f"WARNING: the road width varies a lot ({spread:.0%}); check the _check.jpg picture")
    # even spacing (about 4 px), then smoothing along the loop
    cc = np.vstack([c, c[:1]])
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(cc, axis=0).T))]
    t = np.arange(0, seg[-1], 4.0)
    c = np.stack([np.interp(t, seg, cc[:, 0]), np.interp(t, seg, cc[:, 1])], 1)
    k = 9
    pad = np.vstack([c[-k:], c, c[:k]])
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    c = np.stack([np.convolve(pad[:, j], ker, mode="same")[k:-k] for j in (0, 1)], 1)
    return c, width, lo, li


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo")
    ap.add_argument("--name", required=True)
    ap.add_argument("--board", type=float, nargs=2, default=None, metavar=("W_CM", "H_CM"),
                    help="board size in cm (default: 70 x 100, turned to match the photo)")
    ap.add_argument("--road-cm", type=float, default=None,
                    help="real road width, line centre to line centre (default: from the board size)")
    args = ap.parse_args()

    img = cv2.imread(args.photo)
    if img is None:
        raise SystemExit(f"Cannot read {args.photo}")
    kind, corners = find_board(img)
    w_px = (np.linalg.norm(corners[1] - corners[0]) + np.linalg.norm(corners[2] - corners[3])) / 2
    h_px = (np.linalg.norm(corners[3] - corners[0]) + np.linalg.norm(corners[2] - corners[1])) / 2
    board = args.board or ((70.0, 100.0) if h_px >= w_px else (100.0, 70.0))
    flat = straighten(img, corners, board)
    line, width_px, lo, li = middle_line(flat)
    cm_per_px = board[0] / PX
    road_cm = args.road_cm or width_px * cm_per_px
    scale = SIM_ROAD / (road_cm / 100)                    # simulator metres per real metre
    mpp = (board[0] / 100) * scale / PX                   # simulator metres per board pixel

    # floor around the board (the camera sees beyond the board's edge)
    floor = np.median(np.concatenate([img[:40].reshape(-1, 3), img[:, :30].reshape(-1, 3)]), 0)
    margin = int(round(0.25 / mpp))
    big = cv2.copyMakeBorder(flat, margin, margin, margin, margin, cv2.BORDER_CONSTANT,
                             value=[int(v) for v in floor])
    pts = (line + margin) * mpp
    area = [round(big.shape[1] * mpp, 3), round(big.shape[0] * mpp, 3)]

    os.makedirs(TRACKS, exist_ok=True)
    cv2.imwrite(os.path.join(TRACKS, args.name + ".png"), big)
    desc = {"name": f"{args.name} (photo)", "image": args.name + ".png", "area": area,
            "road_width": SIM_ROAD, "style": "pink" if kind == "pink" else "paper",
            "note": (f"Made by photo_track.py from {os.path.basename(args.photo)}. Real board "
                     f"{board[0]:.0f} x {board[1]:.0f} cm, real road {road_cm:.1f} cm; the simulator "
                     f"uses scale {scale:.2f} so that its road is {SIM_ROAD} m (camera calibration)."),
            "points": [[round(float(x), 4), round(float(y), 4)] for x, y in pts[::2]]}
    json.dump(desc, open(os.path.join(TRACKS, args.name + ".json"), "w"), indent=1)

    check = flat.copy()
    check[lo > 0], check[li > 0] = (0, 0, 255), (255, 0, 0)
    cv2.polylines(check, [line.astype(np.int32)], True, (0, 180, 0), 4)
    cv2.imwrite(os.path.join(TRACKS, args.name + "_check.jpg"), cv2.resize(check, None, fx=0.5, fy=0.5))
    length = float(np.sum(np.hypot(*np.diff(np.vstack([line, line[:1]]), axis=0).T))) * cm_per_px
    print(f"{args.name}: {kind} board {board[0]:.0f}x{board[1]:.0f} cm, road {road_cm:.1f} cm, "
          f"middle line {length:.0f} cm long (real); simulator scale {scale:.2f}")
    print(f"Saved tracks/{args.name}.json, .png and _check.jpg")


if __name__ == "__main__":
    main()
