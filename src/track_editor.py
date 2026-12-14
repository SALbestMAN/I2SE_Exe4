"""
Track editor: draw your own track with the mouse.

    python src/track_editor.py --name my_track
    python src/track_editor.py --name my_track --area 5 3.5     # bigger floor (metres)
    python src/track_editor.py --load my_track                  # edit a saved track

Mouse:
    left click        add a point (the road goes through the points, in order)
    left drag         move a point
    right click       delete the nearest point

Keys:
    S  save to tracks/<name>.json        T  preview paper / mat
    Z  undo last point                   C  clear all
    Q  quit

The first point (bigger, with an arrow) is the start line; the car drives toward
the second point. The bottom bar says if the track is drivable; if not, it says why.

Then race on it:
    python src/run_sim.py --track my_track
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys

import cv2
import numpy as np

from sim import track_library
from sim.track import Track, TrackConfig

PX_PER_M = 200
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Editor:
    def __init__(self, name: str, area=(4.0, 3.0), points=None):
        self.name = name
        self.area = tuple(area)
        self.points: list[tuple[float, float]] = list(points or [])
        self.style = "paper"
        self.drag = None
        self.message = ""
        self.track = None
        self.rebuild()

    # ---- coordinates ---------------------------------------------------------
    def to_px(self, x, y):
        return int(round(x * PX_PER_M)), int(round(y * PX_PER_M))

    def to_m(self, u, v):
        return round(u / PX_PER_M, 3), round(v / PX_PER_M, 3)

    def nearest(self, u, v, max_px=15):
        best, best_d = None, max_px
        for i, (x, y) in enumerate(self.points):
            px, py = self.to_px(x, y)
            d = ((px - u) ** 2 + (py - v) ** 2) ** 0.5
            if d < best_d:
                best, best_d = i, d
        return best

    # ---- editing -------------------------------------------------------------
    def add(self, u, v):
        self.points.append(self.to_m(u, v))
        self.rebuild()

    def move(self, i, u, v):
        self.points[i] = self.to_m(u, v)
        self.rebuild()

    def delete(self, i):
        if i is not None:
            self.points.pop(i)
            self.rebuild()

    def rebuild(self):
        self.track = None
        if len(self.points) < 4:
            return
        cfg = TrackConfig(
            name=self.name, style=self.style, area=self.area, mpp=1.0 / PX_PER_M
        )
        with contextlib.redirect_stdout(
            io.StringIO()
        ):  # problems are shown in the window
            self.track = Track(cfg, points=self.points)

    def save(self) -> str:
        desc = {"points": [list(p) for p in self.points]}
        if self.area != (4.0, 3.0):
            desc["area"] = list(self.area)
        return track_library.save(desc, self.name)

    # ---- drawing -------------------------------------------------------------
    def render(self) -> np.ndarray:
        W, H = int(self.area[0] * PX_PER_M), int(self.area[1] * PX_PER_M)
        if self.track is not None:
            img = cv2.resize(self.track.map, (W, H), interpolation=cv2.INTER_AREA)
        else:
            img = np.full((H, W, 3), (70, 95, 125), np.uint8)
            m = int(0.15 * PX_PER_M)
            cv2.rectangle(img, (m, m), (W - m, H - m), (236, 238, 240), -1)
        # grid every 0.5 m
        for gx in np.arange(0, self.area[0] + 1e-6, 0.5):
            cv2.line(
                img,
                (int(gx * PX_PER_M), 0),
                (int(gx * PX_PER_M), H),
                (200, 200, 200),
                1,
            )
            cv2.putText(
                img,
                f"{gx:g}",
                (int(gx * PX_PER_M) + 2, 12),
                FONT,
                0.35,
                (120, 120, 120),
                1,
                cv2.LINE_AA,
            )
        for gy in np.arange(0, self.area[1] + 1e-6, 0.5):
            cv2.line(
                img,
                (0, int(gy * PX_PER_M)),
                (W, int(gy * PX_PER_M)),
                (200, 200, 200),
                1,
            )
            cv2.putText(
                img,
                f"{gy:g}",
                (2, int(gy * PX_PER_M) - 2),
                FONT,
                0.35,
                (120, 120, 120),
                1,
                cv2.LINE_AA,
            )
        # control points
        pts = [self.to_px(x, y) for x, y in self.points]
        if len(pts) > 1:
            cv2.polylines(
                img,
                [np.array(pts, np.int32)],
                len(pts) >= 4,
                (255, 160, 0),
                1,
                cv2.LINE_AA,
            )
        for i, p in enumerate(pts):
            cv2.circle(
                img,
                p,
                9 if i == 0 else 6,
                (0, 0, 220) if i == 0 else (255, 120, 0),
                -1,
                cv2.LINE_AA,
            )
            cv2.putText(
                img,
                str(i + 1),
                (p[0] + 8, p[1] - 8),
                FONT,
                0.45,
                (60, 60, 60),
                1,
                cv2.LINE_AA,
            )
        if len(pts) >= 2:
            a, b = np.array(pts[0], float), np.array(pts[1], float)
            d = (b - a) / max(1e-6, np.linalg.norm(b - a))
            cv2.arrowedLine(
                img,
                pts[0],
                tuple((a + d * 45).astype(int)),
                (0, 0, 220),
                3,
                cv2.LINE_AA,
                tipLength=0.35,
            )

        # status bar
        bar = np.full((70, W, 3), (32, 30, 28), np.uint8)
        if self.track is None:
            status, col = f"Click at least 4 points ({len(self.points)} so far).", (
                200,
                200,
                200,
            )
        elif self.track.problems:
            status, col = "NOT DRIVABLE: " + self.track.problems[0], (80, 80, 255)
        else:
            status = (
                f"OK - drivable.  Length {self.track.length:.1f} m,  "
                f"tightest turn radius {self.track.min_radius:.2f} m"
            )
            col = (120, 230, 120)
        cv2.putText(bar, status[:110], (10, 25), FONT, 0.5, col, 1, cv2.LINE_AA)
        help_txt = f"[{self.name}]  S save  Z undo  C clear  T paper/mat  Q quit   {self.message}"
        cv2.putText(bar, help_txt, (10, 55), FONT, 0.5, (120, 220, 255), 1, cv2.LINE_AA)
        return np.vstack([img, bar])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--name", default="my_track", help="file name in tracks/ (without .json)"
    )
    ap.add_argument(
        "--area",
        type=float,
        nargs=2,
        default=(4.0, 3.0),
        metavar=("W", "H"),
        help="floor size in metres",
    )
    ap.add_argument(
        "--load", default=None, help="edit an existing track (points-based)"
    )
    args = ap.parse_args()

    points, area, name = None, tuple(args.area), args.name
    if args.load:
        desc, name = track_library.load(args.load)
        if "points" not in desc:
            sys.exit(
                "This track is made with a DRIVE program. Edit its JSON file instead."
            )
        points = [tuple(p) for p in desc["points"]]
        area = tuple(desc.get("area", area))

    ed = Editor(name, area, points)
    win = "Track editor"
    cv2.namedWindow(win)

    def on_mouse(event, u, v, flags, _):
        if v >= int(ed.area[1] * PX_PER_M):
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            i = ed.nearest(u, v)
            if i is None:
                ed.add(u, v)
            else:
                ed.drag = i
        elif event == cv2.EVENT_MOUSEMOVE and ed.drag is not None:
            ed.move(ed.drag, u, v)
        elif event == cv2.EVENT_LBUTTONUP:
            ed.drag = None
        elif event == cv2.EVENT_RBUTTONDOWN:
            ed.delete(ed.nearest(u, v, max_px=30))

    cv2.setMouseCallback(win, on_mouse)
    while True:
        cv2.imshow(win, ed.render())
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("s"):
            if ed.track is None or ed.track.problems:
                ed.message = "Fix the track before saving."
            else:
                path = ed.save()
                ed.message = f"Saved {os.path.relpath(path)}"
                print(
                    f"Saved {path}\nRace on it:  python src/run_sim.py --track {ed.name}"
                )
        elif key == ord("z") and ed.points:
            ed.points.pop()
            ed.rebuild()
        elif key == ord("c"):
            ed.points.clear()
            ed.rebuild()
        elif key == ord("t"):
            ed.style = "mat" if ed.style == "paper" else "paper"
            ed.rebuild()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
