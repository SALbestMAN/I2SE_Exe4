"""
Label the TRUE middle line on frames of the real FPV videos (ground truth for the benchmark).

Step 1 - pick frames from the videos (spread evenly over each video):
    python src/label_frames.py extract videos/ --per-video 20

Step 2 (optional, saves a lot of time) - let the detector suggest a line on every frame:
    python src/label_frames.py prelabel

Step 3 - check / label them (you can stop any time and continue later):
    python src/label_frames.py label

    If there is a suggestion (cyan), CHECK it: is it on the dashed middle line of the road the
    car is on, from the bottom of the image upward?
      correct          -> ENTER
      a point is wrong -> drag it to the right place (or click to add a point, right-click to delete one)
      all wrong        -> C to clear, then click the points yourself
    Without a suggestion, click points on the dashed middle line from the bottom up (4-8 clicks).
    A new point is put where it fits along the line, so you can add points in any order.

    ENTER / SPACE  save this frame and go to the next one
    drag           move a point
    right-click    delete a point
    Z              undo the last click
    C              clear all points
    N              no road / can't tell (car off the track, turned over, too blurred) -> "no road"
    B              back to the previous frame
    Q              quit (everything done so far is saved)

Every saved frame records whether the suggestion was accepted unchanged or edited by hand,
so the benchmark can report it honestly.

The labels are saved in labels/labels.json (pixel coordinates of the original frame).
Then measure our detection against them:
    python src/eval_real.py
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import cv2
import numpy as np

from geometry import full_frame

LABEL_DIR = os.environ.get("LABEL_DIR", "labels")   # e.g. LABEL_DIR=labels_pink for another set
FRAMES_DIR = os.path.join(LABEL_DIR, "frames")
LABELS_FILE = os.path.join(LABEL_DIR, "labels.json")
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv")
DISPLAY_W = 1100


def load_labels() -> dict:
    if os.path.exists(LABELS_FILE):
        with open(LABELS_FILE) as f:
            return json.load(f)
    return {"frames": []}


def save_labels(data: dict) -> None:
    os.makedirs(LABEL_DIR, exist_ok=True)
    tmp = LABELS_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, LABELS_FILE)


# ----------------------------------------------------------------------------
def extract(video_dir: str, per_video: int, skip_start: float) -> None:
    videos = sorted(p for p in glob.glob(os.path.join(video_dir, "*")) if p.lower().endswith(VIDEO_EXT))
    if not videos:
        raise SystemExit(f"No videos found in {video_dir}")
    os.makedirs(FRAMES_DIR, exist_ok=True)
    data = load_labels()
    known = {f["image"] for f in data["frames"]}
    added = 0
    for path in videos:
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n <= 0:
            continue
        first = int(n * skip_start)
        idxs = np.linspace(first, n - 1, per_video).astype(int)
        name = os.path.splitext(os.path.basename(path))[0]
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            frame = full_frame(frame)
            if not ok:
                continue
            img = os.path.join(FRAMES_DIR, f"{name}_{i:05d}.jpg")
            if img in known:
                continue
            cv2.imwrite(img, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            data["frames"].append({"image": img, "video": path, "frame": int(i), "points": None})
            added += 1
        cap.release()
        print(f"{name}: {per_video} frames")
    save_labels(data)
    print(f"Added {added} frames -> {LABELS_FILE}. Now run:  python src/label_frames.py label")


# ----------------------------------------------------------------------------
def _board_config():
    """The same detector the car uses (board mode + trained settings; LABEL_TRACK=white adds the
    colour filter for white paper)."""
    from dataclasses import replace
    from lane_detection import DetectorConfig
    cfg = DetectorConfig(road_width_m=0.22, road_width_tol=1.2, dash_max_elong=6.5, dash_min_elong=1.4,
                         board_mode=True)
    trained = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "training", "pink_detection_params.json")
    if os.path.exists(trained):
        cfg = replace(cfg, **{k: v for k, v in json.load(open(trained)).items() if hasattr(cfg, k)})
    if os.environ.get("LABEL_TRACK") == "white":
        cfg = replace(cfg, board_max_sat=60)
    return cfg


def prelabel(n_points: int = 6) -> None:
    """Run the detector on every frame that is not labeled yet and store its line as a suggestion."""
    from lane_detection import LaneDetector
    data = load_labels()
    todo = [f for f in data["frames"] if f["points"] is None]
    for k, fr in enumerate(todo):
        cap = cv2.VideoCapture(fr["video"])
        start = max(0, fr["frame"] - 15)                 # let the detector "drive" up to the frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        det, res, frame = LaneDetector(_board_config()), None, None
        for _ in range(start, fr["frame"] + 1):
            ok, frame = cap.read()
            frame = full_frame(frame)
            if not ok:
                break
            res = det.detect(frame)
        cap.release()
        fr["suggest"] = None
        if res is not None and res.found and frame is not None:
            W, _ = res.work_size
            p = res.path * (frame.shape[1] / W)
            idx = np.linspace(0, len(p) - 1, n_points).astype(int)
            fr["suggest"] = [[round(float(x), 1), round(float(y), 1)] for x, y in p[idx]]
        if (k + 1) % 20 == 0:
            print(f"{k + 1}/{len(todo)}")
    save_labels(data)
    print(f"Suggestions for {sum(f.get('suggest') is not None for f in todo)}/{len(todo)} frames. "
          "Now run:  python src/label_frames.py label")


# ----------------------------------------------------------------------------
def insert_point(pts: list, p: list) -> None:
    """Add a point where it fits best along the line (where it makes the line the least longer),
    so the order of the points never jumps, even when the line turns sideways."""
    if len(pts) < 2:
        pts.append(p)
        return
    d = lambda a, b: ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
    best_i, best_cost = len(pts), d(pts[-1], p)            # after the last point
    if d(p, pts[0]) < best_cost:                             # before the first point
        best_i, best_cost = 0, d(p, pts[0])
    for i in range(len(pts) - 1):                            # between two points
        cost = d(pts[i], p) + d(p, pts[i + 1]) - d(pts[i], pts[i + 1])
        if cost < best_cost:
            best_i, best_cost = i + 1, cost
    pts.insert(best_i, p)


# ----------------------------------------------------------------------------
def label() -> None:
    data = load_labels()
    frames = data["frames"]
    if not frames:
        raise SystemExit("No frames yet. Run:  python src/label_frames.py extract videos/")
    # start at the first frame that is not labeled yet
    i = next((k for k, f in enumerate(frames) if f["points"] is None), len(frames) - 1)
    clicks: list = []
    state = {"scale": 1.0, "drag": None, "edited": False, "from_suggest": False}
    win = "Label the middle line (ENTER ok, drag move, right-click delete, C clear, N no road, B back, Q quit)"
    cv2.namedWindow(win)

    def nearest(x, y, max_px=14):
        best, best_d = None, max_px
        for k, (px, py) in enumerate(clicks):
            d = ((px * state["scale"] - x) ** 2 + (py * state["scale"] - y) ** 2) ** 0.5
            if d < best_d:
                best, best_d = k, d
        return best

    def on_mouse(event, x, y, flags, _):
        sc = state["scale"]
        if event == cv2.EVENT_LBUTTONDOWN:
            k = nearest(x, y)
            if k is not None:
                state["drag"] = k                     # grab an existing point
            else:
                insert_point(clicks, [round(x / sc, 1), round(y / sc, 1)])
                state["edited"] = True
        elif event == cv2.EVENT_MOUSEMOVE and state["drag"] is not None:
            clicks[state["drag"]] = [round(x / sc, 1), round(y / sc, 1)]
            state["edited"] = True
        elif event == cv2.EVENT_LBUTTONUP and state["drag"] is not None:
            state["drag"] = None
        elif event == cv2.EVENT_RBUTTONDOWN:
            k = nearest(x, y, max_px=25)
            if k is not None:
                clicks.pop(k)
                state["edited"] = True

    cv2.setMouseCallback(win, on_mouse)

    def load(k):
        img = cv2.imread(frames[k]["image"])
        state["scale"] = DISPLAY_W / img.shape[1]
        state["drag"], state["edited"], state["from_suggest"] = None, False, False
        clicks.clear()
        if frames[k]["points"]:
            clicks.extend([list(p) for p in frames[k]["points"]])
        elif frames[k]["points"] is None and frames[k].get("suggest"):
            clicks.extend([list(p) for p in frames[k]["suggest"]])
            state["from_suggest"] = True
        return cv2.resize(img, (DISPLAY_W, int(img.shape[0] * state["scale"])))

    img = load(i)
    while True:
        vis = img.copy()
        sc = state["scale"]
        pts = [(int(x * sc), int(y * sc)) for x, y in clicks]
        suggestion = state["from_suggest"] and not state["edited"]
        line_col = (255, 255, 0) if suggestion else (0, 255, 255)   # cyan = suggestion, yellow = yours
        if len(pts) > 1:
            cv2.polylines(vis, [np.array(pts, np.int32)], False, line_col, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(vis, p, 6, (0, 0, 255), -1, cv2.LINE_AA)
        done = sum(f["points"] is not None for f in frames)
        status = "no road" if frames[i]["points"] == [] else ("SUGGESTION - check it" if suggestion else "")
        txt = f"{i + 1}/{len(frames)}   labeled {done}   {os.path.basename(frames[i]['image'])}   {status}"
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(vis, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(win, vis)

        key = cv2.waitKey(30) & 0xFF
        if 65 <= key <= 90:
            key += 32
        if key in (13, 10, 32):                       # ENTER / SPACE: save and next
            if len(clicks) == 1:
                continue                              # one point is not a line
            if clicks:
                frames[i]["points"] = [list(p) for p in clicks]
                frames[i]["source"] = "suggestion accepted" if (state["from_suggest"] and not state["edited"]) \
                    else ("suggestion edited" if state["from_suggest"] else "hand")
            save_labels(data)
            if i < len(frames) - 1:
                i += 1
                img = load(i)
            else:
                print("All frames labeled. Now run:  python src/eval_real.py")
        elif key == ord("z") and clicks:
            clicks.pop()
            state["edited"] = True
        elif key == ord("c"):
            clicks.clear()
            state["edited"] = True
        elif key == ord("n"):                         # no road visible
            frames[i]["points"] = []
            frames[i]["source"] = "hand"
            save_labels(data)
            if i < len(frames) - 1:
                i += 1
                img = load(i)
        elif key == ord("b") and i > 0:
            i -= 1
            img = load(i)
        elif key in (ord("q"), 27):
            break
    save_labels(data)
    cv2.destroyAllWindows()
    done = sum(f["points"] is not None for f in frames)
    print(f"Saved. {done}/{len(frames)} frames labeled.")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="pick frames from the videos")
    e.add_argument("video_dir")
    e.add_argument("--per-video", type=int, default=20)
    e.add_argument("--skip-start", type=float, default=0.05, help="skip this fraction at the start")
    sub.add_parser("prelabel", help="let the detector suggest a line on every unlabeled frame")
    sub.add_parser("label", help="label / check the frames")
    args = ap.parse_args()
    if args.cmd == "extract":
        extract(args.video_dir, args.per_video, args.skip_start)
    elif args.cmd == "prelabel":
        prelabel()
    else:
        label()


if __name__ == "__main__":
    main()
