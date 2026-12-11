"""
Label the TRUE middle line on frames of the real FPV videos (ground truth for the benchmark).

Step 1 - pick frames from the videos (spread evenly over each video):
    python src/label_frames.py extract videos/ --per-video 20

Step 2 - label them (you can stop any time and continue later):
    python src/label_frames.py label

    In the window, click points ON THE DASHED MIDDLE LINE of the road, from the bottom of the
    image upward (4-6 clicks are enough; follow the curve in turns).

    ENTER / SPACE  save this frame and go to the next one
    Z              undo the last click
    N              no road / can't tell (e.g. car turned over) -> marked as "no road"
    B              back to the previous frame
    Q              quit (everything labeled so far is saved)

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

LABEL_DIR = "labels"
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
def label() -> None:
    data = load_labels()
    frames = data["frames"]
    if not frames:
        raise SystemExit("No frames yet. Run:  python src/label_frames.py extract videos/")
    # start at the first frame that is not labeled yet
    i = next((k for k, f in enumerate(frames) if f["points"] is None), len(frames) - 1)
    clicks: list = []
    scale = 1.0
    win = "Label the middle line (ENTER next, Z undo, N no road, B back, Q quit)"
    cv2.namedWindow(win)

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append([round(x / scale, 1), round(y / scale, 1)])

    cv2.setMouseCallback(win, on_mouse)

    def load(k):
        nonlocal scale
        img = cv2.imread(frames[k]["image"])
        scale = DISPLAY_W / img.shape[1]
        clicks.clear()
        if frames[k]["points"]:
            clicks.extend(frames[k]["points"])
        return cv2.resize(img, (DISPLAY_W, int(img.shape[0] * scale)))

    img = load(i)
    while True:
        vis = img.copy()
        pts = [(int(x * scale), int(y * scale)) for x, y in clicks]
        if len(pts) > 1:
            cv2.polylines(vis, [np.array(pts, np.int32)], False, (0, 255, 255), 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(vis, p, 5, (0, 0, 255), -1, cv2.LINE_AA)
        done = sum(f["points"] is not None for f in frames)
        status = "no road" if frames[i]["points"] == [] else ""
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
            frames[i]["points"] = [list(p) for p in clicks] if clicks else frames[i]["points"]
            save_labels(data)
            if i < len(frames) - 1:
                i += 1
                img = load(i)
            else:
                print("All frames labeled. Now run:  python src/eval_real.py")
        elif key == ord("z") and clicks:
            clicks.pop()
        elif key == ord("n"):                         # no road visible
            frames[i]["points"] = []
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
    sub.add_parser("label", help="label the frames")
    args = ap.parse_args()
    if args.cmd == "extract":
        extract(args.video_dir, args.per_video, args.skip_start)
    else:
        label()


if __name__ == "__main__":
    main()
