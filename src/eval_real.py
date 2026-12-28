"""
Benchmark on REAL videos: compare our detected middle line with the hand-labeled one.

    python src/eval_real.py                 # uses labels/labels.json (see label_frames.py)
    python src/eval_real.py --save-images   # also save pictures of the worst frames

For every labeled frame, the detector first runs on the 15 frames before it (as it would
while driving), then on the labeled frame. We measure:

  * found rate      - frames with a visible road where we found it
  * false found     - frames marked "no road" where we still claimed a road
  * error (px)      - horizontal distance between our line and the labeled line, averaged over
                      the rows where both exist, in pixels of an 848-pixel-wide image
  * error (cm)      - the same distance converted to centimetres on the floor (camera geometry)
  * good frames     - frames with error under 3 cm

Results are printed and saved to labels/eval_results.md.
"""

from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

from geometry import CameraGeometry, full_frame
from lane_detection import LaneDetector

LABELS_FILE = os.path.join("labels", "labels.json")
WARMUP = 15
GOOD_CM = 3.0


def track_type(frame) -> str:
    h = frame.shape[0]
    road = cv2.cvtColor(frame[int(h * 0.75):], cv2.COLOR_BGR2GRAY)
    return "paper" if np.median(road) > 120 else "mat"


def detect_with_context(video, frame_idx):
    cap = cv2.VideoCapture(video)
    start = max(0, frame_idx - WARMUP)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    det = LaneDetector()
    res, frame = None, None
    for _ in range(start, frame_idx + 1):
        ok, frame = cap.read()
        frame = full_frame(frame)
        if not ok:
            break
        res = det.detect(frame)
    cap.release()
    return res, frame


def compare(res, label_pts, frame_shape, cam: CameraGeometry):
    """Mean horizontal distance (reference px and cm on the floor) between our line and the label."""
    H0, W0 = frame_shape[:2]
    W, H = res.work_size
    ours = res.path * (W0 / W)                       # to original pixels
    def upward_part(pts):
        """Keep the line from the bottom while it keeps going up the image (a part that turns
        sideways cannot be compared row by row)."""
        pts = pts[np.argmax(pts[:, 1]):] if pts[0, 1] < pts[-1, 1] else pts
        if pts[0, 1] < pts[-1, 1]:
            pts = pts[::-1]
        keep = [pts[0]]
        for q in pts[1:]:
            if q[1] < keep[-1][1] - 0.5:
                keep.append(q)
            else:
                break
        return np.array(keep)

    lab = upward_part(np.array(label_pts, float))
    ours = upward_part(ours)
    if len(lab) < 2 or len(ours) < 2:
        return None
    lab = lab[np.argsort(lab[:, 1])]
    oy = ours[:, 1]
    order = np.argsort(oy)
    ys = np.linspace(max(lab[:, 1].min(), oy.min()), min(lab[:, 1].max(), oy.max()), 20)
    if len(ys) == 0 or ys[0] >= ys[-1]:
        return None
    x_lab = np.interp(ys, lab[:, 1], lab[:, 0])
    x_our = np.interp(ys, oy[order], ours[order, 0])
    ref = cam.width / W0                             # to 848-wide reference pixels
    err_px = float(np.mean(np.abs(x_lab - x_our)) * ref)
    _, r_lab = cam.to_ground(x_lab * ref, ys * cam.height / H0)
    _, r_our = cam.to_ground(x_our * ref, ys * cam.height / H0)
    ok = np.isfinite(r_lab) & np.isfinite(r_our)
    err_cm = float(np.mean(np.abs(r_lab[ok] - r_our[ok])) * 100) if ok.any() else float("nan")
    return err_px, err_cm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=LABELS_FILE)
    ap.add_argument("--save-images", action="store_true")
    ap.add_argument("--held-out", default="2026110811251900,5,8",
                    help="videos NOT used while tuning the detector (comma separated names); "
                         "their row is the honest test result")
    args = ap.parse_args()

    with open(args.labels) as f:
        frames = [fr for fr in json.load(f)["frames"] if fr["points"] is not None]
    if not frames:
        raise SystemExit("No labeled frames. Run:  python src/label_frames.py label")

    missing = sorted({fr["video"] for fr in frames if not os.path.exists(fr["video"])})
    if missing:                                      # never replace the saved results with an empty table
        raise SystemExit("These videos are needed, but they are too large for the repository:\n  "
                         + "\n  ".join(missing)
                         + "\nThe results of the last run are in labels/eval_results.md.")

    cam = CameraGeometry()
    rows = []
    for fr in frames:
        res, frame = detect_with_context(fr["video"], fr["frame"])
        if frame is None:
            continue
        kind = track_type(frame)
        found = res is not None and res.path is not None
        has_road = len(fr["points"]) >= 2
        row = dict(image=fr["image"], video=os.path.splitext(os.path.basename(fr["video"]))[0], kind=kind, has_road=has_road, found=found, err_px=None, err_cm=None,
                   source=fr.get("source", "hand"))
        if has_road and found:
            c = compare(res, fr["points"], frame.shape, cam)
            if c:
                row["err_px"], row["err_cm"] = c
        rows.append(row)
        if args.save_images and has_road:
            vis = frame.copy()
            lab = np.array(fr["points"], np.int32)
            cv2.polylines(vis, [lab], False, (0, 255, 0), 3, cv2.LINE_AA)
            if found:
                W, H = res.work_size
                ours = (res.path * (frame.shape[1] / W)).astype(np.int32)
                cv2.polylines(vis, [ours], False, (0, 230, 255), 3, cv2.LINE_AA)
            row["vis"] = vis

    lines = ["# Real-Video Benchmark", "",
             "Green = labeled middle line, yellow = detected. Error = mean horizontal distance.", "",
             "| Track | Frames | Found rate | False found | Error (px, median) | Error (cm, median) | "
             f"Error (cm, 90%) | Good frames (< {GOOD_CM:.0f} cm) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    held = set(v for v in args.held_out.split(",") if v)
    groups = [("paper", lambda r: r["kind"] == "paper"), ("mat", lambda r: r["kind"] == "mat"),
              ("all", lambda r: True)]
    if held:
        groups += [("held-out videos", lambda r: r["video"] in held),
                   ("tuning videos", lambda r: r["video"] not in held)]
    for kind, keep in groups:
        sel = [r for r in rows if keep(r)]
        if not sel:
            continue
        road = [r for r in sel if r["has_road"]]
        noroad = [r for r in sel if not r["has_road"]]
        found = [r for r in road if r["found"]]
        errs = np.array([r["err_cm"] for r in road if r["err_cm"] is not None and np.isfinite(r["err_cm"])])
        epx = np.array([r["err_px"] for r in road if r["err_px"] is not None])
        good = int(np.sum(errs < GOOD_CM))
        lines.append(
            f"| {kind} | {len(sel)} | {100 * len(found) / max(1, len(road)):.0f}% | "
            f"{100 * sum(r['found'] for r in noroad) / max(1, len(noroad)):.0f}% ({len(noroad)} no-road) | "
            f"{np.median(epx) if len(epx) else float('nan'):.1f} | "
            f"{np.median(errs) if len(errs) else float('nan'):.2f} | "
            f"{np.percentile(errs, 90) if len(errs) else float('nan'):.2f} | "
            f"{100 * good / max(1, len(road)):.0f}% |")
    # honesty: how many labels were the detector's own suggestion accepted without change
    by_src = {}
    for r in rows:
        if r["has_road"]:
            by_src[r["source"]] = by_src.get(r["source"], 0) + 1
    lines += ["", "Label origin (frames with a road): " + ", ".join(f"{k}: {v}" for k, v in sorted(by_src.items())),
              "Frames where the detector's suggestion was accepted unchanged measure ~0 error by construction;",
              "the 'hand' and 'suggestion edited' frames are the real test."]
    hand = [r for r in rows if r["has_road"] and r["source"] != "suggestion accepted"]
    herr = np.array([r["err_cm"] for r in hand if r["err_cm"] is not None and np.isfinite(r["err_cm"])])
    if len(herr):
        lines.append(f"Error on hand / edited frames only: median {np.median(herr):.2f} cm, "
                     f"90% {np.percentile(herr, 90):.2f} cm, found {100 * sum(r['found'] for r in hand) / len(hand):.0f}% "
                     f"({len(hand)} frames)")
    if held:
        lines.append(f"Held-out videos: {', '.join(sorted(held))}")
    report = "\n".join(lines)
    print(report)
    os.makedirs("labels", exist_ok=True)
    with open(os.path.join("labels", "eval_results.md"), "w") as f:
        f.write(report + "\n")

    if args.save_images:
        out = os.path.join("labels", "worst")
        os.makedirs(out, exist_ok=True)
        scored = sorted([r for r in rows if "vis" in r], key=lambda r: -(r["err_cm"] if r["err_cm"] is not None else 99))
        for r in scored[:12]:
            e = "lost" if r["err_cm"] is None else f"{r['err_cm']:.1f}cm"
            cv2.imwrite(os.path.join(out, f"{e}_{os.path.basename(r['image'])}"), r["vis"])
        print(f"Worst frames saved in {out}/")


if __name__ == "__main__":
    main()
