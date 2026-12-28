"""
Run the full pipeline on a recorded FPV video (or a live stream).

    python src/run_video.py videos/7.mp4
    python src/run_video.py videos/7.mp4 --show          # live window
    python src/run_video.py videos/7.mp4 --debug         # also draw the line mask

Outputs (in recordings/<video name>/):
    original.mp4  the input video (same frame rate)
    overlay.mp4   the video with the yellow middle line + Wheel / Speed
    commands.csv  time, frame, wheel, speed   (one row per original frame)
"""

from __future__ import annotations

import argparse
import csv
import os
import time

import cv2

from controller import Controller, ControllerConfig
from geometry import full_frame
from lane_detection import LaneDetector
from overlay import draw_overlay


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="path to a video file (or an rtsp:// URL)")
    ap.add_argument("--out", default="recordings", help="output folder")
    ap.add_argument("--show", action="store_true", help="show a live window")
    ap.add_argument("--debug", action="store_true", help="draw the line mask and dashes")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps > 120 or fps < 1:      # some phone videos report nonsense
        fps = 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    name = os.path.splitext(os.path.basename(args.video))[0]
    out_dir = os.path.join(args.out, name)
    os.makedirs(out_dir, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(os.path.join(out_dir, "overlay.mp4"), fourcc, fps, (W, H))
    original = cv2.VideoWriter(os.path.join(out_dir, "original.mp4"), fourcc, fps, (W, H))
    csv_file = open(os.path.join(out_dir, "commands.csv"), "w", newline="")
    log = csv.writer(csv_file)
    log.writerow(["time", "frame", "wheel", "speed"])

    detector = LaneDetector()
    # A recorded video is not driven by our commands, so there is nothing to compensate:
    # no delay prediction here (latency 0). The commands show what we WOULD send.
    controller = Controller(ControllerConfig(latency_s=0.0))
    frame_i, t_proc = 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        picture = frame
        frame = full_frame(picture)          # our own recordings are half pictures
        top = frame.shape[0] - picture.shape[0]
        t0 = time.perf_counter()
        lane = detector.detect(frame)
        wheel, speed, info = controller.update(lane)
        t_proc += time.perf_counter() - t0

        log.writerow([f"{frame_i / fps:.3f}", frame_i, f"{wheel:.1f}", f"{speed:.1f}"])
        vis = draw_overlay(frame, lane, wheel, speed, info, debug=args.debug, crop_top=top)
        writer.write(vis)
        original.write(picture)
        if args.show:
            cv2.imshow("overlay (q to quit)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        frame_i += 1

    cap.release()
    writer.release()
    original.release()
    csv_file.close()
    cv2.destroyAllWindows()
    if frame_i:
        print(f"{frame_i} frames, processing {1000 * t_proc / frame_i:.1f} ms/frame "
              f"({frame_i / t_proc:.0f} FPS possible)  ->  {out_dir}")


if __name__ == "__main__":
    main()
