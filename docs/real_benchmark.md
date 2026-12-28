# Real-Video Benchmark (Lane Detection)

## Purpose

The simulator shows how the full system drives, but it cannot show how well the lane detector
reads real camera images: real blur, lighting, and the markings around the track.
This benchmark measures the detector directly on frames taken from the recorded RC car videos.
We compare it with a middle line labeled by hand.

## Dataset

| Item | Value |
|---|---|
| Source videos | 8 recorded races (3 on the classroom mat, 5 on the white paper track) |
| Frames | 195 (about 25 per video, evenly spaced) |
| Frames with a visible middle line | 168 |
| Frames marked "no road" | 27 (car off the track, or the line runs sideways across the view) |
| Labeling | Every frame was checked by hand. 20 were drawn from scratch; 148 started from the detector's suggestion and were corrected. No suggestion was accepted without review. |

Each label is the dashed middle line of the road the car is on, from the bottom of the image up
to where the line turns sideways or leaves the view.

**Held-out videos.** Three videos (`2026110811251900`, `5`, `8`) were not looked at while
improving the detector. Their result is the honest estimate for an unknown track.

## Metrics

| Metric | Meaning |
|---|---|
| Found rate | Frames with a road where the detector returned a line |
| False found | "No road" frames where the detector still returned a line |
| Error (cm) | Mean sideways distance between the detected line and the label, measured on the floor using the camera model (`geometry.py`) |
| Good frames | Frames with an error below 3 cm (a quarter of a lane) |

## Results

| Detector | Frames | Error (cm, median) | Error (cm, 90%) | Good frames |
|---|---:|---:|---:|---:|
| Before: road area only, all videos | 168 | 2.77 | 11.33 | 54% |
| **After: dashed line first, all videos** | 168 | **1.27** | **7.63** | **80%** |
| Before: held-out videos only | 64 | 2.80 | — | 52% |
| **After: held-out videos only** | 64 | **1.33** | 8.46 | **73%** |

Later fixes found with simulator labels (`training.md`) raised this to **83%** on all
frames and **80%** on the held-out videos (median error 1.06 cm).

**Final program (28 December).** After that, the detection was changed many times for our own boards. The same
benchmark now gives **79%** on all frames and **72%** on the held-out videos (median error 1.18 cm and
1.13 cm). It is a little weaker on these older videos. The full table is in `labels/eval_results.md`.

By track type (after the first change):

| Track | Error (cm, median) | Good frames |
|---|---:|---:|
| White paper | 1.13 | 86% (before: 62%) |
| Dark mat | 1.84 | 68% (before: 40%) |

The held-out result is close to the result on the videos used for tuning (73% vs 84%).
So the improvement is real and does not come from fitting the labeled frames.

![Before and after](images/real_benchmark_examples.png)

## What the Benchmark Showed

The first version found the road as a drivable area and took its middle. The worst frames showed
three problems:

1. **White paper outside the track looks like the road.** On the paper track, the area outside
   the black edge line is also white, so the detector often followed the wrong side of the edge.
2. **The mat has many roads next to each other.** The drivable area leaked into a neighbouring
   road or across a junction.
3. **The detector never reports "no road".** It returned a line in all 27 "no road" frames.

## Changes Made

The dashed middle line is the clearest feature in both track types, and it is never confused with
paper outside the track or with another road's edge. The detector now works in this order:

1. **Find dash candidates.** These are thin marks that contrast with the road, are elongated and
   not colourful, and are not too long for their distance from the camera.
2. **Remove solid lines.** Pieces of one solid line (in line with each other and almost touching)
   are discarded.
3. **Link dashes into a line.** The next dash must lie along the direction of the current one,
   within a few dash lengths, must not be larger (perspective), and no solid line may lie between them.
4. **Choose the line.** It must start near the car and be closest to the line in the previous frame.
   A mark with road on both sides counts more than one next to grass, a kerb or the floor.
5. **Combine with the road area.** If the road area agrees with the dashed line, the road area is
   used, because it reaches farther and is smoother. If they disagree, the dashed line is used,
   continued beyond the last dash with the shape of the road area. With no dashed line, the road
   area is used alone, as before.

Processing time grew from about 3 ms to about 4.5 ms per frame, well inside the 40 ms frame interval.

## Simulator Regression Check

Every change was also run on the simulator with the `--real` preset (60 s per track), to make sure
the driving did not get worse:

| Track | Laps before | Laps after | Off-road before | Off-road after |
|---|---:|---:|---:|---:|
| Oval, paper | 7 | 7 | 0 | 0 |
| Kidney, paper | 7 | 7 | 0 | 0 |
| Kidney, mat | 7 | 7 | 0 | 0 |
| Chicane, mat | 7 | 6 | 14 | 12 |
| Serpentine, paper | 3 | 3 | 0 | 0 |
| Class mat (photo) | 2 | 2 | 18 | 14 |

## Limitations

- **"No road" is still not detected.** Most "no road" frames show a dashed line running sideways,
  or a road area next to the car. The detector reports it, which is the right input for steering
  back to the track, but it does not match the label. A real "lost" signal will come from the
  controller (no line for several frames → slow down), not from a single frame.
- **The road area alone is weak on the mat.** When no dashes are visible (heavy blur, a junction),
  the mat result falls back to the old method, where only 43% of frames are good (vs 90% when the dashed line is used).
- **Small dataset.** 168 labeled frames from one classroom. The recordings of our own car
  are not part of it.

## How to Run

```bash
python3 src/label_frames.py extract videos/ --per-video 25   # pick frames (once)
python3 src/label_frames.py prelabel                         # detector suggestions (once)
python3 src/label_frames.py label                            # review / correct by hand
python3 src/eval_real.py --save-images                       # table + worst frames in labels/worst/
```

The table is also written to `labels/eval_results.md`. The videos are too large for the repository. Without the
folder `videos/` the program says so and keeps the saved table.

## Authors

**Solution & Implementation:**
**Salman Batheesh** & **Adi Kassem**
