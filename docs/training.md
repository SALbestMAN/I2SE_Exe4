# Training Mechanism

## Purpose

The driver has a small set of parameters ("weights") that decide how it drives: how far ahead it
aims, how fast it may go in a turn, how hard it brakes before a turn, and how quickly it may change
the steering. Before training these values were set by hand. Training finds them automatically.
The goal is the one the race is scored by: **as many laps as possible, without leaving the road**.

**Where the result is used.** The trained controller drives in the simulator, in the simulator game and on
recorded videos. The real car uses `src/controller_simple.py` with a map (`control_loop.md`, section 5.3). Its
first values came from the same kind of training on models of the real boards
(`training/simple_controller.json`). After that it was improved with recorded races. In each race it also
learns by itself: how much the car pulls to one side, and the speed for each place of the track.

## Method

| Item | Choice |
|---|---|
| What is trained | 10 parameters of the pursuit controller (table below) |
| Where | The simulator, with the same lane detection as on the real car, and `src/controller.py` |
| Score (fitness) | Laps per minute − 2 × off-road events, averaged over all training tracks |
| Training tracks | 12: oval, kidney, chicane, serpentine and 8 random tracks (5 paper, 7 mat) |
| Race length | 30 s per track while training |
| Search | CMA-ES (evolution strategy): 10 parameter sets per generation, 10 generations, 1,212 races |
| Domain randomization | Each track has its own delay (90–160 ms), image noise, steering trim (−2.5° to +2.5°), throttle dead zone and room brightness (0.8–1.15) |
| Held-out tracks | Grand Prix, Speedway, the class mat (photo) and 4 random tracks. Never used in training. |
| Training time | About 85 minutes on 2 CPU cores (camera rendered at half size while training) |

**Why CMA-ES.** The score comes from whole races, so there is no gradient to follow, and it is
noisy. CMA-ES needs only the score. It tests a population of parameter sets around the current
best guess. It keeps the better half and moves toward them. It also learns which parameters
change together. With 10 parameters it converges in a few hundred races.

**Why domain randomization.** When we trained, the real delay, steering trim and lighting were not known.
Training under a range of values gives parameters that work across that range, instead of
parameters that only fit one simulator setting.

![Training curve](images/training_curve.png)

## Learned Parameters

| Parameter | Meaning | Hand-tuned | Trained |
|---|---|---:|---:|
| `lookahead_min` | Aim distance when slow (m) | 0.15 | 0.117 |
| `lookahead_per_ms` | Extra aim distance per m/s | 0.15 | 0.082 |
| `lookahead_curve` | Shorter aim distance in turns | 0.0 | 1.22 |
| `a_lat` | Allowed sideways acceleration in turns (m/s²) | 2.0 | 2.97 |
| `a_brake` | Assumed braking ability (m/s²) | 1.2 | 3.0 |
| `min_speed` | Lowest driving speed (%) | 22 | 20.7 |
| `max_speed` | Highest speed (%) | 100 | 100 |
| `speed_up_rate` | Speed increase per frame (%) | 4 | 10 |
| `wheel_rate` | Steering change per frame (%) | 25 | 17.0 |
| `edge_turn_speed` | Speed when the road leaves the image to the side (%) | 30 | 23.7 |

The trained driver aims closer, and even closer in turns. It steers more smoothly, and it goes
slower into sharp turns but accelerates faster after them.

## Results on Held-Out Tracks

Full camera resolution, 60 s per race, "real" condition (120 ms delay, noise, blur, camera look,
toy-car quirks):

| Track | Laps/min (before) | Laps/min (after) | Off-road (before) | Off-road (after) |
|---|---:|---:|---:|---:|
| Grand Prix (paper) | 4.79 | 5.76 | 5 | **0** |
| Speedway (mat) | 7.41 | 8.24 | 4 | **0** |
| Class mat (photo) | 2.63 | 3.55 | 14 | 11 |
| Random 101 (paper) | 8.73 | 9.76 | 0 | 0 |
| Random 102 (mat) | 7.81 | 8.80 | 5 | **0** |
| Random 103 (paper) | 8.02 | 8.61 | 0 | 0 |
| Random 104 (mat) | 7.81 | 8.82 | 0 | 0 |
| **Total / mean** | **6.74** | **7.65** | **28** | **11** |

On tracks it never saw, the trained driver is 13% faster. It finished 6 of 7 tracks without
leaving the road (before: 3 of 7).

"Hard" condition (200 ms delay, darker room, 3° steering trim, all outside the training range):
mean 5.37 → 7.12 laps/min, off-road 195 → 114. Better, but not safe. This is why we measured the delay
and the steering of the car afterwards (see `simulation.md`, section 6).

### Second Training, With the Measured Car

The results above are from before we had the car. After measuring it we changed the car model in the simulator
and trained the same 10 parameters again, this time only on models of our three real boards (two pink, one
white; `python3 src/train.py --boards-only`). These values are used now, in `ControllerConfig` in
`src/controller.py`:

| Parameter | First training | Second training |
|---|---:|---:|
| `lookahead_min` | 0.117 | 0.08 |
| `lookahead_per_ms` | 0.082 | 0.119 |
| `lookahead_curve` | 1.22 | 1.90 |
| `a_lat` | 2.97 | 0.8 |
| `a_brake` | 3.0 | 2.11 |
| `min_speed` | 20.7 | 12 |
| `max_speed` | 100 | 93 |
| `speed_up_rate` | 10 | 5.3 |
| `wheel_rate` | 17.0 | 21.5 |
| `edge_turn_speed` | 23.7 | 39.4 |

The same benchmark with the final program (28 December, "real" condition):

| Track | Laps/min | Off-road |
|---|---:|---:|
| Grand Prix (paper) | 3.53 | 0 |
| Speedway (mat) | 5.67 | 0 |
| Class mat (photo) | 1.45 | 3 |
| Random 101 (paper) | 5.88 | 0 |
| Random 102 (mat) | 5.85 | 0 |
| Random 103 (paper) | 5.91 | 0 |
| Random 104 (mat) | 5.89 | 0 |
| **Mean / total** | **4.88** | **3** |

The driver is slower than in the first table but leaves the road less often. The two tables cannot be compared
directly: the measured car turns less (20.5 degrees at full lock, we had guessed 30), and the second training
chose more careful values.

## Lane Detection: Automatic Labels, Fixes and Training

### Labels from the simulator

Hand labels are few (168 frames). In the simulator the true middle line is known, so
`src/sim_labels.py` creates labeled frames automatically. It places the car at random spots on a
track, with a random offset and heading, drives it a few frames with a perfect "teacher" driver, and stores
the pictures with the true line in floor coordinates. The detector is then scored on the floor,
along the line, from 10 to 60 cm ahead. This also scores U-turns and lines that run sideways
correctly.

| Set | Tracks | Frames |
|---|---|---:|
| Training | the 16 training tracks | 960 |
| Held-out | Grand Prix, Speedway, class mat, 4 random tracks | 420 |

### Fixes found with these labels

Looking at the worst simulator frames showed two errors near the car:

1. **A dash close to the camera split the road in two.** It looks big, so it was treated like an
   edge line and the middle line looped around it. Now a mark that has road on its left, right and
   below, and is much narrower than the road, always counts as a dash.
2. **Wrong road width near the car.** The width model assumed the road gets wider linearly toward
   the bottom of the image. The wide-angle lens bends the image, so this overestimated the width by
   about 10% near the car and placed the middle line too far to the side. The width now comes from
   the camera model (lens distortion included). Only the road width in metres is learned.

Dashed lines may now also bend from dash to dash, as in a U-turn.

| Detector | Real frames, all (good < 3 cm) | Real, held-out videos | Simulator, held-out tracks |
|---|---:|---:|---:|
| Before these fixes | 80% | 73% | 80% |
| **After** | **83%** | **80%** | **81%** |

Note: worst frames from the class mat were looked at while searching for the causes, so the
class mat is no longer a fully unseen track for the detector. The other held-out tracks and
videos were only used for scoring.

### Training the detection thresholds

The same CMA-ES search was used for 14 detection thresholds (`src/train_detection.py`).

1. **Real frames only:** better on the tuning frames (84% → 90%), worse on the held-out videos
   (73% → 66%). This is overfitting: 104 frames are too few for 14 numbers. A first attempt was also allowed
   to shrink the searched image area. Its score looked better only because less of the line was
   compared, and the car would see less road ahead. That parameter is now excluded.
2. **Real + simulator frames** (`--sim`, 480 simulator frames + 104 real frames): the simulator
   training tracks improved (86% → 91%), the real mat frames too (73% → 83%). But the held-out
   simulator tracks did not (81% → 79%), and the driving benchmark got a little slower
   (7.71 → 7.43 laps/min).

**Decision:** the hand-fixed detector is kept. The trained thresholds are saved in
`training/detection_params.json` for comparison.

## Limitations and Next Steps

- **The class mat is still the weak track.** All remaining off-road events of the "real"
  condition are there. Looking at those moments shows the cause is the lane detection, not the
  driving parameters. At junctions and next to neighbouring roads, the road area leaks onto the
  wrong road. The class mat is also where the detector is weakest on simulator frames (42% good,
  mean error 5.4 cm). The reasons: the white edge lines are thin and blurred at a distance, the
  area outside the mat is the same dark colour as the road, and the U-turns are tight. Neither the
  fixes nor the training above solved this yet.
- **Two parameters ended at the edge of the search range** (`a_brake` = 3.0, `speed_up_rate` = 10).
  A wider range may give a little more speed.
- **Simulator values.** The training is only as good as the simulator's car model. The simulated car turns the
  same to both sides, the real one does not.

## How to Run

```bash
python3 run.py train                                 # or: python3 src/train.py
python3 src/train.py --generations 4                 # a quick try
python3 src/train.py --resume                        # continue a stopped training
python3 run.py benchmark                             # held-out tracks, all conditions
python3 src/sim_labels.py make --set train           # automatic labels from the simulator
python3 src/sim_labels.py make --set test
python3 src/sim_labels.py eval --set test            # score the detector on them
python3 src/train_detection.py --sim                 # detection training (needs labels/ and videos/)
```

Results are written to `training/`: `best_params.json` (the learned values), `log.csv` (one row per
generation) and `state.json` (to resume). The two files in the repository are from the first training. The
values of the second one are the defaults of `ControllerConfig` in `src/controller.py`.

## Authors

**Solution & Implementation:**
**Salman Batheesh** & **Adi Kassem**
