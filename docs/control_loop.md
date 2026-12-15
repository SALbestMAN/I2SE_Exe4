# Control Loop Framework

**Project:** I2SE Exercise 4 - Autonomous RC Car Racing

## 1. Goal

Drive the car autonomously using only the camera video. This document describes the control loop that
does it: what runs every frame, how the parts connect, and how the same loop runs in the simulation,
on recorded videos, and on the real car.

## 2. The Loop

Every camera frame (25 times per second) the loop runs the same four steps:

```
   +-------------+     +----------------+     +--------------+     +----------------+
   |  1. SENSE   | --> |  2. PERCEIVE   | --> |  3. DECIDE   | --> |    4. ACT      |
   | get a frame |     | find the road  |     | Wheel, Speed |     | send to the car|
   +-------------+     | + middle line  |     +--------------+     +----------------+
          ^            +----------------+                                  |
          |                                                                |
          +------------------------- next frame <--------------------------+
```

| Step        | Module                                             | Input        | Output                                                                                   |
| ----------- | -------------------------------------------------- | ------------ | ---------------------------------------------------------------------------------------- |
| 1. Sense    | Video source (simulator / video file / car stream) | -            | Image (BGR)                                                                              |
| 2. Perceive | `LaneDetector` (`src/lane_detection.py`)           | Image        | `LaneResult`: middle line points, drivable area, confidence (`road` / `memory` / `none`) |
| 3. Decide   | `Controller` (`src/controller.py`)                 | `LaneResult` | Wheel % (0-100), Speed % (0-100)                                                         |
| 4. Act      | Simulator / car interface                          | Wheel, Speed | The car moves                                                                            |

On every frame the loop also draws the overlay (`src/overlay.py`) and writes one line to the CSV log.

## 3. Interchangeable Parts

The four steps only talk through these small interfaces, so each part can be replaced without touching
the others.

| Part               | Options                                          | Selected with                              |
| ------------------ | ------------------------------------------------ | ------------------------------------------ |
| Video source       | Simulator, recorded video, real car (RTSP)       | `run_sim.py` / `run_video.py` / car runner |
| Track (simulation) | Built-in, random, JSON file, photo of a real mat | `--track`                                  |
| Controller         | `pursuit` (default), `simple` (first version)    | `--controller`                             |
| Real-world effects | Delay, noise, blur, camera look, car quirks      | `--delay`, `--noise`, `--blur`, `--real`   |

```python
frame = sim.reset()
while running:
    lane = detector.detect(frame)              # 2. perceive
    wheel, speed, info = controller.update(lane)   # 3. decide
    frame, sim_info = sim.step(wheel, speed)   # 4. act + 1. sense the next frame
```

## 4. Perception

`LaneDetector` finds the road without assuming a colour, so it works on both track types (white with
black lines, dark with white lines):

1. Keep only the part of the image below the horizon.
2. Mark as "not road" everything that differs from the road surface in front of the car: darker things
   on a bright road, brighter things on a dark road, and anything colourful (floor, grass, curbs).
3. Small blobs are the dashes of the middle line: they are counted as road.
4. Keep the road area that touches the car.
5. Walk up the image row by row; the middle of the road in each row is a point of the middle line.
   Where one side of the road is outside the image, the learned road width is used.
6. Where dashes are visible, the line is shifted smoothly to pass through them.

If the road is not found, the last line is kept for a short time (`memory`), then the result is `none`.

## 5. Controllers

### 5.1 `pursuit` (default)

1. **Floor coordinates.** The middle line is converted from pixels to metres on the floor (forward,
   right), using the camera geometry (`src/geometry.py`). The same geometry is used by the simulator to
   draw the image.
2. **Delay compensation.** The controller keeps the commands that were sent but have not reached the car
   yet, predicts where the car will be when the new command arrives (bicycle model), and plans from there.
3. **Pure pursuit.** It picks the point on the line at the look-ahead distance (longer when faster) and
   steers on the circle through it. If the visible line is shorter than the look-ahead (tight turn, low
   camera), the line is continued with the same bend.
4. **Speed.** The smaller of two limits: the curve limit `v = sqrt(a_lat / curvature)` and the
   visibility limit `v = sqrt(2 * a_brake * visible_distance)`, so the car never goes faster than it can
   react to the road it can see.
5. **Safety limits.** The steering change per frame is limited (one bad frame cannot jerk the car), speed
   ramps up smoothly, and the car slows down when the line is lost.

### 5.2 `simple` (first version, kept for comparison)

Steers by the angle to a look-ahead point measured in image pixels, with proportional and damping
terms. It has no delay compensation.

## 6. Timing

| Item                           | Value                                      |
| ------------------------------ | ------------------------------------------ |
| Camera frame rate              | 25 FPS (one frame every 40 ms)             |
| Perception + control per frame | 4-7 ms (measured, Python + OpenCV)         |
| Simulated command delay        | 0-200 ms (`--delay`), 120 ms with `--real` |

Processing takes about a tenth of the time between frames, so the loop always keeps up with the camera.

## 7. Results

60-second races in the simulation with `--real` effects (120 ms delay, noise, blur, camera look,
toy-car quirks):

| Track      | simple: laps / road departures | pursuit: laps / road departures |
| ---------- | :----------------------------: | :-----------------------------: |
| oval       |             4 / 0              |           **7.5 / 0**           |
| kidney     |             5 / 0              |           **8.0 / 0**           |
| chicane    |             4 / 0              |           **7.3 / 0**           |
| speedway   |             5 / 0              |           **7.9 / 0**           |
| serpentine |             2 / 0              |           **3.3 / 0**           |
| grand_prix |             3 / 0              |             5.2 / 5             |
| class_mat  |             2 / 5              |            2.5 / 18             |

Smoothness (kidney track): average steering change per frame 7.2% (simple) vs 1.5% (pursuit).

**Open issue:** very tight turns (the hairpins of `grand_prix`, the U-turns of the class track). The car
leaves the road there. This is addressed in the training stage.

## 8. Outputs of Each Run

With `--record`, every run saves to `recordings/sim_<track>_<style>/`:

| File            | Content                                                            |
| --------------- | ------------------------------------------------------------------ |
| `original.mp4`  | What the simulated camera saw                                      |
| `overlay.mp4`   | The same with the middle line, look-ahead point, and Wheel / Speed |
| `dashboard.mp4` | Camera, top view with the car's trail, and lap information         |
| `commands.csv`  | `time, frame, wheel, speed`, one row per frame                     |
| `summary.txt`   | Laps, lap times, road departures, processing time                  |

## 9. How to Run

```bash
python src/run_sim.py                                   # live window, 60 s race
python src/run_sim.py --track class_mat --real          # class track, real-world effects
python src/run_sim.py --controller simple               # compare with the first controller
python src/run_sim.py --headless --record --real        # no window, save videos + CSV
```

Window keys: `SPACE` pause, `R` restart, `K` next track, `T` paper / mat, `N` noise, `L` delay,
`M` manual driving (`W` / `S` faster / slower, `X` stop, `A` / `D` steer), `Q` quit.

## Authors

**Solution & Implementation:**
**Salman Batheesh** & **Adi Kassem**
