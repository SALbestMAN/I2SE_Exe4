# I2SE Exercise 4 - Autonomous RC Car Racing

Real-time autonomous control of a mini FPV RC car, based only on the car's onboard camera.

## Overview

This project drives a small WiFi RC car around a track with no human control.
The car streams video from its roof camera to a laptop. The software processes each frame,
finds the middle line of the road, and sends steering and throttle commands back to the car.

The objective is to complete as many laps as possible within one minute while keeping the car
inside the road boundaries.

## Problem Statement

Given a live FPV video feed from the car, design a real-time control loop that:

- Detects the road and its middle line in every frame.
- Computes a steering command (Wheel) and a throttle command (Speed).
- Drives the car at the highest speed it can handle without leaving the road.

**Pass criterion:** one full lap in under 60 seconds without leaving the track.

**Main challenges:**

- The camera is mounted very low, so the road covers only the lower part of the image
  and sharp turns appear almost horizontal.
- Video and commands are sent over WiFi, which adds delay between perception and action.
- The track layout and the lighting conditions may change between sessions.
- Motion blur increases at higher speeds.

## Scope of Work

### In Scope

- Road and middle-line detection on every frame.
- Real-time overlay: the middle line in yellow, plus the current Wheel and Speed values.
- A controller that converts the detected middle line into Wheel and Speed commands.
- A simulation of the car and track, as close as possible to the real camera view and car behavior.
- Integration with the physical car over WiFi.
- A lightweight web interface, usable from a smartphone, to start and stop a run and view the live feed.
- Recording of every run: original video, overlay video, and a CSV log.
- A benchmark for measuring performance in simulation and on recorded videos.
- A testing strategy covering unit, regression, simulation, and on-track tests.

### Out of Scope

- Reverse driving.
- Obstacle avoidance or interaction with other cars.
- Hardware modifications to the car.
- Sensors other than the onboard camera.

## Command Definitions

| Command | Range     | Meaning                                           |
| ------- | --------- | ------------------------------------------------- |
| Wheel   | 0% - 100% | 0% = full left, 50% = straight, 100% = full right |
| Speed   | 0% - 100% | 0% = stop, 100% = full forward speed (no reverse) |

## Track Specifications

The system supports two track types with the same code:

| Track       | Road Surface         | Side Lines                  | Middle Line  |
| ----------- | -------------------- | --------------------------- | ------------ |
| Paper track | White                | Solid black                 | Dashed black |
| Mat track   | Dark (asphalt print) | White, with colored borders | Dashed white |

The car may use the full width of the road. The only constraint is not crossing the outer side lines.

## Hardware Interface

Based on the course starting point: https://github.com/naomital/my-car-control

| Item            | Value                                                                                   |
| --------------- | --------------------------------------------------------------------------------------- |
| Video stream    | RTSP, `rtsp://172.16.11.1/live/ch00_1`, about 25 FPS                                    |
| Control channel | UDP, `172.16.11.1:23458`                                                                |
| Packet format   | 16 bytes: byte 9 = steering, byte 10 = throttle, byte 14 = checksum (XOR of bytes 9-11) |
| Neutral values  | `0x80` = straight steering / stopped throttle                                           |
| Send rate       | About 20 packets per second (the car stops if no packet is received)                    |

## System Architecture

```
FPV Camera  ->  Road Detection  ->  Controller  ->  Wheel / Speed  ->  RC Car or Simulation
                      |                  |
                      +--> Overlay, Recorder (video + CSV), Web Interface
```

The detection and control modules are shared between recorded videos, the simulation, and the real car.
Only the video source and the command output differ.

## Simulation

A lightweight simulator written in Python and OpenCV (see `docs/sim_review.md` for why we built our own).
It renders the FPV view of a virtual car on a virtual track, and the same detection and controller
code drives it.

- **Tracks:** built-in loops (`oval`, `kidney`, `chicane`), race tracks (`serpentine`, `grand_prix`,
  `speedway`), random tracks, and your own tracks from JSON files in `tracks/`. Each track can be shown
  in two styles: `paper` (white with black lines) and `mat` (dark with white lines).
- **Camera:** 6 cm high, wide lens with barrel distortion, horizon at the same row as the real videos.
  The camera height and the class-mat scale were calibrated against the real FPV videos.
- **Car:** bicycle model with steering limits, steering rate, speed response, and toy-car quirks
  (throttle dead zone, steering trim, 128 steering steps). Takes the same Wheel / Speed commands as the real car.
- **Real-world effects:** command delay, image noise, motion blur, brightness, and a cheap-camera look
  (dark corners, colour cast, JPEG compression).
- **Measurements:** lap count, lap times, laps per minute, road departures.

Run it:

```bash
python3 src/run_sim.py                                   # live window, paper track, 60 s race
python3 src/run_sim.py --track serpentine --style mat    # other track and style
python3 src/run_sim.py --track random --seed 7           # a random track
python3 src/run_sim.py --track my_track                  # a track from tracks/my_track.json
python3 src/run_sim.py --list                            # list all tracks
python3 src/run_sim.py --delay 150 --noise 6 --blur      # harder, closer to real conditions
python3 src/run_sim.py --real                            # everything we know about the real car
python3 src/run_sim.py --headless --record               # no window, save videos + CSV
```

Window keys: `SPACE` pause, `R` restart, `K` next track, `T` switch paper / mat, `N` noise on / off,
`L` change delay, `M` manual driving, `Q` quit.
Manual driving: `W` faster, `S` slower, `X` stop, `A` / `D` steer (hold the key; it straightens when released).

Controllers: `--controller pursuit` (default: floor coordinates + delay compensation) or
`--controller simple` (first version, for comparison).

### Custom Tracks

Draw a track with the mouse:

```bash
python3 src/track_editor.py --name my_track             # left click: add point, drag: move, right click: delete
python3 src/track_editor.py --load my_track             # edit it later
```

The editor shows the road while you draw and checks that it is drivable (no turn tighter than the
road width, no overlapping road parts, inside the floor area). Press `S` to save it to `tracks/my_track.json`.

Tracks can also be written by hand as JSON, in one of two formats:

```json
{
  "points": [
    [1.0, 0.6],
    [3.0, 0.6],
    [3.6, 1.5],
    [3.0, 2.4],
    [1.0, 2.4],
    [0.4, 1.5]
  ]
}
```

```json
{
  "start": [0.7, 0.45, 0],
  "drive": [
    ["F", 2.4],
    ["R", 90, 0.4],
    ["F", 0.5],
    ["L", 180, 0.35]
  ]
}
```

`points` are positions in metres; a smooth road goes through them in order. `drive` describes the
track like driving it: `F` = forward (m), `L` / `R` = turn left / right (degrees, radius in m). This
format is useful for copying a real track. Optional keys: `"area": [W, H]` (floor size in m) and
`"road_width"` (m). See `tracks/example_points.json` and `tracks/example_drive.json`.

### The Class Track

`tracks/class_mat.json` is the real track used in class, built from a top-down photo of the mat
(`tracks/class_mat.png`). The photo is the floor in the simulator, so the camera sees the real mat.
The middle line was extracted from the dashed line on the mat, and the driving direction follows the
arrows printed on it.

```bash
python3 src/run_sim.py --track class_mat
```

The real size of the mat is not known yet. Its scale was calibrated from the real FPV videos of this mat
(see `docs/simulation.md`). After measuring the real mat, update `area`, `road_width` and the points in the
JSON file by the same factor.

Current status: the car completes laps on the class track, but it still leaves the road in the tight
U-turns. Improving this is the main goal of the training stage.

Current results (60 s race, `--real` effects, default controller):

| Track      | Laps | Road departures |
| ---------- | :--: | :-------------: |
| oval       | 7.5  |        0        |
| kidney     | 8.0  |        0        |
| chicane    | 7.3  |        0        |
| speedway   | 7.9  |        0        |
| serpentine | 3.3  |        0        |
| grand_prix | 5.2  |        5        |
| class_mat  | 2.5  |       18        |

Known weakness: very tight turns (the hairpins of `grand_prix` and the U-turns of the class track).
This is the next step.

How the simulation was calibrated against the real videos, and what is still an estimate, is described
in `docs/simulation.md`.

## Repository Structure

```
.
├── run.py                  One entry point: menu + commands (installs what it needs on first run)
├── docs/
│   ├── SRS.md              Software Requirements Specification
│   ├── sim_review.md       Review of existing simulations
│   ├── simulation.md       Our simulation: what it models and how it was calibrated
│   ├── control_loop.md     Control loop in the simulator
│   ├── overlay.md          Middle line and Wheel/Speed overlay on real video
│   ├── real_benchmark.md   Lane detection measured on hand-labeled real frames
│   ├── training.md         Training mechanism and simulator benchmark
│   ├── testing.md          Testing strategy (planned)
│   └── results.md          Final results and conclusions (planned)
├── src/
│   ├── lane_detection.py   Road and middle-line detection
│   ├── geometry.py         Camera geometry: image point -> floor point (metres)
│   ├── controller.py       Wheel and Speed controller (pursuit, delay compensation, trained values)
│   ├── controller_simple.py First controller, kept for comparison
│   ├── overlay.py          Drawing on video frames
│   ├── run_video.py        Runs the pipeline on a recorded video
│   ├── run_sim.py          Runs the pipeline in the simulator
│   ├── sim_drive.py        Drive the simulator car by keyboard
│   ├── track_editor.py     Draw and save custom tracks
│   ├── benchmark.py        Simulator benchmark: training / held-out tracks, conditions
│   ├── train.py            Training of the driving parameters (CMA-ES)
│   ├── label_frames.py     Pick and hand-label real video frames
│   ├── eval_real.py        Score the lane detection on the labeled frames
│   ├── sim_labels.py       Automatic labeled frames from the simulator
│   ├── train_detection.py  Training of the detection thresholds (experiment)
│   └── sim/
│       ├── track.py        Track geometry, checks, and top-down drawing
│       ├── track_library.py Built-in, random, and JSON tracks
│       ├── camera.py       FPV camera projection
│       ├── car.py          Car motion model
│       └── simulator.py    Simulation loop, effects, lap timing
├── tracks/                 Custom tracks (JSON), including the class mat photo track
├── labels/                 Hand-labeled real frames (labels.json, frames/, eval_results.md)
├── training/               Training results (learned parameters, logs)
├── videos/                 Race videos (not tracked by git, too large)
├── recordings/             Generated outputs (not tracked by git)
├── requirements.txt
└── README.md
```

## Getting Started

### Requirements

- Python 3.9 or newer
- Internet connection on the first run only

### Quick Start

```bash
git clone https://github.com/SALbestMAN/I2SE_Exe4.git
cd I2SE_Exe4
python3 run.py
```

That is all. A menu opens; type the number of what you want to run.
On the first run, `run.py` installs OpenCV and NumPy into a local `.venv` folder by itself
(nothing is installed system-wide, no environment has to be activated).
On Windows, use `python` instead of `python3`.

### Commands

The menu offers the same actions as these direct commands:

| Command                             | What it does                                             |
| ----------------------------------- | -------------------------------------------------------- |
| `python3 run.py sim`                | Self-driving car in the simulator (realistic settings)   |
| `python3 run.py sim class_mat mat`  | Same, on a chosen track and track style                  |
| `python3 run.py video videos/7.mp4` | Middle line and Wheel/Speed overlay on a recorded video  |
| `python3 run.py drive`              | Drive the simulator car yourself with the keyboard       |
| `python3 run.py benchmark`          | Score the driver on the held-out simulator tracks        |
| `python3 run.py eval`               | Score the lane detection on the hand-labeled real frames |

Tracks: `kidney`, `oval`, `chicane`, `serpentine`, `grand_prix`, `class_mat`, `random`,
or any track saved in `tracks/`. Styles: `paper` (white with black lines), `mat` (dark with white lines).

The scripts in `src/` can still be run directly with more options (`--help` on each one).

## Output Format

Each video run creates a folder under `recordings/<video_name>/` containing:

- `overlay.mp4` - the video with the middle line and the commands drawn on it.
- `commands.csv` - one row per frame of the original video:

```
time,frame,wheel,speed
0.000,0,52.3,40.0
0.040,1,53.1,42.5
```

A simulator run with `--record` creates `recordings/sim_<track>_<style>/` with `original.mp4`,
`overlay.mp4`, `dashboard.mp4`, `commands.csv`, and `summary.txt`.

## Project Roadmap

- [x] 1. Repository, problem definition, and scope
- [x] 2. Software Requirements Specification (SRS)
- [x] 3. Technical review of related simulations
- [x] 4. Simulation environment
- [x] 5. Control loop in simulation
- [x] 6. Middle-line and command overlay on real video (initial version)
- [x] 7. Training mechanism and benchmark
- [ ] 8. Testing strategy
- [ ] 9. Recorded races (original video, overlay video, CSV)
- [ ] 10. Live demo in class
- [ ] 11. Results and conclusions

## Authors

**Solution & Implementation:**
**Salman Batheesh** & **Adi Kassem**
