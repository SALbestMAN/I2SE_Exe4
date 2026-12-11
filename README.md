<p align="right">
  <img src="https://github.com/user-attachments/assets/ddbb6961-2f80-4a1b-a36d-208701f05dec" width="170"/>
</p>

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

| Command | Range | Meaning |
|---------|-------|---------|
| Wheel | 0% - 100% | 0% = full left, 50% = straight, 100% = full right |
| Speed | 0% - 100% | 0% = stop, 100% = full forward speed (no reverse) |

## Track Specifications

The system supports two track types with the same code:

| Track | Road Surface | Side Lines | Middle Line |
|-------|--------------|------------|-------------|
| Paper track | White | Solid black | Dashed black |
| Mat track | Dark (asphalt print) | White, with colored borders | Dashed white |

The car may use the full width of the road. The only constraint is not crossing the outer side lines.

## Hardware Interface

Based on the course starting point: https://github.com/naomital/my-car-control

| Item | Value |
|------|-------|
| Video stream | RTSP, `rtsp://172.16.11.1/live/ch00_1`, about 25 FPS |
| Control channel | UDP, `172.16.11.1:23458` |
| Packet format | 16 bytes: byte 9 = steering, byte 10 = throttle, byte 14 = checksum (XOR of bytes 9-11) |
| Neutral values | `0x80` = straight steering / stopped throttle |
| Send rate | About 20 packets per second (the car stops if no packet is received) |

## System Architecture

```
FPV Camera  ->  Road Detection  ->  Controller  ->  Wheel / Speed  ->  RC Car or Simulation
                      |                  |
                      +--> Overlay, Recorder (video + CSV), Web Interface
```

The detection and control modules are shared between recorded videos, the simulation, and the real car.
Only the video source and the command output differ.

## Repository Structure

```
.
├── docs/
│   ├── SRS.md              Software Requirements Specification
│   ├── sim_review.md       Review of existing simulations
│   ├── testing.md          Testing strategy
│   └── results.md          Final results and conclusions
├── src/
│   ├── lane_detection.py   Road and middle-line detection
│   ├── controller.py       Wheel and Speed controller
│   ├── overlay.py          Drawing on video frames
│   └── run_video.py        Runs the pipeline on a recorded video
├── videos/                 Sample FPV videos
├── recordings/             Generated outputs (not tracked by git)
├── tests/
├── requirements.txt
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.9 or newer
- pip

### Installation

```bash
git clone https://github.com/SALbestMAN/I2SE_Exe4.git
cd I2SE_Exe4
pip install -r requirements.txt
```

### Usage

Run the pipeline on a recorded video:

```bash
python src/run_video.py videos/7.mp4
```

Options:

| Flag | Description |
|------|-------------|
| `--show` | Display the overlay in a live window |
| `--debug` | Show the detected road area and lines |
| `--out <dir>` | Output directory (default: `recordings`) |

## Output Format

Each run creates a folder under `recordings/<video_name>/` containing:

- `overlay.mp4` - the video with the middle line and the commands drawn on it.
- `commands.csv` - one row per frame of the original video:

```
time,frame,wheel,speed
0.000,0,52.3,40.0
0.040,1,53.1,42.5
```

## Project Roadmap

- [x] 1. Repository, problem definition, and scope
- [ ] 2. Software Requirements Specification (SRS)
- [ ] 3. Technical review of related simulations
- [ ] 4. Simulation environment
- [ ] 5. Control loop in simulation
- [x] 6. Middle-line and command overlay on real video (initial version)
- [ ] 7. Training mechanism and benchmark
- [ ] 8. Testing strategy
- [ ] 9. Recorded races (original video, overlay video, CSV)
- [ ] 10. Live demo in class
- [ ] 11. Results and conclusions

## Authors

**Solution & Implementation:**
**Salman Batheesh** & **Adi Kassem**
