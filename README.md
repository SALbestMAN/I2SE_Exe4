<p align="right">
  <img src="https://github.com/user-attachments/assets/ddbb6961-2f80-4a1b-a36d-208701f05dec" width="170"/>
</p>


# I2SE Exercise 4 - Autonomous RC Car Racing

A small WiFi car drives around a track by itself. It uses only its own camera, and nobody touches the controls.
The goal is as many laps as possible in 60 seconds without leaving the road.

## Problem

The car has only one sensor: a small camera a few centimetres above the floor. From its video the program must
find the dashed middle line and decide, 25 times a second, how to steer (Wheel) and how fast to drive (Speed).
This is difficult for three reasons:

- The camera is so low that it sees only a short piece of the road. In a sharp corner the line leaves the picture.
- The video and the commands go over WiFi. A command is visible in the picture only after 0.18 seconds.
- The track is not known before the race.

## Scope

| Part of the project | Not part of the project |
|---|---|
| Finding the middle line in the video, on white and pink boards | Other cars or obstacles on the track |
| Driving the real car for 60 seconds without human control | Driving on real streets |
| A simulator for developing, training and testing | Changes to the car or extra sensors |
| Overlay video, original video and CSV file of every race | Tracks without a dashed middle line |
| A control page for the computer and the phone | Driving backward, except to find a lost line or in a corner that is too tight |

The full list of requirements is in [docs/SRS.md](docs/SRS.md).

## Results

| Board | Best result in 60 s |
|---|---:|
| White, long | 12.20 laps |
| White, wide (warm-up lap not included) | 11.91 laps |
| White, short | 9.12 laps |
| Pink | 5.97 laps |

The first lap, in which the car draws the map, is included if nothing else is written.

All results, also those of the clean drives, are in [docs/conclusions.md](docs/conclusions.md).

## Demo in Class

We showed the car in class and filmed it: two races of 60 seconds. Left: the car, filmed from above. Right: the
control page at the same moment, with the camera of the car, Wheel and Speed. The videos have no sound. Click a picture to open the video.

| White board, 9.64 laps | Pink board, 4.79 laps |
|---|---|
| [![White board](demo/race_white_track.jpg)](demo/race_white_track.mp4) | [![Pink board](demo/race_pink_track.jpg)](demo/race_pink_track.mp4) |

The warm-up lap at the beginning is not included in the lap counts.

The recorded files of both races are here too:

| Race | Original video | Overlay video | Commands |
|---|---|---|---|
| White | [original.mp4](demo/white/original.mp4) | [overlay.mp4](demo/white/overlay.mp4) | [commands.csv](demo/white/commands.csv) |
| Pink | [original.mp4](demo/pink/original.mp4) | [overlay.mp4](demo/pink/overlay.mp4) | [commands.csv](demo/pink/commands.csv) |

Row `n` of the CSV belongs to picture `n` of both videos. The videos are compressed to keep the repository small;
no picture was removed.

## Quick Start

1. Install Python 3.9 or newer.
2. Connect the computer to the car's WiFi.
3. Start the program:

```bash
python3 run.py car
```

On a Mac, a double-click on `Amazing Race.command` does the same. On Windows, use `python` instead of `python3`.
The first start installs OpenCV and NumPy into a local folder and needs internet, so do it before step 2.

4. Choose the board colour and the speed in the window that opens. The same page works on a phone.
5. Put the car on the dashed line and press **Start**.

No car at hand? `python3 run.py simulator` opens the simulator as a game, and `python3 run.py test` runs the
automatic tests.

## Simulator Game

`python3 run.py simulator` opens a page with six 3D worlds. The car on the screen is driven by the same line
detection as the real car, in our own simulator. You can also drive it yourself.

| Key | Action |
|---|---|
| `C` | Car eye: the world from the camera of the car, with the line it found |
| `V` | Next camera |
| `M` | You drive / the car drives |
| `W` `A` `S` `D` | Drive |
| `Space`, `R` | Pause, restart |
| `N` | Sound: volume of the music, the world, the car and the signals |

More about it is in [docs/simulation.md](docs/simulation.md). The small window without the game is still there:
`python3 run.py sim`.

## How It Works

```
Camera -> Find the dashed line -> Place on the map -> Wheel and Speed -> Car
                                        |
                    Overlay, videos, CSV, control page (own thread)
```

1. **See.** The program finds the dashed line in every picture and calculates where it is on the floor.
2. **Draw.** In the first lap the car draws a map of the track. Nothing about a track is stored in the program.
3. **Drive.** The car follows the best way inside the road. It steers by what it sees; the map tells it which
   corner comes next.
4. **Improve.** After every lap the map is drawn again, and each place gets its own speed.

### Driving Modes

| Mode | Steering | Speed |
|---|---|---|
| Camera | Only by the picture | Sliders |
| Map | Picture and map | Sliders, learned for each place |
| Map + auto speed | Picture, the map helps in corners | Chosen by the car |

### Warm-Up Lap

The first lap is for drawing the map. The page has two choices for it:

| Choice | Clock | Laps |
|---|---|---|
| **Before the race** | Starts by itself when the map is ready, the car does not stop | The warm-up lap does not count |
| **Is lap 1** | Starts with the Start button | The warm-up lap is lap 1 |

### Solid Lines

**Stay inside** drives slower in corners and rolls back a little where a corner is tighter than the car can turn.
**Fastest** lets the wheels touch the solid line there. Both need the map.

### Safety

The car stops when Stop is pressed, the window is closed, the line is lost, the race time is over, or no picture
arrives for 0.4 seconds.

## Recordings

Every race is saved in `recordings/car_<date>_<time>/`:

| File | Content |
|---|---|
| `original.mp4` | Camera video |
| `overlay.mp4` | The same video with the middle line, Wheel and Speed |
| `commands.csv` | `time, frame, wheel, speed`, one row for each picture. Wheel: 0 = left, 50 = straight, 100 = right |
| `debug.csv`, `run.json` | More values for finding problems, settings and laps of the race |

Speed is in percent of 73 cm/s, the speed we measured at full throttle. The sliders go up to 130, so on a straight
the car can ask for a little more than 100. `-1` means that the car is rolling back.

## Documentation

| Document | Content |
|---|---|
| [SRS.md](docs/SRS.md) | Requirements |
| [design_decisions.md](docs/design_decisions.md) | Why it is built this way, and which ideas were dropped |
| [testing.md](docs/testing.md) | Testing strategy and automatic tests |
| [conclusions.md](docs/conclusions.md) | Results and conclusions |
| [real_car.md](docs/real_car.md) | Connection and measurements of the car |
| [simulation.md](docs/simulation.md), [sim_review.md](docs/sim_review.md) | The simulator, and the review of existing ones |
| [overlay.md](docs/overlay.md), [real_benchmark.md](docs/real_benchmark.md) | Line detection on real videos |
| [surroundings.md](docs/surroundings.md), [speed_and_turn.md](docs/speed_and_turn.md) | Side lines and corners, measured speed and turning |
| [control_loop.md](docs/control_loop.md), [training.md](docs/training.md) | Control loop and training in the simulator |

## Main Files

| File | Job |
|---|---|
| `src/run_car.py` | The race: puts all parts together |
| `src/lane_detection.py`, `src/line_guard.py` | Find the dashed line, never jump to a neighbour line |
| `src/odometry.py` | How far the floor moved between two pictures |
| `src/track_map.py` | Map, laps, best way, learned speed |
| `src/controller_simple.py` | From the line to Wheel and Speed |
| `src/tight_turn.py` | Decides when to roll back in a tight corner |
| `src/speed_keeper.py` | Holds the real speed, also with a weak battery |
| `src/car_link.py` | Camera in, commands out |
| `src/control_page.py`, `src/page.html` | Window and phone page |
| `src/recorder.py`, `src/overlay.py` | Videos and CSV |
| `src/sim/` | Simulator |
| `tests/` | Automatic tests |

## Authors

**Solution & Implementation:**
**Salman Batheesh** & **Adi Kassem**
