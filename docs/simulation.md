# Simulation Environment

**Project:** I2SE Exercise 4 - Autonomous RC Car Racing

## 1. Goal

The simulation is used to develop, test, and tune the driving software before and alongside the real car.
To be useful, what works in the simulation must also work on the real car. This document describes
what the simulation models, how it was calibrated against the real FPV videos, how close it is, and what
still has to be measured on the real car.

The reasons for building our own simulator instead of using an existing one are given in
`docs/sim_review.md`.

## 2. Overview

```
 Track (top-down map)  -->  Camera model  -->  FPV frame  -->  Detection + Controller (same code as the real car)
          ^                                                                  |
          |                                                             Wheel, Speed
          +----------------------  Car model  <--  command delay  <---------+
```

Every simulation step is one camera frame (25 FPS, 0.04 s). The car model runs 4 physics sub-steps
per frame. The detection and control modules are exactly the ones used on recorded videos and on the
real car.

| Module    | File                                           | Purpose                                               |
| --------- | ---------------------------------------------- | ----------------------------------------------------- |
| Track     | `src/sim/track.py`, `src/sim/track_library.py` | Track shape, top-down map, drivability checks         |
| Camera    | `src/sim/camera.py`                            | Projects the top-down map into the FPV view           |
| Car       | `src/sim/car.py`                               | Motion of the car from Wheel / Speed commands         |
| Simulator | `src/sim/simulator.py`                         | Loop, real-world effects, lap timing, road departures |
| Runner    | `src/run_sim.py`                               | Runs a race, live window, recording                   |
| Editor    | `src/track_editor.py`                          | Draw and save custom tracks                           |

## 3. What Is Modeled

### 3.1 Visual Side (what the camera sees)

| Aspect                | How it is modeled                                                  | Source of the values                            |
| --------------------- | ------------------------------------------------------------------ | ----------------------------------------------- |
| Track surface         | Paper style (white, black lines) and mat style (dark, white lines) | Real tracks in the videos                       |
| Class track           | Top-down photo of the real mat used as the floor                   | Photo of the class mat, rectified               |
| Camera height         | 6 cm                                                               | **Calibrated** from the real videos (Section 4) |
| Field of view         | 118 degrees, wide lens with barrel distortion                      | Matched to the real videos                      |
| Horizon               | 53.5% of the image height                                          | Measured in the real videos                     |
| Resolution / rate     | 848 x 478, 25 FPS                                                  | Same as the real videos                         |
| Camera look           | Dark corners, colour cast, JPEG compression                        | Matched visually to the real videos             |
| Noise and motion blur | Optional, blur grows with speed                                    | Matched visually to the real videos             |

### 3.2 Control Side (how the car reacts)

| Aspect              | How it is modeled                                  | Value                         | Source                               |
| ------------------- | -------------------------------------------------- | ----------------------------- | ------------------------------------ |
| Motion              | Kinematic bicycle model                            | -                             | Standard for small cars at low speed |
| Commands            | Wheel 0-100%, Speed 0-100%, forward only           | -                             | Same as the real car                 |
| Steering limit      | Maximum wheel angle                                | 30 degrees                    | Estimate, to be measured             |
| Steering speed      | Wheels turn at a limited rate                      | 300 deg/s                     | Estimate, to be measured             |
| Wheelbase           | Distance between axles                             | 7 cm                          | Estimate from the car size           |
| Top speed           | Speed at 100%                                      | 1.2 m/s                       | Estimate, to be measured             |
| Speed response      | Speed follows the command with a delay             | 0.25 s                        | Estimate, to be measured             |
| Command delay       | Time from a frame to its command reaching the car  | 0-250 ms (120 ms in `--real`) | Estimate, to be measured             |
| Throttle dead zone  | Below this throttle the car does not move          | 12% in `--real`               | Typical for toy cars, to be measured |
| Steering trim       | The car pulls slightly to one side when "straight" | 1.5 degrees in `--real`       | Typical for toy cars, to be measured |
| Steering resolution | The UDP byte gives 128 steering steps              | 128 in `--real`               | Car protocol (starting-point repo)   |

`python src/run_sim.py --real` turns on every effect above at once.

## 4. Calibration Against the Real Videos

### 4.1 Method

The camera height and the track scale cannot be read from the videos directly. Instead, we used the
detection code itself as a measuring tool. While it runs, the detector learns how fast the road width
grows from the horizon toward the bottom of the image (`k`, pixels of road width per image row).
This number depends only on the camera height, the road width, and the lens, so if the simulation
produces the same `k` as the real videos, the geometry of the view matches.

1. Run the detector on all real videos of each track type and record the median `k`.
2. Run the detector inside the simulation on the same track type and record the median `k`.
3. Adjust the camera height (paper track) and the mat scale (class mat) until they match.

### 4.2 Results

| Measurement                                  | Real videos | Simulation before | Simulation after calibration |
| -------------------------------------------- | :---------: | :---------------: | :--------------------------: |
| Road width growth `k`, paper track           |    3.17     |       2.26        |           **3.17**           |
| Road width growth `k`, mat track             |    4.76     |       2.55        |           **4.70**           |
| Frames where the road is found, paper        |     98%     |       100%        |             100%             |
| Frames where the road is found, mat          |     93%     |        94%        |             96%              |
| Visible road (share of the road area), paper |     98%     |        95%        |             98%              |
| Visible road (share of the road area), mat   |     98%     |        80%        |             93%              |
| Processing time per frame                    |   4-7 ms    |      4-7 ms       |            4-7 ms            |

Real data: 2,357 frames from the five paper-track videos and 734 frames from the three mat videos.
Simulation data: 500 frames of autonomous driving with the `--real` effects (measured with a room background
above the horizon, which was later removed; the detection does not look above the horizon).

The real videos were driven by hand and include moments where the car is off the track or turned
over, which explains why the real detection rate is slightly lower.

### 4.3 Visual Comparison

![Real vs simulator](images/real_vs_sim.png)

Left: real FPV frames. Right: simulator frames. Both are processed by the same detection code
(yellow line: detected middle line; green arrow: steering command).

## 5. Driving Results in the Simulation

60-second races with the `--real` effects (120 ms delay, noise, blur, camera look, throttle dead zone,
steering trim and steps). Two controllers are compared:

- **simple** (`src/controller_simple.py`, first version): steers by the angle to a look-ahead point
  measured in image pixels, no delay compensation.
- **pursuit** (`src/controller.py`, default): converts the middle line to floor coordinates (metres),
  predicts where the car will be when the command arrives (delay compensation), pure pursuit, and a
  speed limit from both the curve and how much road the camera can see.

| Track      | simple: laps / departures | pursuit: laps / departures |
| ---------- | :-----------------------: | :------------------------: |
| oval       |           4 / 0           |        **7.5 / 0**         |
| kidney     |           5 / 0           |        **8.0 / 0**         |
| chicane    |           4 / 0           |        **7.3 / 0**         |
| speedway   |           5 / 0           |        **7.9 / 0**         |
| serpentine |           2 / 0           |        **3.3 / 0**         |
| grand_prix |           3 / 0           |          5.2 / 5           |
| class_mat  |           2 / 5           |          2.5 / 18          |

Smoothness on the kidney track (same conditions):

|                                   | simple | pursuit |
| --------------------------------- | :----: | :-----: |
| Average steering change per frame |  7.2%  |  1.5%   |
| Direction swings per second       |  3.1   |   2.1   |

The zig-zag of the simple controller came from the delay: with the delay alone the steering change was
8.5% per frame, while noise, blur and the car quirks alone gave about 1.4%. Delay compensation removes it.

The pursuit controller is smoother and about 1.6x faster on normal tracks, but it still leaves the road
in very tight turns (the hairpins of `grand_prix` and the U-turns of the class track). Handling these
turns is the next step.

## 6. Calibration Plan for the Real Car

When the car is available, five measurements bring the simulation to the real car. Each one is a
single value in the code.

| #   | Measurement                     | How to measure                                                                                                                                                                                                        | Where to update                                                    |
| --- | ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| 1   | Command delay                   | Film a phone stopwatch with the FPV camera and compare the time in the frame with the time it is received; add the time from sending a steering command to the wheels moving (filmed with a phone at high frame rate) | `EffectsConfig.delay_ms`                                           |
| 2   | Turning circle                  | Full steering lock, slow speed, measure the circle diameter on the floor                                                                                                                                              | `CarConfig.max_steer_deg` (from `wheelbase / tan(angle) = radius`) |
| 3   | Top speed                       | Time the car over 2 m at 100% throttle                                                                                                                                                                                | `CarConfig.max_speed`                                              |
| 4   | Throttle dead zone and trim     | Increase throttle in small steps until the car moves; drive "straight" and measure the drift                                                                                                                          | `CarConfig.throttle_deadzone`, `CarConfig.steer_trim_deg`          |
| 5   | Camera height and real mat size | Ruler                                                                                                                                                                                                                 | `CameraConfig.height_m`, `tracks/class_mat.json`                   |

After updating, the check in Section 4 is repeated (the `k` values must still match), and the controller
is re-tuned in the simulation before the real races.

## 7. Limitations

- **Physics:** the kinematic model has no tire slip. At the low speeds of a toy car this is a reasonable
  assumption, but it should be checked on the real car at full speed.
- **Car values:** the steering limit, top speed, and delay are estimates until the car is measured (Section 6).
- **Lighting:** reflections and shadows on the real mat are only approximated by the brightness and
  camera-look effects.
- **Background:** above the horizon the simulator shows a plain wall. The real videos show the room and
  people, but they are above the horizon, which the detection ignores.
- **Class mat scale:** derived from the videos, not from a measurement. It must be confirmed with a ruler.

## 8. How to Run

Drive the simulated car yourself (keyboard):

```bash
python src/sim_drive.py                                # kidney track
python src/sim_drive.py --track class_mat              # the class track
python src/sim_drive.py --track serpentine --style mat --real   # with delay, noise and toy-car quirks
```

Keys: `W` / `S` faster / slower, `X` stop, `A` / `D` steer (hold), `K` next track, `T` paper / mat,
`L` change delay, `R` restart, `Q` quit.

Draw a new track:

```bash
python src/track_editor.py --name my_track
python src/sim_drive.py --track my_track
```

Autonomous driving in the simulator (detection + controller) is run with `src/run_sim.py`,
described in the control loop step.

## Authors

**Solution & Implementation:**
**Salman Batheesh** & **Adi Kassem**
