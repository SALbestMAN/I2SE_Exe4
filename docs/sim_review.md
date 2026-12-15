# Technical Review of Related Simulations

**Project:** I2SE Exercise 4 - Autonomous RC Car Racing

## 1. Purpose

Before building the control loop, we need a simulation where the car can drive, crash, and be tuned
without risk to the real car. This document reviews existing driving simulators and explains which
option we chose and why.

## 2. What We Need From a Simulation

The simulation is only useful if what works there also works on the real car.
We evaluated each simulator against the following criteria:

| #   | Criterion                                                                                     | Why it matters                                                                                  |
| --- | --------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| C1  | **Visual similarity** to our tracks (white paper with black lines, dark mat with white lines) | Our detection code is tuned on these images. A different look means the test is not meaningful. |
| C2  | **Camera similarity**: very low mounting height, wide angle, about 25 FPS                     | The low camera is the main difficulty of this project and must be reproduced.                   |
| C3  | **Vehicle similarity**: small car with front-wheel steering and throttle only                 | Same command space as the real car (Wheel, Speed).                                              |
| C4  | **Custom tracks**                                                                             | The track in class may change. We need to build our own layouts.                                |
| C5  | **Ease of setup** (KISS)                                                                      | Any student must be able to install and run it.                                                 |
| C6  | **Hardware requirements**                                                                     | Must run on a regular student laptop, without a strong GPU.                                     |
| C7  | **Python integration**                                                                        | Our code is in Python. The simulator must send frames and receive commands easily.              |
| C8  | **Speed and control**                                                                         | Must run faster than real time for automatic tuning, and allow adding artificial delay.         |
| C9  | **Project status**                                                                            | Still maintained or at least stable and usable.                                                 |

## 3. Reviewed Simulators

### 3.1 Donkey Car Simulator (gym-donkeycar)

A Unity-based simulator built for the Donkey Car project, which uses small RC cars with a single camera.
The simulator runs as a separate application and talks to Python through a TCP socket, wrapped as a
Gym environment. Several tracks are included, such as a warehouse, generated roads, and race tracks.

- **Strengths:** designed for small camera-based RC cars; same command type (steering and throttle);
  Python Gym API; runs on a normal laptop; large community.
- **Weaknesses:** the tracks do not look like ours (different textures, colors, and camera height);
  building a custom track that matches our paper track requires Unity work; separate binary to download
  and run; the latest simulator release is from 2022.

### 3.2 CARLA

An open-source simulator for full-size autonomous cars, built on Unreal Engine. It is very realistic
and widely used in research, with cities, traffic, weather, and many sensors.

- **Strengths:** high realism; rich sensors; strong Python API; active project.
- **Weaknesses:** built for real cars on city roads, not a toy car on a floor track; requires a strong
  dedicated GPU and about 20 GB of disk space; heavy to install. Far beyond what this project needs.

### 3.3 Duckietown Gym

A lightweight simulator written in Python and OpenGL for Duckietown, a small educational robot driving
on dark roads with white and yellow lane lines.

- **Strengths:** pure Python, small, easy to modify; dark roads with painted lines are visually close
  to our mat track; designed for lane following.
- **Weaknesses:** the robot uses differential drive (two wheels at different speeds), not steering like
  our car; the road tiles do not match our paper track; officially marked as legacy and replaced by a
  newer Unity-based environment.

### 3.4 AWS DeepRacer

A 1/18 scale racing car with a cloud-based 3D simulator (ROS and Gazebo), focused on training
reinforcement learning models.

- **Strengths:** made for autonomous racing of a small car with a front camera; good learning material
  on sim-to-real transfer.
- **Weaknesses:** runs in the AWS cloud (account and cost); centered on reinforcement learning, not on
  plugging in our own detection and controller; users cannot add their own tracks to the simulator.

### 3.5 Microsoft AirSim

A simulator for drones and cars built on Unreal Engine.

- **Strengths:** realistic graphics and physics; Python API.
- **Weaknesses:** heavy (Unreal Engine, GPU required); the project has been archived by Microsoft and
  receives no further updates.

### 3.6 Udacity Self-Driving Car Simulator

A Unity simulator made for the Udacity behavioral cloning course. The car records images and steering
angles, and a neural network is trained to copy human driving.

- **Strengths:** simple; many examples online; good for end-to-end learning experiments.
- **Weaknesses:** only two fixed tracks that do not look like ours; old and no longer developed;
  designed mainly for behavioral cloning.

### 3.7 Custom Lightweight Simulator (our own)

A simulator written by us in Python with OpenCV and NumPy:

- The track is drawn as a top-down image: either white with black lines, or dark with white lines.
  A photo of the real mat can also be used directly.
- The car is modeled with a simple bicycle model: position, heading, steering limit, speed, and
  acceleration.
- The FPV image is generated by projecting the top-down track into a virtual camera with the same
  height, tilt, and field of view as the real camera.
- Blur, noise, brightness changes, and delay can be added to imitate the real conditions.
- It checks if the car leaves the road and measures lap times.

- **Strengths:** looks like our tracks, since we draw the same lines; same low camera; same commands;
  any track layout in minutes; runs without a GPU, faster than real time, which is needed for
  automatic tuning; only `pip install opencv-python numpy`; the exact same detection and control code
  runs inside it.
- **Weaknesses:** simplified physics (no tire slip, no suspension); no 3D objects above the floor
  (people, tables), which our detection ignores anyway; we have to build and validate it ourselves.

## 4. Comparison

Score: 3 = good, 2 = partial, 1 = poor.

| Criterion                | Donkey Car | CARLA | Duckietown | DeepRacer | AirSim | Udacity | **Custom** |
| ------------------------ | :--------: | :---: | :--------: | :-------: | :----: | :-----: | :--------: |
| C1 Visual similarity     |     1      |   1   |     2      |     1     |   1    |    1    |   **3**    |
| C2 Camera similarity     |     2      |   2   |     2      |     2     |   2    |    1    |   **3**    |
| C3 Vehicle similarity    |     3      |   2   |     1      |     3     |   2    |    2    |   **3**    |
| C4 Custom tracks         |     2      |   2   |     2      |     1     |   1    |    1    |   **3**    |
| C5 Ease of setup         |     2      |   1   |     2      |     2     |   1    |    2    |   **3**    |
| C6 Hardware requirements |     2      |   1   |     3      |     3     |   1    |    2    |   **3**    |
| C7 Python integration    |     3      |   3   |     3      |     1     |   3    |    2    |   **3**    |
| C8 Speed and control     |     2      |   2   |     3      |     1     |   2    |    1    |   **3**    |
| C9 Project status        |     2      |   3   |     1      |     2     |   1    |    1    |   **3**    |
| **Total (out of 27)**    |     19     |  17   |     19     |    16     |   14   |   13    |   **27**   |

The scores for the custom simulator assume it is built as planned. Its main risk, the simplified
physics, is handled in Section 5.

## 5. Decision

We will build our own **lightweight simulator** in Python and OpenCV.

**Main reasons:**

1. **It looks like our real tracks.** No existing simulator has a white paper track with black lines
   seen from a camera a few centimeters above the floor. Our detection is built for exactly this view.
2. **Same code everywhere.** The detection and controller modules run unchanged on recorded videos,
   in the simulation, and on the real car. Only the video source and command output change.
3. **KISS.** No game engine, no GPU, no cloud account. Students install two Python packages and run it.
4. **Fast tuning.** The simulator runs faster than real time without a display, so we can test many
   controller settings automatically and pick the fastest one that never leaves the road.
5. **Real conditions on demand.** We can add delay, blur, and lighting changes to test the system under
   the same problems we expect in class.

**How we will keep it close to reality:**

- Use the same camera height, tilt, and field of view measured from the real videos.
- Compare simulated frames side by side with real frames of the same track type.
- Measure the real car's turning radius and top speed once we receive it, and update the car model.
- Add the measured delay of the real system (video + WiFi) to the simulation.

**Secondary option:** the Donkey Car simulator remains a backup for extra testing on different tracks,
since it uses the same steering and throttle commands and has a Python Gym interface.

## 6. References

- Donkey Car Simulator documentation: https://docs.donkeycar.com/guide/deep_learning/simulator/
- gym-donkeycar releases: https://github.com/tawnkramer/gym-donkeycar/releases
- CARLA quick start and requirements: https://carla.readthedocs.io/en/latest/getting_started/
- Gym-Duckietown repository: https://github.com/duckietown/gym-duckietown
- Duckietown simulation (legacy notice): https://docs.duckietown.com/ente/duckietown-manual/70-developer-manual/simulation/gym-simulation-in-duckietown.html
- AWS DeepRacer FAQ: https://aws.amazon.com/deepracer/faqs/
- AWS DeepRacer physical racing article: https://aws.amazon.com/blogs/machine-learning/aws-deepracer-how-to-master-physical-racing
- DeepRacer paper (sim-to-real RL): https://arxiv.org/abs/1911.01562
- Microsoft AirSim project page: https://www.microsoft.com/en-us/research/project/airsim
- Udacity self-driving car simulator: https://github.com/udacity/self-driving-car-sim

## Authors

**Solution & Implementation:**
**Salman Batheesh** & **Adi Kassem**
