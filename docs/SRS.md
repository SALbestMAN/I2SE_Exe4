# Software Requirements Specification (SRS)

**Project:** I2SE Exercise 4 - Autonomous RC Car Racing
**Version:** 1.2

## 1. Introduction

### 1.1 Purpose

This document defines the requirements for a system that drives a mini FPV RC car autonomously
around a track, using only the video from the car's onboard camera. It is the reference for
design, implementation, and testing.

### 1.2 Scope

The system receives a live video stream from the car, detects the road and its middle line,
computes steering and throttle commands, and sends them back to the car in real time.
The same software also runs on recorded videos and inside a simulation.

The goal is to complete as many laps as possible within one minute without leaving the road.

### 1.3 Definitions

| Term | Definition |
|------|------------|
| FPV | First-Person View. The video from the camera mounted on the car. |
| Wheel | Steering command, 0% to 100%. 0% = full left, 50% = straight, 100% = full right. |
| Speed | Speed command. 0% = stop, 100% = 73 cm/s, the speed measured at full throttle. The user can allow up to 130% on straights. In the recordings, -1 means rolling back. |
| Middle line | The center line of the road (the dashed line). |
| Road departure | The car crossing one of the outer side lines of the road. |
| Lap | One full loop of the track, from the start line back to the start line. |
| Latency | Time between an event in front of the camera and the car reacting to it. |
| Overlay | Graphics drawn on top of the video: the middle line and the current commands. |
| RTSP | Real Time Streaming Protocol, used by the car to stream video. |
| UDP | User Datagram Protocol, used to send commands to the car. |

### 1.4 References

- Exercise 4 assignment, I2SE course, Ariel University.
- Course starting point for car control: https://github.com/naomital/my-car-control
- Project repository: https://github.com/SALbestMAN/I2SE_Exe4

## 2. Overall Description

### 2.1 Product Perspective

The system runs on a laptop connected to the car's WiFi network. It consists of the following modules:

| Module | Responsibility |
|--------|----------------|
| Video Input | Reads frames from the car (RTSP), a video file, or the simulation. |
| Road Detection | Finds the drivable road and the middle line in each frame. |
| Controller | Converts the middle line into Wheel and Speed commands. |
| Car Interface | Sends commands to the car over UDP. |
| Simulation | Renders an FPV view of a virtual car on a virtual track and applies the commands. |
| Overlay & Recorder | Draws the overlay and saves the videos and the CSV log. |
| Web Interface | Lets the user start and stop a run and watch the live view from a phone. |

```
Video Input -> Road Detection -> Controller -> Car Interface (or Simulation)
                    |                |
                    +--> Overlay & Recorder -> Web Interface
```

### 2.2 Users

| User | Needs |
|------|-------|
| Students (not only CS) | Run the system with a few simple steps, start and stop a race from a phone. |
| Developers (the team) | Tune parameters, run tests, analyze recordings. |
| Course staff | Watch the demo, review recordings and results. |

### 2.3 Operating Environment

- Laptop with Windows, macOS, or Linux.
- Python 3.9 or newer, with OpenCV and NumPy.
- WiFi connection to the car.
- Any modern smartphone browser for the web interface.

### 2.4 Constraints

- The only sensor is the car's onboard camera.
- Video and commands go over the car's WiFi, which adds delay and may drop packets.
- The car must receive a command about 20 times per second, otherwise it stops.
- The camera is mounted very low, so only a short part of the road is visible.
- Reverse is used only to find a lost line again and to get around a corner that is too tight.
- The solution must stay simple enough for any student to install and run (KISS).

### 2.5 Assumptions

- The track is flat and placed on the floor.
- The road is either bright with dark lines (paper track) or dark with bright lines (mat track).
- The middle line is dashed and the side lines are solid.
- The laptop and the car are on the same network during a race.

## 3. Functional Requirements

### 3.1 Video Input

| ID | Requirement |
|----|-------------|
| FR-1 | The system shall read frames from the car's RTSP stream. |
| FR-2 | The system shall read frames from a recorded video file. |
| FR-3 | The system shall read frames from the simulation. |
| FR-4 | When reading a live stream, the system shall always process the most recent frame and drop older ones. |

### 3.2 Road Detection

| ID | Requirement |
|----|-------------|
| FR-5 | The system shall detect the drivable road area in each frame. |
| FR-6 | The system shall compute the middle line of the road in each frame. |
| FR-7 | The system shall work on both the paper track and the mat track without manual changes. |
| FR-8 | The system shall ignore everything above the road (people, walls, furniture). |
| FR-9 | When the road is not found in a frame, the system shall use the last valid result for a short time and mark the result as uncertain. |

### 3.3 Control

| ID | Requirement |
|----|-------------|
| FR-10 | The system shall compute a Wheel command (0% - 100%) for every processed frame. |
| FR-11 | The system shall compute a Speed command for every processed frame, never above the limit set by the user. |
| FR-12 | The system shall increase speed on straight sections and reduce it before and during turns. |
| FR-13 | The system shall reduce speed when the detection is uncertain, and stop driving forward when the line has not been seen for about 11 cm of driving. |
| FR-14 | The system shall drive backward only to find a lost line again or in a corner that is too tight (FR-39): slowly and for a short way. |

### 3.4 Car Interface

| ID | Requirement |
|----|-------------|
| FR-15 | The system shall convert Wheel and Speed percentages into the car's packet format. |
| FR-16 | The system shall send the current command to the car at least 20 times per second. |
| FR-17 | The system shall send a stop command when a run ends, when the program exits, or when an error occurs. |
| FR-18 | The mapping between percentages and the car's byte values shall be configurable for calibration. |

### 3.5 Simulation

| ID | Requirement |
|----|-------------|
| FR-19 | The simulation shall render an FPV view similar to the real camera (height, angle, field of view). |
| FR-20 | The simulation shall support both track types. |
| FR-21 | The simulation shall model the car's movement, steering limits, and speed. |
| FR-22 | The simulation shall detect road departures and measure lap times. |
| FR-23 | The simulation shall support an artificial delay to imitate the real system latency. |

### 3.6 Overlay and Recording

| ID | Requirement |
|----|-------------|
| FR-24 | The system shall draw the middle line in yellow on the video. |
| FR-25 | The system shall display the current Wheel and Speed values on the video. |
| FR-26 | For every run, the system shall save the original video, the overlay video, and a CSV file. |
| FR-27 | The CSV file shall contain the columns `time, frame, wheel, speed`, with one row per frame of the original video. |

### 3.7 Web Interface

| ID | Requirement |
|----|-------------|
| FR-28 | The system shall provide a web page that works on a smartphone browser. |
| FR-29 | The web page shall have Start and Stop buttons. |
| FR-30 | The web page shall show the live overlay video and the current Wheel and Speed. |
| FR-31 | The Stop button shall stop the car immediately. |

### 3.8 Benchmark

| ID | Requirement |
|----|-------------|
| FR-32 | The system shall measure lap time, laps per minute, and number of road departures in the simulation. |
| FR-33 | The system shall measure detection accuracy on labeled frames from real videos. |
| FR-34 | The system shall support automatic tuning of controller parameters in the simulation. |

### 3.9 Map and Race

| ID | Requirement |
|----|-------------|
| FR-35 | The system shall draw a map of the track during the first lap and use it in the following laps. |
| FR-36 | No track shall be stored in the program. Every START shall begin with an empty map. |
| FR-37 | The system shall count laps and measure lap times without any mark on the track. |
| FR-38 | With the warm-up lap switched on, the race time and the lap count shall start when the map is ready, without stopping the car. |
| FR-39 | The user shall be able to choose "Stay inside": the car drives slower in corners and rolls back a little where a corner is tighter than it can turn. |
| FR-40 | On a very wide road the system shall check the drawing of the track while driving, and draw it again when it does not fit. |
| FR-41 | In the mode "Map + auto speed" on a very wide road, the system shall drive faster after every clean lap and slower after a lap that was not clean. |

## 4. Non-Functional Requirements

### 4.1 Performance

| ID | Requirement |
|----|-------------|
| NFR-1 | Processing one frame (detection + control) shall take less than 20 ms on a standard laptop. |
| NFR-2 | The system shall keep up with the camera frame rate (about 25 FPS) without building a backlog. |
| NFR-3 | End-to-end latency (camera to command sent) shall be below 200 ms. |
| NFR-4 | The car shall complete at least one full lap in under 60 seconds without a road departure. |

### 4.2 Reliability and Safety

| ID | Requirement |
|----|-------------|
| NFR-5 | The car shall stop if the program crashes, the connection is lost, or the user presses Stop. |
| NFR-6 | A single bad frame shall not cause a sudden large steering change. |
| NFR-7 | The middle line shall be detected correctly in at least 90% of frames of the sample videos. |

### 4.3 Usability

| ID | Requirement |
|----|-------------|
| NFR-8 | Installation shall require only `pip install -r requirements.txt`. |
| NFR-9 | A race shall be started with a single command or a single button on the web page. |
| NFR-10 | All tunable parameters shall be grouped in one place, with clear names and comments. |

### 4.4 Maintainability and Portability

| ID | Requirement |
|----|-------------|
| NFR-11 | Detection, control, car interface, and simulation shall be separate modules. |
| NFR-12 | The same detection and control code shall run on videos, in the simulation, and on the car. |
| NFR-13 | The system shall run on Windows, macOS, and Linux. |

## 5. External Interfaces

### 5.1 Car Video

- Protocol: RTSP
- URL: `rtsp://172.16.11.1/live/ch00_1`
- Frame rate: about 25 FPS

### 5.2 Car Control

- Protocol: UDP
- Address: `172.16.11.1:23458`
- Packet: 16 bytes
  - Byte 9: steering (`0x80` = straight)
  - Byte 10: throttle (`0x80` = stop, higher = forward)
  - Byte 14: checksum, XOR of bytes 9, 10, and 11
- Rate: at least 20 packets per second

### 5.3 Web Interface

- Served from the laptop over HTTP on the local network.
- Opened from a phone browser by entering the laptop's address.

### 5.4 Output Files

```
recordings/<run_name>/
├── original.mp4
├── overlay.mp4
└── commands.csv      time,frame,wheel,speed
```

## 6. Acceptance Criteria

The system is accepted when all of the following are shown:

1. On a given FPV video, the middle line is drawn in yellow and the Wheel and Speed values are displayed, in real time.
2. In the simulation, the car completes laps autonomously using the same control code.
3. On the real track, the car completes at least one full lap in under 60 seconds with no road departure and no human control.
4. Every race is recorded with the original video, the overlay video, and the CSV file.
5. A race can be started and stopped from a smartphone.

## Authors

**Solution & Implementation:**
**Salman Batheesh** & **Adi Kassem**
