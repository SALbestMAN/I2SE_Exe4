# Software Requirements Specification (SRS)

**Project:** I2SE Exercise 4 - Autonomous RC Car Racing
**Version:** 1.0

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
| Speed | Throttle command, 0% to 100%. 0% = stop, 100% = full forward speed. |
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
- No reverse driving is required.
- The solution must stay simple enough for any student to install and run (KISS).

### 2.5 Assumptions

- The track is flat and placed on the floor.
- The road is either bright with dark lines (paper track) or dark with bright lines (mat track).
- The middle line is dashed and the side lines are solid.
- The laptop and the car are on the same network during a race.

