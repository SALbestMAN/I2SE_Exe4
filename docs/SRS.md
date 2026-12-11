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

