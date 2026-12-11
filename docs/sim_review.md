# Technical Review of Related Simulations

## 1. Purpose

Before building the control loop, we need a simulation where the car can drive, crash, and be tuned
without risk to the real car. This document reviews existing driving simulators and explains which
option we chose and why.

## 2. What We Need From a Simulation

The simulation is only useful if what works there also works on the real car.
We evaluated each simulator against the following criteria:

| # | Criterion | Why it matters |
|---|-----------|----------------|
| C1 | **Visual similarity** to our tracks (white paper with black lines, dark mat with white lines) | Our detection code is tuned on these images. A different look means the test is not meaningful. |
| C2 | **Camera similarity**: very low mounting height, wide angle, about 25 FPS | The low camera is the main difficulty of this project and must be reproduced. |
| C3 | **Vehicle similarity**: small car with front-wheel steering and throttle only | Same command space as the real car (Wheel, Speed). |
| C4 | **Custom tracks** | The track in class may change. We need to build our own layouts. |
| C5 | **Ease of setup** (KISS) | Any student must be able to install and run it. |
| C6 | **Hardware requirements** | Must run on a regular student laptop, without a strong GPU. |
| C7 | **Python integration** | Our code is in Python. The simulator must send frames and receive commands easily. |
| C8 | **Speed and control** | Must run faster than real time for automatic tuning, and allow adding artificial delay. |
| C9 | **Project status** | Still maintained or at least stable and usable. |

