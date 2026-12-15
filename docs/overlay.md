# Real-Video Overlay

**Project:** I2SE Exercise 4 - Autonomous RC Car Racing

## 1. Goal

Given a video recorded by the car's FPV camera, produce a new video that shows, on every frame:

- the **lane center** (middle line of the road), drawn in yellow, and
- the **controls** our system would send to the car: **Wheel** and **Speed** (no reverse).

The same detection and controller code is used here, in the simulation, and on the real car.

## 2. Usage

```bash
python src/run_video.py videos/7.mp4               # process a video
python src/run_video.py videos/7.mp4 --show        # also show it live in a window
python src/run_video.py videos/7.mp4 --debug       # also show the detected road area and lines
python src/run_video.py videos/7.mp4 --out results # choose the output folder (default: recordings)
```

Any video size works (tested with 848 x 478 and 1920 x 1080). The input can also be a live stream URL
(`rtsp://...`).

## 3. Output

For an input `videos/7.mp4`, the folder `recordings/7/` contains:

| File           | Content                                                              |
| -------------- | -------------------------------------------------------------------- |
| `original.mp4` | The input video, same frame rate                                     |
| `overlay.mp4`  | The video with the overlay                                           |
| `commands.csv` | One row per frame of the original video: `time, frame, wheel, speed` |

Example of `commands.csv`:

```
time,frame,wheel,speed
0.000,0,67.6,4.0
0.040,1,68.2,8.0
```

## 4. What the Overlay Shows

![Overlay examples](images/overlay_examples.png)

| Element                  | Meaning                                                                      |
| ------------------------ | ---------------------------------------------------------------------------- |
| Yellow line              | Detected lane center (middle of the road)                                    |
| Cyan circle              | Look-ahead point the steering aims at                                        |
| Green arrow              | Steering direction (straight up = 50%)                                       |
| `Wheel: xx%`             | Steering command: 0% = full left, 50% = straight, 100% = full right          |
| `Speed: xx%`             | Throttle command: 0% = stop, 100% = full speed                               |
| `(memory)` / `LINE LOST` | The road was not found in this frame; the last line is used or the car stops |

## 5. How It Works

1. **Lane center** (`src/lane_detection.py`): the road area in front of the car is found by comparing
   every pixel with the road surface (darker things on a bright road, brighter things on a dark road, and
   anything colourful are "not road"). The middle of the road is taken row by row and passes through
   the dashes of the center line where they are visible. Details: `docs/control_loop.md`, section 4.
2. **Controls** (`src/controller.py`): the lane center is converted to metres on the floor, a
   look-ahead point is chosen, and Wheel and Speed are computed with pure pursuit and the speed limits
   described in `docs/control_loop.md`, section 5. On a recorded video the car does not follow our
   commands, so the delay compensation is turned off; the values show what the system would send at
   that moment.
3. **Drawing** (`src/overlay.py`): the line, point, arrow and text are drawn on the original frame.

## 6. Performance

| Video                  | Frames | Processing per frame |
| ---------------------- | -----: | -------------------: |
| Paper track, 848 x 478 |    899 |               4.0 ms |
| Mat track, 1920 x 1080 |    893 |               5.0 ms |

The camera delivers a frame every 40 ms (25 FPS), so the overlay runs in real time with a large margin.

## 7. Limitations

- The supplied videos were driven by hand, sometimes off the track or with the car turned over. In those
  frames there is no road to detect, and the overlay shows `(memory)` or `LINE LOST`.
- On the mat track, several roads are visible at once and the image is often blurred, so the yellow line
  is less steady than on the paper track.

## Authors

**Solution & Implementation:**
**Salman Batheesh** & **Adi Kassem**
