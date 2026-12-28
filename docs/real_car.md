# Real Car: Connection, Measurements and Race

## Overview

| Program | Purpose |
|---|---|
| `python3 run.py check` | First day: connection check and measurements of the car (saved in `car.json`) |
| `python3 run.py car` | Race: the car drives by itself; START / STOP from a phone page |
| `src/car_link.py` | Camera stream in, UDP commands out, heartbeat and watchdog |

The laptop connects to the car's WiFi. The phone connects to the same WiFi and opens the address
that `run.py car` prints (for example `http://172.16.11.2:8000`).

## Hardware Interface

| Item | Value |
|---|---|
| Video | RTSP `rtsp://172.16.11.1/live/ch00_1`, read in a background thread that keeps only the newest frame (low-delay FFmpeg options, buffer of 1) |
| Commands | 16-byte UDP packet to `172.16.11.1:23458`: byte 9 steering, byte 10 throttle, byte 14 checksum (XOR of bytes 9-11) |
| Rate | Every new frame, plus a heartbeat of 20 packets/s |
| Mapping | Wheel 0-100 → steering byte `center ± span` (direction and trim from `car.json`); Speed 0-100 → throttle from the dead zone (`throttle_start`) up to `throttle_max` |

## Safety

The car stops by itself when:

- STOP is pressed on the phone, SPACE or Q on the laptop, or Ctrl+C
- no new camera frame arrives for 0.4 s (the link's watchdog sends "stop")
- the middle line is not seen for about 11 cm of driving. The car then rolls back to look for it, and after six
  tries in a row the race ends
- the race time is over (`--seconds`, default 60 s)
- the program ends for any reason (stop is sent 10 times)

The speed limit is set with the sliders on the page or with `--max-speed`.

## First-Day Measurements (`run.py check`)

| Step | Car | What is measured | Used for |
|---|---|---|---|
| 1. Connection | any | Frame rate, picture size, snapshot | Camera check |
| 2. Directions | lifted | Which byte turns right, which drives forward | Command mapping |
| 3. Dead zone | lifted | Lowest throttle that turns the wheels | Speed mapping |
| 4. Straight trim | floor | Steering byte that drives straight | Command mapping |
| 5. Delay | floor | Time from "go" until the camera sees motion (median of 3, automatic) | Controller delay compensation; simulator delay |
| 6. Turning circle | floor | Circle diameter at full lock (tape) | Simulator steering limit |
| 7. Top speed | floor | Distance in 1.5 s at top throttle (tape) | Speed in m/s for the controller and simulator |
| 8. Manual drive | floor | Keyboard driving, recorded video | New real frames for labeling and testing |

The results are in `simulation.md`, section 6. After the measurements the driving parameters were trained
again (`training.md`).

## Race Output

Every run is recorded in `recordings/car_<date>_<time>/`:

| File | Content |
|---|---|
| `original.mp4` | Lower half of the camera video, one picture per camera frame |
| `overlay.mp4` | The same video with the middle line and Wheel/Speed |
| `commands.csv` | `time, frame, wheel, speed`, one row per camera frame |

## Testing Without the Car

```bash
python3 src/run_car.py --source demo/white/original.mp4 --fake-car --start
```

A recorded video replaces the camera (played at its real speed), and the commands are sent to
this computer instead of the car. This checks the whole loop, the phone page and the recording.
Tested this way: 25 frames/s, valid packets (checksum), STOP and the time limit work, and the
CSV has one row per frame.

## New Track: Pink Board

A third track type was added: a pink board with black side lines and a black dashed middle line.
The simulator has it as style `pink`. The dash check compares a dash's surroundings with the road
colour, not with "colourless", so dashes on a coloured board are accepted.

| Simulator, 8 tracks | Detection: good frames (< 3 cm) | Driving (kidney) |
|---|---:|---:|
| White paper | 86% | 8.21 laps/min, 0 off-road |
| Pink board | 67% | 8.17 laps/min, 0 off-road |

On the pink board, the line far ahead (beyond about 50 cm) is less accurate, but the car still
drove without leaving the road. On the real pink board the car drives up to 5.97 laps in 60 s
(`conclusions.md`).

## Authors

**Solution & Implementation:**
**Salman Batheesh** & **Adi Kassem**
