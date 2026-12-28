# Speed and Turning Estimation

**Project:** I2SE Exercise 4 - Autonomous RC Car Racing

## 1. Goal

The car sends only video. It has no speed sensor and no gyroscope. The program therefore estimates two
values from the pictures:

| Value | Unit | Used for |
|-------|------|----------|
| Real speed | cm/s | Holding the wanted speed, predicting where the car is now |
| Turning | degrees/s, + = right | Drawing the track map, following the line between pictures |

The Speed command (0-100%) only says how fast the car *should* drive. The real speed also depends on the
battery, the paper and the corner.

## 2. How It Works

**Movement between two pictures** (`src/odometry.py`)

1. The floor in front of the car is redrawn as a small map seen from above, using the camera model.
2. Points of this map are searched again in the next picture (optical flow).
3. The rotation and the shift that fit most points are the movement of the car. Points that do not fit
   are ignored (RANSAC).
4. The far part of the picture gives a second value for the turning. It is used when the floor is blurred.

**Speed** (`src/speed_keeper.py`)

The measured speed is about 0.2 s old, because the video arrives late. A small model of the motor
predicts the speed until now, and every new measurement corrects the model.

**Turning**

The turning is measured too small, so the shown value is multiplied by 1.10. It is the mean of the last
5 pictures (0.2 s).

## 3. How Good It Is

Three races were also filmed from above with a phone. The car was followed in that video, which gives its
true speed and turning.

| Race | True mean speed | Estimated mean speed | Mean speed error | True mean turning | Mean turning error | Correlation of turning |
|------|------|------|------|------|------|------|
| White board #1 | 36 cm/s | 36 cm/s | 5 cm/s | 88 deg/s | 15 deg/s | 0.96 |
| Long white board | 59 cm/s | 63 cm/s | 6 cm/s | 86 deg/s | 16 deg/s | 0.97 |
| Pink board | 23 cm/s | 32 cm/s | 9 cm/s | 57 deg/s | 21 deg/s | 0.90 |

![Speed and turning, long white board](images/speed_and_turn.png)

Notes:

- The turning follows the real movement closely on all three boards.
- The speed is good on white. On pink it is about 9 cm/s too high.
- Both estimates were averaged over 9 pictures for this comparison. The two videos were aligned in time by
  the turning.
- The factor 1.10 was chosen with these same races, so a new race may show a slightly larger error.
- The phone measurement is not perfect either. Parts where the car was not found were left out.

## 4. Where to See It

| Place | Speed | Turning |
|-------|-------|---------|
| `overlay.mp4` | `Real: 45 cm/s` | `Turn: 80 deg/s right` |
| `debug.csv` | `real_cm_s` | `turn_deg_s` |
| Control window | Real speed | Turning |

`commands.csv` keeps the format of the assignment: time, frame, wheel, speed.

## Authors

**Solution & Implementation:**
**Salman Batheesh** & **Adi Kassem**
