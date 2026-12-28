# Surroundings Estimation

**Project:** I2SE Exercise 4 - Autonomous RC Car Racing

## 1. Goal

To stay balanced on the road, the car must know where it is between the two solid lines and what comes
next. The program (`src/surroundings.py`) answers these questions with every picture:

| Question | Value |
|----------|-------|
| How far is the middle of the car from the dashed line? | cm, + = right of it |
| How far is it to the left and to the right solid line? | cm |
| Does the car point along the road? | degrees, + = it points to the right |
| What comes next? | Straight, left corner or right corner, and the distance to it |

## 2. How It Works

1. The detector finds the dashes and the solid lines and gives their place on the floor.
2. The camera looks forward, so the road beside the car is not in the picture any more. The program
   remembers the dashes it has just seen and moves them back as the car drives, until they lie under the
   car.
3. A straight line through these points gives the place and the direction of the car on the road.
4. The distance from the dashed line to each solid line is measured whenever that line is visible.
   Boards have slightly different roads. The last value is used while a solid line is out of sight.
5. The visible dashes are followed forward. If they turn more than 25 degrees, a corner is reported.

## 3. How the Car Uses the Road

The steering uses the same line. It tries many ways to turn the wheel and takes the one that stays best on
the road. The cost grows quickly with the distance from the wanted way, so the car is always pulled back.
Before a tight corner the car moves to the outer side on purpose, because it cannot turn that tight from
the middle. The place on the road is therefore not always the middle.

## 4. How Good It Is

Three races were also filmed from above. The car was followed in that video, and its distance from the
dashed line was compared with the estimate.

| Race | Pictures compared | Mean error of the place | Road position known |
|------|-------------------|-------------------------|---------------------|
| White board #1 | 883 | 1.0 cm | 100% of the time |
| Long white board | 1074 | 1.1 cm | 97% of the time |
| Pink board | 1172 | 0.7 cm | 98% of the time |

Notes:

- The road is about 11 cm wide, so an error of 1 cm is small enough to know on which side the car is.
- The distance to a solid line has an additional error: half the road was measured as 5.3 cm on white board
  #1, and the real value is about 5.5 cm.
- Pictures where the car was more than 7 cm from the dashed line were not compared.
- The corner message was checked only by looking at the videos.

## 5. Where to See It

- **Overlay video:** a small road at the bottom left with the car on it.
- **Control window:** the panel "Place on the road".
- **`debug.csv`:** `from_middle_cm`, `to_left_cm`, `to_right_cm`, `angle_deg`, `ahead`.

![Overlay with the place on the road](images/surroundings.png)

See also [Speed and Turning Estimation](speed_and_turn.md).

## Authors

**Solution & Implementation:**
**Salman Batheesh** & **Adi Kassem**
