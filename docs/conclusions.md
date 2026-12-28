# Results and Conclusions

## Results on the Real Car

All drives are 60 seconds, without human control. The first lap, in which the car draws the
map, is included if nothing else is written.

| Board | Best result | Mode, speeds (straight / corner) | Recording |
|---|---:|---|---|
| White, short | 9.12 laps | - | `car_20261228_015736` |
| White, short, inside the lines | 8.07 laps | Map + auto speed, 100 / 60 | `car_20261228_040009` |
| White, wide, warm-up lap not included | 11.91 laps | Map, 120 / 80 | `car_20261228_181141` |
| White, long | 12.20 laps | Map, 130 / 120 | `car_20261228_051013` |
| White, long, no crossing | 9.93 laps | Map, 100 / 60 | `car_20261228_033936` |
| Pink | 5.97 laps | Map, 80 / 40 | `car_20261228_043409` |
| Pink, clean | 5.70 laps | Map, 80 / 40 | `car_20261228_043534` |

In the fastest drives the car goes over a side line in a few corners. The clean drives are slower,
so both are listed.

These two drives are from our demo in class, filmed from above. Both have the warm-up lap before the clock:

| Board | Result | Mode | Video |
|---|---:|---|---|
| White | 9.64 laps | Map, 130 / 80, inside the lines | [race_white_track.mp4](../demo/race_white_track.mp4) |
| Pink | 4.79 laps | Map + auto speed, inside the lines | [race_pink_track.mp4](../demo/race_pink_track.mp4) |

## Results of the Whole Framework

| Part | Result | Details |
|---|---|---|
| Line detection on real videos | Error below 3 cm in 79% of 168 labeled pictures, median 1.2 cm | [real_benchmark.md](real_benchmark.md) |
| Simulator, 7 tracks not used for training | 4.88 laps per minute. 3 road departures, all on the class mat | [training.md](training.md) |
| Real car | Up to 12.20 laps in 60 s on white and 5.97 on pink | Tables above |

## What Limits the Car

1. **The turning circle.** At full lock the car turns about 18 degrees to the left and 26 to the right.
   The left hairpin of the short white board is tighter than that, so the car leaves it 3 to 5 cm too wide.
2. **The delay.** 0.18 s pass between a command and its effect in the picture.
3. **The camera.** In a sharp corner the line leaves the picture. The map fills this gap.

## What We Learned

- **The simulator finds mistakes, the car decides.** Some changes won in the simulator and lost on the car.
- **Check the measurement first.** One wrong number for the steering made a whole version undrivable.
- **Change one thing at a time** and keep the last good version. Then a bad change is easy to take back.
- **Slower can be faster.** Finding a lost line again costs more time than a careful corner.
- **Look at the videos.** The lap counter alone does not show where the car leaves the road.

## Next Steps

- Give the simulated car the different turning circles to the left and to the right.
- Test on more boards, above all the dark class mat.

## Authors

**Solution & Implementation:**
**Salman Batheesh** & **Adi Kassem**
