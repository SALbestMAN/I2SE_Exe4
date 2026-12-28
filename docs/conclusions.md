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

Two more drives, both with the warm-up lap before the clock, were also filmed from above:

| Board | Result | Mode | Video |
|---|---:|---|---|
| White | 9.64 laps | Map, 130 / 80, inside the lines | [race_white_track.mp4](../demo/race_white_track.mp4) |
| Pink | 4.79 laps | Map + auto speed, inside the lines | [race_pink_track.mp4](../demo/race_pink_track.mp4) |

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

- Try the warm-up lap on every board and compare the lap counts.
- Test on more boards, above all the dark class mat.

## Authors

**Solution & Implementation:**
**Salman Batheesh** & **Adi Kassem**
