# Design Decisions

Every decision has a reason and, where possible, a measurement. Ideas that were tried and dropped are
listed too: they cost time, and the next reader should not try them again.

## Decisions in Use

| # | Decision | Reason |
|---|---|---|
| 1 | Steer on the floor, not in the picture | The camera is very low. A line 2 cm to the side looks almost horizontal in the picture, but is a small correction on the floor. |
| 2 | Move the line to where the car is now | A command is visible in the picture only after 0.18 s. At full speed the car drives 13 cm in that time. |
| 3 | The car draws the map in its first lap | No track is stored in the program. Every START begins with an empty map, so an unknown track works in the same way. |
| 4 | The map is drawn again after every lap | The first drawing is not exact, mostly at the place where the lap is closed. |
| 5 | The map only adds what the camera cannot see | The place on the map can be wrong by a few centimetres. The visible line is always right. |
| 6 | Speed is learned for each place of the track | One slow corner should not make the whole lap slow. |
| 7 | Real speed is measured with the camera | The same throttle gives a different speed with a full and an empty battery. |
| 8 | Each board colour keeps its own speeds | The pink board has sharper corners than the car can take at the speed of the white ones. |
| 9 | Recording runs in its own thread | Video encoding in the driving loop would delay every steering command. |
| 10 | Warm-up lap before the race clock (can be switched off) | The lap for drawing the map is slower than the others. With the switch on, the clock and the lap counter start by themselves when the map is ready. The car does not stop in between. |
| 11 | One bad picture does not end the race | An error in one picture counts as a lost picture. After more than five in a row the car stops. |
| 12 | Very wide white road: the drawing is checked before it is used | In six drives on one evening every bad drive had a bad drawing from the first lap. Now the car goes on by the camera until the pictures fit the drawing. If they do not fit after a lap, the lap is drawn again. |
| 13 | Very wide white road: automatic gears | The speed begins low and goes up one gear after every lap inside the lines, and down after a lap that was not. |
| 14 | "Stay inside" can be chosen | On the short white board a wheel touches the solid line when the car is only 2.2 cm beside the middle, and the left hairpin needs about that much. With this choice the car drives slower in corners, learns from the real width of the road, and rolls back a little where a corner does not fit. Without it the car is faster. |
| 15 | Very wide white road: the map holds the wheel only when the dashes are out of sight | In two drives the map held the wheel to the left too long behind the corner in the middle, although the camera already saw the road turn to the right. The car left the road there. |
| 16 | Very wide white road: the map helps only where it fits | When the last pictures do not fit the map, the camera drives alone and a little slower. In recorded drives the pictures fitted in 90% of the good drives and in 60 to 70% of the bad ones. |
| 17 | The warm-up lap is slow, and begins again after leaving the road | It does not count, so it only has to give a good drawing. |
| 18 | Very wide white road: the car learns how far it drives beside the best way | In four recorded drives it was always 1 to 3 cm further out than planned, and more in every lap. Now it aims that much further in, a third more after every lap, 3 cm at most. The way may also use more of the road. |

## Ideas That Were Dropped

| Idea | What happened |
|---|---|
| Wider racing line through the corners of the wide board | Simulator, 60 s drives: 13.4 to 14.1 laps without it, 13.7 to 14.6 with it, but the car left the road up to 2.4 times as often. The gain is not worth it. |
| Learning a steering correction for every single place, on all boards | The car drove less exactly than without it, with full and with smaller corrections. (Decision 18 uses only the wide shape of the mistake, on one board.) |
| Letting the wheel go earlier behind the left hairpin | Better on paper, worse on the real car: it left the corner too fast. |
| A model with a slower steering servo | The measurement behind it was wrong, because the measured turning speed is an average of five pictures. The car became unstable. |
| Going back to an older drawing after a worse lap | Compared on ten recordings: the pictures fitted the map 1 to 6% worse than without it. |
| Following the outside of the road before every corner | Useful in the simulator with a weak steering. On the real boards the plan already finds the best way. |

## Sources of Ideas

- The packet format comes from the starting code of the course (https://github.com/naomital/my-car-control).
- The warm-up lap before the clock was added after reading the public project of another group in the course
  (https://github.com/minion-dog/race-car) and so were the automatic gears and rolling back in a tight corner. Only the ideas were used, the code is our own.

## Authors

**Solution & Implementation:**
**Salman Batheesh** & **Adi Kassem**
