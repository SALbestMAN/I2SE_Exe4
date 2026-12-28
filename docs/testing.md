# Testing Strategy

## Four Levels

| Level | What it answers | How | When |
|---|---|---|---|
| 1. Automatic tests | Does every part still do its job? | `python3 run.py test` (about one minute, no car needed) | Before every commit |
| 2. Recorded drives | Does the program still see and decide the same on real pictures? | `python3 src/run_car.py --source <original.mp4> --fake-car` | After a change in detection, map or controller |
| 3. Simulator | Does a new idea help at all? | Two or more drives with different random noise, one change at a time | Before a change goes to the car |
| 4. Real car | Is it really better? | 60 s on each board, then the videos are watched and measured | Before a version is accepted |

A version is accepted only if the real car is at least as good as before **on every board**. If it is not,
the last good version is restored.

## Automatic Tests

They use only Python, OpenCV and NumPy. The folder `tests/` contains:

| File | What is tested | Requirements |
|---|---|---|
| `test_link.py` | Packet and checksum, steering range on both sides, the car stops when the program hangs | FR-15, FR-16, FR-18, NFR-5 |
| `test_controller.py` | Steers to the line, slows down in bends, stops when the line stays lost, keeps the limits of the map | FR-10 to FR-13 |
| `test_track_map.py` | Empty at START, closed after one lap, length within 10 cm, place kept without a line, best way inside the road, a bad drawing is not used, automatic gears | FR-35, FR-36, FR-37, FR-40, FR-41 |
| `test_race.py` | Clock, laps, lap times, warm-up lap, saved settings | FR-29, FR-37, FR-38 |
| `test_tight_turn.py` | Rolls back only in a corner that is too tight, never too long or too often | FR-39 |
| `test_game.py` | The simulator game: a race ends and is saved, keys drive the car, pause, the page gets its files and nothing outside its folder | - |
| `test_lap.py` | One lap in the simulator in less than 60 s without leaving the road | FR-3, NFR-4 |
| `test_whole_program.py` | The real program with a video as camera: three recordings that belong together, end of the race, bad pictures | FR-2, FR-17, FR-26, FR-27 |

## Do the Tests Find Mistakes?

A test that never fails is worth nothing. `python3 tests/planted_mistakes.py` puts one mistake at a time into a
temporary copy of the program, for example a wrong checksum or a clock that runs during the warm-up lap, and
runs the tests on it. All 11 mistakes are found.

Two other planted mistakes were not found at first. Both showed that the program corrects them by itself: it
measures the turning error of the odometry when the lap is closed, and at low speed the steering plan
replaces the simple aim. They were replaced by two mistakes that matter.

## Tests on the Real Car

For each board: put the car on the dashed line, press START, do not touch anything for 60 s. Then note:

1. Laps in 60 s (window, checked with the video).
2. How often and where a wheel crosses a side line (overlay video).
3. If the car swings on the straights (steering values in `commands.csv`).
4. If the line was lost (`debug.csv`, column `seen`).

| Safety test | Expected |
|---|---|
| Press STOP while driving | The car stops at once |
| Lift the car off the board | The car stops, no wheel keeps turning |
| Close the program while driving | The car stops |
| Switch the WiFi off while driving | The car stops in less than half a second |

## Authors

**Solution & Implementation:**
**Salman Batheesh** & **Adi Kassem**
