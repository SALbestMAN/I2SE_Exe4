# Real-Video Benchmark

Green = labeled middle line, yellow = detected. Error = mean horizontal distance.

| Track | Frames | Found rate | False found | Error (px, median) | Error (cm, median) | Error (cm, 90%) | Good frames (< 3 cm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| paper | 117 | 100% | 100% (9 no-road) | 24.4 | 2.20 | 8.00 | 62% |
| mat | 78 | 100% | 100% (18 no-road) | 68.4 | 5.20 | 12.36 | 40% |
| all | 195 | 100% | 100% (27 no-road) | 30.9 | 2.77 | 11.33 | 54% |

Label origin (frames with a road): hand: 20, suggestion edited: 148
Frames where the detector's suggestion was accepted unchanged measure ~0 error by construction;
the 'hand' and 'suggestion edited' frames are the real test.
Error on hand / edited frames only: median 2.77 cm, 90% 11.33 cm, found 100% (168 frames)
