# Real-Video Benchmark

Green = labeled middle line, yellow = detected. Error = mean horizontal distance.

| Track | Frames | Found rate | False found | Error (px, median) | Error (cm, median) | Error (cm, 90%) | Good frames (< 3 cm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| paper | 117 | 100% | 100% (9 no-road) | 16.3 | 1.08 | 4.22 | 83% |
| mat | 78 | 100% | 100% (18 no-road) | 15.9 | 1.42 | 9.17 | 70% |
| all | 195 | 100% | 100% (27 no-road) | 16.3 | 1.18 | 7.35 | 79% |
| held-out videos | 73 | 100% | 100% (9 no-road) | 16.5 | 1.13 | 8.46 | 72% |
| tuning videos | 122 | 100% | 100% (18 no-road) | 15.9 | 1.24 | 5.28 | 83% |

Label origin (frames with a road): hand: 20, suggestion edited: 148
Frames where the detector's suggestion was accepted unchanged measure ~0 error by construction;
the 'hand' and 'suggestion edited' frames are the real test.
Error on hand / edited frames only: median 1.18 cm, 90% 7.35 cm, found 100% (168 frames)
Held-out videos: 2026110811251900, 5, 8
