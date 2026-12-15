# Real-Video Benchmark

Green = labeled middle line, yellow = detected. Error = mean horizontal distance.

| Track | Frames | Found rate | False found | Error (px, median) | Error (cm, median) | Error (cm, 90%) | Good frames (< 3 cm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| paper | 117 | 100% | 100% (9 no-road) | 16.0 | 1.03 | 3.65 | 88% |
| mat | 78 | 100% | 100% (18 no-road) | 16.4 | 1.36 | 9.11 | 73% |
| all | 195 | 100% | 100% (27 no-road) | 16.2 | 1.13 | 6.75 | 83% |
| held-out videos | 73 | 100% | 100% (9 no-road) | 15.6 | 1.06 | 8.23 | 80% |
| tuning videos | 122 | 100% | 100% (18 no-road) | 16.3 | 1.20 | 4.73 | 85% |

Label origin (frames with a road): hand: 20, suggestion edited: 148
Frames where the detector's suggestion was accepted unchanged measure ~0 error by construction;
the 'hand' and 'suggestion edited' frames are the real test.
Error on hand / edited frames only: median 1.13 cm, 90% 6.75 cm, found 100% (168 frames)
Held-out videos: 2026110811251900, 5, 8
