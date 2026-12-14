# Real-Video Benchmark

Green = labeled middle line, yellow = detected. Error = mean horizontal distance.

| Track | Frames | Found rate | False found | Error (px, median) | Error (cm, median) | Error (cm, 90%) | Good frames (< 3 cm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| paper | 117 | 100% | 100% (9 no-road) | 16.7 | 1.12 | 3.88 | 85% |
| mat | 78 | 100% | 100% (18 no-road) | 18.6 | 1.47 | 11.05 | 67% |
| all | 195 | 100% | 100% (27 no-road) | 17.3 | 1.26 | 8.07 | 79% |
| held-out videos | 73 | 100% | 100% (9 no-road) | 22.1 | 1.40 | 8.45 | 69% |
| tuning videos | 122 | 100% | 100% (18 no-road) | 16.3 | 1.04 | 4.38 | 85% |

Label origin (frames with a road): hand: 20, suggestion edited: 148
Frames where the detector's suggestion was accepted unchanged measure ~0 error by construction;
the 'hand' and 'suggestion edited' frames are the real test.
Error on hand / edited frames only: median 1.26 cm, 90% 8.07 cm, found 100% (168 frames)
Held-out videos: 2026110811251900, 5, 8
