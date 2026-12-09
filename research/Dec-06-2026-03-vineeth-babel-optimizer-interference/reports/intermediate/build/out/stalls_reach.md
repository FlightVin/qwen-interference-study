# Stalls and threshold reach

Stall rule (pre-registered): 8-round blocks; blocks b, b+1 flagged when the mixed run rises by at most 2 points from b to b+1 and trails math only by at least 5 points in both. Sensitivity: 1/3 and 3/7 points. Computed on the common valid horizon of each pair. Blocks are 1-based (block 1 = rounds 1-8).

| optimizer | seed | comparison | rule (rise/gap) | rounds used | flagged pairs (first block) | onset block | duration (blocks) | depth (pts) | recovery block |
|---|---|---|---|---|---|---|---|---|---|
| sgd | 0 | HR vs H | 2/5 | 111 | none | n/a | n/a | n/a | n/a |
| sgd | 0 | HR vs H | 1/3 | 111 | none | n/a | n/a | n/a | n/a |
| sgd | 0 | HR vs H | 3/7 | 111 | none | n/a | n/a | n/a | n/a |
| sgd | 0 | HRsep vs H | n/a | n/a | run absent or no valid rounds | n/a | n/a | n/a | n/a |
| sgd | 1 | HR vs H | n/a | n/a | run absent or no valid rounds | n/a | n/a | n/a | n/a |
| sgd | 1 | HRsep vs H | n/a | n/a | run absent or no valid rounds | n/a | n/a | n/a | n/a |
| adam | 0 | HR vs H | 2/5 | 63 | none | n/a | n/a | n/a | n/a |
| adam | 0 | HR vs H | 1/3 | 63 | none | n/a | n/a | n/a | n/a |
| adam | 0 | HR vs H | 3/7 | 63 | none | n/a | n/a | n/a | n/a |
| adam | 0 | HRsep vs H | 2/5 | 63 | none | n/a | n/a | n/a | n/a |
| adam | 0 | HRsep vs H | 1/3 | 63 | none | n/a | n/a | n/a | n/a |
| adam | 0 | HRsep vs H | 3/7 | 63 | none | n/a | n/a | n/a | n/a |
| adam | 1 | HR vs H | 2/5 | 36 | none | n/a | n/a | n/a | n/a |
| adam | 1 | HR vs H | 1/3 | 36 | none | n/a | n/a | n/a | n/a |
| adam | 1 | HR vs H | 3/7 | 36 | none | n/a | n/a | n/a | n/a |
| adam | 1 | HRsep vs H | 2/5 | 7 | none | n/a | n/a | n/a | n/a |
| adam | 1 | HRsep vs H | 1/3 | 7 | none | n/a | n/a | n/a | n/a |
| adam | 1 | HRsep vs H | 3/7 | 7 | none | n/a | n/a | n/a | n/a |
| soap | 0 | HR vs H | 2/5 | 128 | [10] | 10 | 2 | 7.2 | 13 |
| soap | 0 | HR vs H | 1/3 | 128 | none | n/a | n/a | n/a | n/a |
| soap | 0 | HR vs H | 3/7 | 128 | none | n/a | n/a | n/a | n/a |
| soap | 0 | HRsep vs H | 2/5 | 63 | none | n/a | n/a | n/a | n/a |
| soap | 0 | HRsep vs H | 1/3 | 63 | none | n/a | n/a | n/a | n/a |
| soap | 0 | HRsep vs H | 3/7 | 63 | none | n/a | n/a | n/a | n/a |
| soap | 1 | HR vs H | 2/5 | 48 | none | n/a | n/a | n/a | n/a |
| soap | 1 | HR vs H | 1/3 | 48 | none | n/a | n/a | n/a | n/a |
| soap | 1 | HR vs H | 3/7 | 48 | none | n/a | n/a | n/a | n/a |
| soap | 1 | HRsep vs H | 2/5 | 43 | none | n/a | n/a | n/a | n/a |
| soap | 1 | HRsep vs H | 1/3 | 43 | none | n/a | n/a | n/a | n/a |
| soap | 1 | HRsep vs H | 3/7 | 43 | none | n/a | n/a | n/a | n/a |
| muon | 0 | HR vs H | 2/5 | 118 | none | n/a | n/a | n/a | n/a |
| muon | 0 | HR vs H | 1/3 | 118 | none | n/a | n/a | n/a | n/a |
| muon | 0 | HR vs H | 3/7 | 118 | none | n/a | n/a | n/a | n/a |
| muon | 0 | HRsep vs H | n/a | n/a | run absent or no valid rounds | n/a | n/a | n/a | n/a |
| muon | 1 | HR vs H | 2/5 | 64 | none | n/a | n/a | n/a | n/a |
| muon | 1 | HR vs H | 1/3 | 64 | none | n/a | n/a | n/a | n/a |
| muon | 1 | HR vs H | 3/7 | 64 | none | n/a | n/a | n/a | n/a |
| muon | 1 | HRsep vs H | n/a | n/a | run absent or no valid rounds | n/a | n/a | n/a | n/a |

## Threshold reach (first two consecutive 8-round blocks at or above the threshold)

| run | task | threshold | valid rounds | first block | censored at block |
|---|---|---|---|---|---|
| A-sgd-H-s0 | math | 10% | 111 | n/a | 13 |
| A-sgd-H-s0 | math | 20% | 111 | n/a | 13 |
| A-sgd-H-s1 | math | 10% | 0 | n/a | n/a |
| A-sgd-H-s1 | math | 20% | 0 | n/a | n/a |
| A-sgd-HR-s0 | math | 10% | 128 | n/a | 16 |
| A-sgd-HR-s0 | math | 20% | 128 | n/a | 16 |
| A-sgd-HR-s0 | puzzle | 10% | 128 | 5 | n/a |
| A-sgd-HR-s0 | puzzle | 20% | 128 | 7 | n/a |
| A-sgd-HR-s1 | math | 10% | 80 | n/a | 10 |
| A-sgd-HR-s1 | math | 20% | 80 | n/a | 10 |
| A-sgd-HR-s1 | puzzle | 10% | 80 | 2 | n/a |
| A-sgd-HR-s1 | puzzle | 20% | 80 | 5 | n/a |
| A-sgd-HRsep-s0 | math | 10% | 0 | n/a | n/a |
| A-sgd-HRsep-s0 | math | 20% | 0 | n/a | n/a |
| A-sgd-HRsep-s0 | puzzle | 10% | 0 | n/a | n/a |
| A-sgd-HRsep-s0 | puzzle | 20% | 0 | n/a | n/a |
| A-sgd-HRsep-s1 | math | 10% | 0 | n/a | n/a |
| A-sgd-HRsep-s1 | math | 20% | 0 | n/a | n/a |
| A-sgd-HRsep-s1 | puzzle | 10% | 0 | n/a | n/a |
| A-sgd-HRsep-s1 | puzzle | 20% | 0 | n/a | n/a |
| A-adam-H-s0 | math | 10% | 63 | 4 | n/a |
| A-adam-H-s0 | math | 20% | 63 | n/a | 7 |
| A-adam-H-s1 | math | 10% | 36 | n/a | 4 |
| A-adam-H-s1 | math | 20% | 36 | n/a | 4 |
| A-adam-HR-s0 | math | 10% | 67 | 5 | n/a |
| A-adam-HR-s0 | math | 20% | 67 | n/a | 8 |
| A-adam-HR-s0 | puzzle | 10% | 67 | 2 | n/a |
| A-adam-HR-s0 | puzzle | 20% | 67 | 3 | n/a |
| A-adam-HR-s1 | math | 10% | 128 | 6 | n/a |
| A-adam-HR-s1 | math | 20% | 128 | 10 | n/a |
| A-adam-HR-s1 | puzzle | 10% | 128 | 2 | n/a |
| A-adam-HR-s1 | puzzle | 20% | 128 | 3 | n/a |
| A-adam-HRsep-s0 | math | 10% | 127 | 5 | n/a |
| A-adam-HRsep-s0 | math | 20% | 127 | 9 | n/a |
| A-adam-HRsep-s0 | puzzle | 10% | 127 | 2 | n/a |
| A-adam-HRsep-s0 | puzzle | 20% | 127 | 3 | n/a |
| A-adam-HRsep-s1 | math | 10% | 7 | n/a | 0 |
| A-adam-HRsep-s1 | math | 20% | 7 | n/a | 0 |
| A-adam-HRsep-s1 | puzzle | 10% | 7 | n/a | 0 |
| A-adam-HRsep-s1 | puzzle | 20% | 7 | n/a | 0 |
| A-soap-H-s0 | math | 10% | 128 | 4 | n/a |
| A-soap-H-s0 | math | 20% | 128 | 7 | n/a |
| A-soap-H-s1 | math | 10% | 80 | 3 | n/a |
| A-soap-H-s1 | math | 20% | 80 | 6 | n/a |
| A-soap-HR-s0 | math | 10% | 128 | 5 | n/a |
| A-soap-HR-s0 | math | 20% | 128 | 8 | n/a |
| A-soap-HR-s0 | puzzle | 10% | 128 | 3 | n/a |
| A-soap-HR-s0 | puzzle | 20% | 128 | 3 | n/a |
| A-soap-HR-s1 | math | 10% | 48 | 4 | n/a |
| A-soap-HR-s1 | math | 20% | 48 | n/a | 6 |
| A-soap-HR-s1 | puzzle | 10% | 48 | 2 | n/a |
| A-soap-HR-s1 | puzzle | 20% | 48 | 3 | n/a |
| A-soap-HRsep-s0 | math | 10% | 63 | 4 | n/a |
| A-soap-HRsep-s0 | math | 20% | 63 | 6 | n/a |
| A-soap-HRsep-s0 | puzzle | 10% | 63 | 2 | n/a |
| A-soap-HRsep-s0 | puzzle | 20% | 63 | 3 | n/a |
| A-soap-HRsep-s1 | math | 10% | 43 | 4 | n/a |
| A-soap-HRsep-s1 | math | 20% | 43 | n/a | 5 |
| A-soap-HRsep-s1 | puzzle | 10% | 43 | 2 | n/a |
| A-soap-HRsep-s1 | puzzle | 20% | 43 | 3 | n/a |
| A-muon-H-s0 | math | 10% | 128 | n/a | 16 |
| A-muon-H-s0 | math | 20% | 128 | n/a | 16 |
| A-muon-H-s1 | math | 10% | 128 | 3 | n/a |
| A-muon-H-s1 | math | 20% | 128 | n/a | 16 |
| A-muon-HR-s0 | math | 10% | 118 | 4 | n/a |
| A-muon-HR-s0 | math | 20% | 118 | n/a | 14 |
| A-muon-HR-s0 | puzzle | 10% | 118 | 2 | n/a |
| A-muon-HR-s0 | puzzle | 20% | 118 | 3 | n/a |
| A-muon-HR-s1 | math | 10% | 64 | 2 | n/a |
| A-muon-HR-s1 | math | 20% | 64 | n/a | 8 |
| A-muon-HR-s1 | puzzle | 10% | 64 | 2 | n/a |
| A-muon-HR-s1 | puzzle | 20% | 64 | 2 | n/a |
| A-muon-HRsep-s0 | math | 10% | 0 | n/a | n/a |
| A-muon-HRsep-s0 | math | 20% | 0 | n/a | n/a |
| A-muon-HRsep-s0 | puzzle | 10% | 0 | n/a | n/a |
| A-muon-HRsep-s0 | puzzle | 20% | 0 | n/a | n/a |
| A-muon-HRsep-s1 | math | 10% | 0 | n/a | n/a |
| A-muon-HRsep-s1 | math | 20% | 0 | n/a | n/a |
| A-muon-HRsep-s1 | puzzle | 10% | 0 | n/a | n/a |
| A-muon-HRsep-s1 | puzzle | 20% | 0 | n/a | n/a |
| A-adam-H-s0-rep | math | 10% | 0 | n/a | n/a |
| A-adam-H-s0-rep | math | 20% | 0 | n/a | n/a |
