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
| adam | 0 | HR vs H | 2/5 | 128 | [7, 9, 15] | 7 | 4 | 7.0 | 11 |
| adam | 0 | HR vs H | 1/3 | 128 | [7, 12, 15] | 7 | 2 | 7.0 | 11 |
| adam | 0 | HR vs H | 3/7 | 128 | none | n/a | n/a | n/a | n/a |
| adam | 0 | HRsep vs H | 2/5 | 128 | [12, 13, 15] | 12 | 5 | 12.9 | not observed |
| adam | 0 | HRsep vs H | 1/3 | 128 | [7, 11, 12, 13, 15] | 7 | 2 | 12.9 | 10 |
| adam | 0 | HRsep vs H | 3/7 | 128 | [12, 13, 15] | 12 | 5 | 12.9 | not observed |
| adam | 1 | HR vs H | 2/5 | 128 | [4, 6, 10] | 4 | 4 | 10.2 | 12 |
| adam | 1 | HR vs H | 1/3 | 128 | [10] | 10 | 2 | 6.3 | 12 |
| adam | 1 | HR vs H | 3/7 | 128 | [5, 6, 7, 8] | 5 | 5 | 11.5 | 10 |
| adam | 1 | HRsep vs H | 2/5 | 128 | none | n/a | n/a | n/a | n/a |
| adam | 1 | HRsep vs H | 1/3 | 128 | none | n/a | n/a | n/a | n/a |
| adam | 1 | HRsep vs H | 3/7 | 128 | none | n/a | n/a | n/a | n/a |
| soap | 0 | HR vs H | 2/5 | 128 | [10] | 10 | 2 | 7.2 | 13 |
| soap | 0 | HR vs H | 1/3 | 128 | none | n/a | n/a | n/a | n/a |
| soap | 0 | HR vs H | 3/7 | 128 | none | n/a | n/a | n/a | n/a |
| soap | 0 | HRsep vs H | 2/5 | 128 | none | n/a | n/a | n/a | n/a |
| soap | 0 | HRsep vs H | 1/3 | 128 | none | n/a | n/a | n/a | n/a |
| soap | 0 | HRsep vs H | 3/7 | 128 | none | n/a | n/a | n/a | n/a |
| soap | 1 | HR vs H | 2/5 | 128 | none | n/a | n/a | n/a | n/a |
| soap | 1 | HR vs H | 1/3 | 128 | none | n/a | n/a | n/a | n/a |
| soap | 1 | HR vs H | 3/7 | 128 | none | n/a | n/a | n/a | n/a |
| soap | 1 | HRsep vs H | 2/5 | 128 | none | n/a | n/a | n/a | n/a |
| soap | 1 | HRsep vs H | 1/3 | 128 | none | n/a | n/a | n/a | n/a |
| soap | 1 | HRsep vs H | 3/7 | 128 | none | n/a | n/a | n/a | n/a |
| muon | 0 | HR vs H | 2/5 | 128 | none | n/a | n/a | n/a | n/a |
| muon | 0 | HR vs H | 1/3 | 128 | none | n/a | n/a | n/a | n/a |
| muon | 0 | HR vs H | 3/7 | 128 | none | n/a | n/a | n/a | n/a |
| muon | 0 | HRsep vs H | 2/5 | 128 | [8, 9, 10, 15] | 8 | 4 | 8.8 | 12 |
| muon | 0 | HRsep vs H | 1/3 | 128 | [7, 8, 9, 10, 11, 12, 15] | 7 | 7 | 8.8 | 14 |
| muon | 0 | HRsep vs H | 3/7 | 128 | none | n/a | n/a | n/a | n/a |
| muon | 1 | HR vs H | 2/5 | 128 | none | n/a | n/a | n/a | n/a |
| muon | 1 | HR vs H | 1/3 | 128 | none | n/a | n/a | n/a | n/a |
| muon | 1 | HR vs H | 3/7 | 128 | none | n/a | n/a | n/a | n/a |
| muon | 1 | HRsep vs H | 2/5 | 128 | [11, 12, 13, 14, 15] | 11 | 6 | 8.4 | not observed |
| muon | 1 | HRsep vs H | 1/3 | 128 | [10, 11, 12, 13, 14, 15] | 10 | 7 | 8.4 | not observed |
| muon | 1 | HRsep vs H | 3/7 | 128 | [14] | 14 | 2 | 7.6 | 16 |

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
| A-adam-H-s0 | math | 10% | 128 | 4 | n/a |
| A-adam-H-s0 | math | 20% | 128 | 7 | n/a |
| A-adam-H-s1 | math | 10% | 128 | 4 | n/a |
| A-adam-H-s1 | math | 20% | 128 | 7 | n/a |
| A-adam-HR-s0 | math | 10% | 128 | 5 | n/a |
| A-adam-HR-s0 | math | 20% | 128 | 10 | n/a |
| A-adam-HR-s0 | puzzle | 10% | 128 | 2 | n/a |
| A-adam-HR-s0 | puzzle | 20% | 128 | 3 | n/a |
| A-adam-HR-s1 | math | 10% | 128 | 6 | n/a |
| A-adam-HR-s1 | math | 20% | 128 | 10 | n/a |
| A-adam-HR-s1 | puzzle | 10% | 128 | 2 | n/a |
| A-adam-HR-s1 | puzzle | 20% | 128 | 3 | n/a |
| A-adam-HRsep-s0 | math | 10% | 128 | 5 | n/a |
| A-adam-HRsep-s0 | math | 20% | 128 | 9 | n/a |
| A-adam-HRsep-s0 | puzzle | 10% | 128 | 2 | n/a |
| A-adam-HRsep-s0 | puzzle | 20% | 128 | 3 | n/a |
| A-adam-HRsep-s1 | math | 10% | 128 | 3 | n/a |
| A-adam-HRsep-s1 | math | 20% | 128 | 7 | n/a |
| A-adam-HRsep-s1 | puzzle | 10% | 128 | 2 | n/a |
| A-adam-HRsep-s1 | puzzle | 20% | 128 | 3 | n/a |
| A-soap-H-s0 | math | 10% | 128 | 4 | n/a |
| A-soap-H-s0 | math | 20% | 128 | 7 | n/a |
| A-soap-H-s1 | math | 10% | 128 | 3 | n/a |
| A-soap-H-s1 | math | 20% | 128 | 6 | n/a |
| A-soap-HR-s0 | math | 10% | 128 | 5 | n/a |
| A-soap-HR-s0 | math | 20% | 128 | 8 | n/a |
| A-soap-HR-s0 | puzzle | 10% | 128 | 3 | n/a |
| A-soap-HR-s0 | puzzle | 20% | 128 | 3 | n/a |
| A-soap-HR-s1 | math | 10% | 128 | 4 | n/a |
| A-soap-HR-s1 | math | 20% | 128 | 6 | n/a |
| A-soap-HR-s1 | puzzle | 10% | 128 | 2 | n/a |
| A-soap-HR-s1 | puzzle | 20% | 128 | 3 | n/a |
| A-soap-HRsep-s0 | math | 10% | 128 | 4 | n/a |
| A-soap-HRsep-s0 | math | 20% | 128 | 6 | n/a |
| A-soap-HRsep-s0 | puzzle | 10% | 128 | 2 | n/a |
| A-soap-HRsep-s0 | puzzle | 20% | 128 | 3 | n/a |
| A-soap-HRsep-s1 | math | 10% | 128 | 3 | n/a |
| A-soap-HRsep-s1 | math | 20% | 128 | 6 | n/a |
| A-soap-HRsep-s1 | puzzle | 10% | 128 | 3 | n/a |
| A-soap-HRsep-s1 | puzzle | 20% | 128 | 5 | n/a |
| A-muon-H-s0 | math | 10% | 128 | n/a | 16 |
| A-muon-H-s0 | math | 20% | 128 | n/a | 16 |
| A-muon-H-s1 | math | 10% | 128 | 3 | n/a |
| A-muon-H-s1 | math | 20% | 128 | n/a | 16 |
| A-muon-HR-s0 | math | 10% | 128 | 4 | n/a |
| A-muon-HR-s0 | math | 20% | 128 | n/a | 16 |
| A-muon-HR-s0 | puzzle | 10% | 128 | 2 | n/a |
| A-muon-HR-s0 | puzzle | 20% | 128 | 3 | n/a |
| A-muon-HR-s1 | math | 10% | 128 | 2 | n/a |
| A-muon-HR-s1 | math | 20% | 128 | n/a | 16 |
| A-muon-HR-s1 | puzzle | 10% | 128 | 2 | n/a |
| A-muon-HR-s1 | puzzle | 20% | 128 | 2 | n/a |
| A-muon-HRsep-s0 | math | 10% | 128 | 4 | n/a |
| A-muon-HRsep-s0 | math | 20% | 128 | n/a | 16 |
| A-muon-HRsep-s0 | puzzle | 10% | 128 | 2 | n/a |
| A-muon-HRsep-s0 | puzzle | 20% | 128 | 2 | n/a |
| A-muon-HRsep-s1 | math | 10% | 128 | 3 | n/a |
| A-muon-HRsep-s1 | math | 20% | 128 | n/a | 16 |
| A-muon-HRsep-s1 | puzzle | 10% | 128 | 2 | n/a |
| A-muon-HRsep-s1 | puzzle | 20% | 128 | 2 | n/a |
| A-adam-H-s0-rep | math | 10% | 128 | 3 | n/a |
| A-adam-H-s0-rep | math | 20% | 128 | 6 | n/a |
