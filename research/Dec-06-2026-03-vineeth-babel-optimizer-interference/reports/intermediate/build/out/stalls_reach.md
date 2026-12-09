# Stalls and threshold reach

Stall rule (pre-registered): 8-round blocks; blocks b, b+1 flagged when the mixed run rises by at most 2 points from b to b+1 and trails math only by at least 5 points in both. Sensitivity: 1/3 and 3/7 points. Computed on the common valid horizon of each pair. Blocks are 1-based (block 1 = rounds 1-8).

| optimizer | seed | comparison | rule (rise/gap) | rounds used | flagged pairs (first block) | onset block | duration (blocks) | depth (pts) | recovery block |
|---|---|---|---|---|---|---|---|---|---|
| sgd | 0 | HR vs H | 2/5 | 105 | none | n/a | n/a | n/a | n/a |
| sgd | 0 | HR vs H | 1/3 | 105 | none | n/a | n/a | n/a | n/a |
| sgd | 0 | HR vs H | 3/7 | 105 | none | n/a | n/a | n/a | n/a |
| sgd | 0 | HRsep vs H | n/a | n/a | run absent or no valid rounds | n/a | n/a | n/a | n/a |
| sgd | 1 | HR vs H | n/a | n/a | run absent or no valid rounds | n/a | n/a | n/a | n/a |
| sgd | 1 | HRsep vs H | n/a | n/a | run absent or no valid rounds | n/a | n/a | n/a | n/a |
| adam | 0 | HR vs H | n/a | n/a | run absent or no valid rounds | n/a | n/a | n/a | n/a |
| adam | 0 | HRsep vs H | n/a | n/a | run absent or no valid rounds | n/a | n/a | n/a | n/a |
| adam | 1 | HR vs H | n/a | n/a | run absent or no valid rounds | n/a | n/a | n/a | n/a |
| adam | 1 | HRsep vs H | n/a | n/a | run absent or no valid rounds | n/a | n/a | n/a | n/a |
| soap | 0 | HR vs H | 2/5 | 109 | [10] | 10 | 2 | 7.2 | 13 |
| soap | 0 | HR vs H | 1/3 | 109 | none | n/a | n/a | n/a | n/a |
| soap | 0 | HR vs H | 3/7 | 109 | none | n/a | n/a | n/a | n/a |
| soap | 0 | HRsep vs H | 2/5 | 32 | none | n/a | n/a | n/a | n/a |
| soap | 0 | HRsep vs H | 1/3 | 32 | none | n/a | n/a | n/a | n/a |
| soap | 0 | HRsep vs H | 3/7 | 32 | none | n/a | n/a | n/a | n/a |
| soap | 1 | HR vs H | 2/5 | 48 | none | n/a | n/a | n/a | n/a |
| soap | 1 | HR vs H | 1/3 | 48 | none | n/a | n/a | n/a | n/a |
| soap | 1 | HR vs H | 3/7 | 48 | none | n/a | n/a | n/a | n/a |
| soap | 1 | HRsep vs H | 2/5 | 3 | none | n/a | n/a | n/a | n/a |
| soap | 1 | HRsep vs H | 1/3 | 3 | none | n/a | n/a | n/a | n/a |
| soap | 1 | HRsep vs H | 3/7 | 3 | none | n/a | n/a | n/a | n/a |
| muon | 0 | HR vs H | 2/5 | 95 | none | n/a | n/a | n/a | n/a |
| muon | 0 | HR vs H | 1/3 | 95 | none | n/a | n/a | n/a | n/a |
| muon | 0 | HR vs H | 3/7 | 95 | none | n/a | n/a | n/a | n/a |
| muon | 0 | HRsep vs H | n/a | n/a | run absent or no valid rounds | n/a | n/a | n/a | n/a |
| muon | 1 | HR vs H | 2/5 | 64 | none | n/a | n/a | n/a | n/a |
| muon | 1 | HR vs H | 1/3 | 64 | none | n/a | n/a | n/a | n/a |
| muon | 1 | HR vs H | 3/7 | 64 | none | n/a | n/a | n/a | n/a |
| muon | 1 | HRsep vs H | n/a | n/a | run absent or no valid rounds | n/a | n/a | n/a | n/a |

## Threshold reach (first two consecutive 8-round blocks at or above the threshold)

| run | task | threshold | valid rounds | first block | censored at block |
|---|---|---|---|---|---|
| A-sgd-H-s0 | math | 10% | 105 | n/a | 13 |
| A-sgd-H-s0 | math | 20% | 105 | n/a | 13 |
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
| A-adam-H-s0 | math | 10% | 0 | n/a | n/a |
| A-adam-H-s0 | math | 20% | 0 | n/a | n/a |
| A-adam-H-s1 | math | 10% | 0 | n/a | n/a |
| A-adam-H-s1 | math | 20% | 0 | n/a | n/a |
| A-adam-HR-s0 | math | 10% | 64 | 5 | n/a |
| A-adam-HR-s0 | math | 20% | 64 | n/a | 8 |
| A-adam-HR-s0 | puzzle | 10% | 64 | 2 | n/a |
| A-adam-HR-s0 | puzzle | 20% | 64 | 3 | n/a |
| A-adam-HR-s1 | math | 10% | 111 | 6 | n/a |
| A-adam-HR-s1 | math | 20% | 111 | 10 | n/a |
| A-adam-HR-s1 | puzzle | 10% | 111 | 2 | n/a |
| A-adam-HR-s1 | puzzle | 20% | 111 | 3 | n/a |
| A-adam-HRsep-s0 | math | 10% | 99 | 5 | n/a |
| A-adam-HRsep-s0 | math | 20% | 99 | 9 | n/a |
| A-adam-HRsep-s0 | puzzle | 10% | 99 | 2 | n/a |
| A-adam-HRsep-s0 | puzzle | 20% | 99 | 3 | n/a |
| A-adam-HRsep-s1 | math | 10% | 0 | n/a | n/a |
| A-adam-HRsep-s1 | math | 20% | 0 | n/a | n/a |
| A-adam-HRsep-s1 | puzzle | 10% | 0 | n/a | n/a |
| A-adam-HRsep-s1 | puzzle | 20% | 0 | n/a | n/a |
| A-soap-H-s0 | math | 10% | 128 | 4 | n/a |
| A-soap-H-s0 | math | 20% | 128 | 7 | n/a |
| A-soap-H-s1 | math | 10% | 80 | 3 | n/a |
| A-soap-H-s1 | math | 20% | 80 | 6 | n/a |
| A-soap-HR-s0 | math | 10% | 109 | 5 | n/a |
| A-soap-HR-s0 | math | 20% | 109 | 8 | n/a |
| A-soap-HR-s0 | puzzle | 10% | 109 | 3 | n/a |
| A-soap-HR-s0 | puzzle | 20% | 109 | 3 | n/a |
| A-soap-HR-s1 | math | 10% | 48 | 4 | n/a |
| A-soap-HR-s1 | math | 20% | 48 | n/a | 6 |
| A-soap-HR-s1 | puzzle | 10% | 48 | 2 | n/a |
| A-soap-HR-s1 | puzzle | 20% | 48 | 3 | n/a |
| A-soap-HRsep-s0 | math | 10% | 32 | n/a | 4 |
| A-soap-HRsep-s0 | math | 20% | 32 | n/a | 4 |
| A-soap-HRsep-s0 | puzzle | 10% | 32 | 2 | n/a |
| A-soap-HRsep-s0 | puzzle | 20% | 32 | 3 | n/a |
| A-soap-HRsep-s1 | math | 10% | 3 | n/a | 0 |
| A-soap-HRsep-s1 | math | 20% | 3 | n/a | 0 |
| A-soap-HRsep-s1 | puzzle | 10% | 3 | n/a | 0 |
| A-soap-HRsep-s1 | puzzle | 20% | 3 | n/a | 0 |
| A-muon-H-s0 | math | 10% | 103 | n/a | 12 |
| A-muon-H-s0 | math | 20% | 103 | n/a | 12 |
| A-muon-H-s1 | math | 10% | 128 | 3 | n/a |
| A-muon-H-s1 | math | 20% | 128 | n/a | 16 |
| A-muon-HR-s0 | math | 10% | 95 | 4 | n/a |
| A-muon-HR-s0 | math | 20% | 95 | n/a | 11 |
| A-muon-HR-s0 | puzzle | 10% | 95 | 2 | n/a |
| A-muon-HR-s0 | puzzle | 20% | 95 | 3 | n/a |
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
