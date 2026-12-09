# Coverage (export 2026-12-09T03:09:24Z)

Valid rounds = last round of the contiguous logged prefix, capped by build/validity.json (rounds after a run's last committed checkpoint are dropped; they will be recomputed). Only valid rounds, steps, groups and evals are used anywhere in this build.

| run | optimizer | condition | seed | status | logged rounds | valid rounds | dropped | last held-out eval | valid steps |
|---|---|---|---|---|---|---|---|---|---|
| A-sgd-H-s0 | sgd | H | 0 | incomplete | 65 | 65 | 0 | 64 | 260 |
| A-sgd-H-s1 | sgd | H | 1 | not started (absent from export) | 0 | 0 | 0 | n/a | 0 |
| A-sgd-HR-s0 | sgd | HR | 0 | incomplete | 83 | 83 | 0 | 80 | 332 |
| A-sgd-HR-s1 | sgd | HR | 1 | incomplete | 86 | 80 | 6 | 80 | 320 |
| A-sgd-HRsep-s0 | sgd | HRsep | 0 | not started (absent from export) | 0 | 0 | 0 | n/a | 0 |
| A-sgd-HRsep-s1 | sgd | HRsep | 1 | not started (absent from export) | 0 | 0 | 0 | n/a | 0 |
| A-adam-H-s0 | adam | H | 0 | not started (absent from export) | 0 | 0 | 0 | n/a | 0 |
| A-adam-H-s1 | adam | H | 1 | no valid rounds | 11 | 0 | 11 | n/a | 0 |
| A-adam-HR-s0 | adam | HR | 0 | incomplete | 80 | 64 | 16 | 64 | 256 |
| A-adam-HR-s1 | adam | HR | 1 | incomplete | 63 | 63 | 0 | 48 | 252 |
| A-adam-HRsep-s0 | adam | HRsep | 0 | incomplete | 58 | 58 | 0 | 48 | 232 |
| A-adam-HRsep-s1 | adam | HRsep | 1 | no valid rounds | 64 | 0 | 64 | n/a | 0 |
| A-soap-H-s0 | soap | H | 0 | incomplete | 91 | 91 | 0 | 80 | 364 |
| A-soap-H-s1 | soap | H | 1 | incomplete | 96 | 80 | 16 | 80 | 320 |
| A-soap-HR-s0 | soap | HR | 0 | incomplete | 63 | 63 | 0 | 48 | 252 |
| A-soap-HR-s1 | soap | HR | 1 | incomplete | 64 | 48 | 16 | 48 | 192 |
| A-soap-HRsep-s0 | soap | HRsep | 0 | not started (absent from export) | 0 | 0 | 0 | n/a | 0 |
| A-soap-HRsep-s1 | soap | HRsep | 1 | not started (absent from export) | 0 | 0 | 0 | n/a | 0 |
| A-muon-H-s0 | muon | H | 0 | incomplete | 63 | 63 | 0 | 48 | 252 |
| A-muon-H-s1 | muon | H | 1 | DONE | 128 | 128 | 0 | 128 | 512 |
| A-muon-HR-s0 | muon | HR | 0 | incomplete | 62 | 62 | 0 | 48 | 248 |
| A-muon-HR-s1 | muon | HR | 1 | incomplete | 80 | 64 | 16 | 64 | 256 |
| A-muon-HRsep-s0 | muon | HRsep | 0 | not started (absent from export) | 0 | 0 | 0 | n/a | 0 |
| A-muon-HRsep-s1 | muon | HRsep | 1 | not started (absent from export) | 0 | 0 | 0 | n/a | 0 |
| A-adam-H-s0-rep | adam | H | 0 | not started (absent from export) | 0 | 0 | 0 | n/a | 0 |
