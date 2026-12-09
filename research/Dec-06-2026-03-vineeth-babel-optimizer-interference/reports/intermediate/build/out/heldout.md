# Held-out evaluation

pass1 = mean success over 64 items x 16 draws (field `pass1`). Round 0 = shared pre-training baseline (boi-A-phase-eval). Values in %. Only evals at or before a run's last valid round are used.

Baseline (round 0): math pass1 4.10, truncation 0.20; puzzle pass1 3.22, truncation 0.20; panel math 13.28, panel puzzle 3.73.

## Held-out sets by eval round

| run | round | math pass1 % | math truncated % | puzzle pass1 % | puzzle truncated % |
|---|---|---|---|---|---|
| A-sgd-H-s0 | 16 | 3.81 | 0.88 | 3.22 | 0.68 |
| A-sgd-H-s0 | 32 | 2.54 | 3.32 | 5.57 | 2.15 |
| A-sgd-H-s0 | 48 | 3.81 | 19.92 | 6.84 | 8.98 |
| A-sgd-H-s0 | 64 | 2.25 | 32.03 | 4.88 | 15.62 |
| A-sgd-HR-s0 | 16 | 5.37 | 1.46 | 4.88 | 0.78 |
| A-sgd-HR-s0 | 32 | 3.52 | 0.98 | 7.62 | 1.17 |
| A-sgd-HR-s0 | 48 | 2.54 | 0.20 | 10.55 | 1.27 |
| A-sgd-HR-s0 | 64 | 1.66 | 1.27 | 16.99 | 12.11 |
| A-sgd-HR-s0 | 80 | 1.86 | 3.71 | 18.65 | 13.87 |
| A-sgd-HR-s1 | 16 | 3.52 | 0.98 | 9.47 | 0.88 |
| A-sgd-HR-s1 | 32 | 4.00 | 1.66 | 19.43 | 1.27 |
| A-sgd-HR-s1 | 48 | 3.03 | 5.57 | 23.24 | 9.08 |
| A-sgd-HR-s1 | 64 | 2.15 | 12.30 | 27.34 | 21.09 |
| A-sgd-HR-s1 | 80 | 1.46 | 51.27 | 15.14 | 52.54 |
| A-adam-HR-s0 | 16 | 7.52 | 0.88 | 19.04 | 0.68 |
| A-adam-HR-s0 | 32 | 8.11 | 4.00 | 31.35 | 0.98 |
| A-adam-HR-s0 | 48 | 11.13 | 8.30 | 41.89 | 1.76 |
| A-adam-HR-s0 | 64 | 13.57 | 11.04 | 38.38 | 4.10 |
| A-adam-HR-s1 | 16 | 5.66 | 0.49 | 13.18 | 1.17 |
| A-adam-HR-s1 | 32 | 6.25 | 2.25 | 22.27 | 1.27 |
| A-adam-HR-s1 | 48 | 6.93 | 4.30 | 31.35 | 8.59 |
| A-adam-HRsep-s0 | 16 | 4.10 | 0.29 | 19.24 | 0.78 |
| A-adam-HRsep-s0 | 32 | 5.37 | 1.46 | 31.15 | 1.46 |
| A-adam-HRsep-s0 | 48 | 7.23 | 4.49 | 40.72 | 8.69 |
| A-soap-H-s0 | 16 | 4.39 | 0.39 | 2.34 | 0.20 |
| A-soap-H-s0 | 32 | 6.64 | 0.29 | 2.15 | 0.29 |
| A-soap-H-s0 | 48 | 5.08 | 1.37 | 1.95 | 0.10 |
| A-soap-H-s0 | 64 | 6.74 | 3.22 | 1.56 | 0.49 |
| A-soap-H-s0 | 80 | 7.62 | 4.20 | 1.17 | 0.78 |
| A-soap-H-s1 | 16 | 6.93 | 1.76 | 4.69 | 0.29 |
| A-soap-H-s1 | 32 | 7.23 | 2.93 | 5.66 | 0.39 |
| A-soap-H-s1 | 48 | 5.96 | 4.49 | 6.74 | 0.29 |
| A-soap-H-s1 | 64 | 7.42 | 7.03 | 5.76 | 0.78 |
| A-soap-H-s1 | 80 | 6.54 | 7.62 | 2.25 | 4.30 |
| A-soap-HR-s0 | 16 | 5.57 | 0.39 | 12.50 | 0.20 |
| A-soap-HR-s0 | 32 | 6.74 | 0.59 | 20.02 | 0.29 |
| A-soap-HR-s0 | 48 | 8.30 | 1.76 | 29.00 | 0.10 |
| A-soap-HR-s1 | 16 | 6.15 | 1.66 | 10.35 | 1.37 |
| A-soap-HR-s1 | 32 | 7.91 | 7.32 | 21.78 | 8.11 |
| A-soap-HR-s1 | 48 | 9.67 | 11.62 | 30.08 | 7.13 |
| A-muon-H-s0 | 16 | 8.01 | 12.79 | 8.20 | 0.98 |
| A-muon-H-s0 | 32 | 4.20 | 7.81 | 5.18 | 4.39 |
| A-muon-H-s0 | 48 | 2.05 | 4.88 | 4.49 | 7.62 |
| A-muon-H-s1 | 16 | 7.62 | 4.79 | 5.96 | 0.49 |
| A-muon-H-s1 | 32 | 6.84 | 29.79 | 7.62 | 1.86 |
| A-muon-H-s1 | 48 | 6.93 | 44.04 | 9.86 | 3.32 |
| A-muon-H-s1 | 64 | 4.00 | 41.11 | 5.47 | 5.27 |
| A-muon-H-s1 | 80 | 2.93 | 46.78 | 4.79 | 3.22 |
| A-muon-H-s1 | 96 | 2.15 | 39.16 | 4.79 | 4.39 |
| A-muon-H-s1 | 112 | 1.86 | 21.29 | 5.96 | 3.81 |
| A-muon-H-s1 | 128 | 1.27 | 13.67 | 4.69 | 6.45 |
| A-muon-HR-s0 | 16 | 4.98 | 0.78 | 18.16 | 0.29 |
| A-muon-HR-s0 | 32 | 4.98 | 4.10 | 23.54 | 1.46 |
| A-muon-HR-s0 | 48 | 4.79 | 11.43 | 26.17 | 4.49 |
| A-muon-HR-s1 | 16 | 5.08 | 2.54 | 29.79 | 1.17 |
| A-muon-HR-s1 | 32 | 6.74 | 13.67 | 38.48 | 11.91 |
| A-muon-HR-s1 | 48 | 4.88 | 28.22 | 31.84 | 32.13 |
| A-muon-HR-s1 | 64 | 4.00 | 36.23 | 26.56 | 36.43 |

## Common panel (64 math + 62 puzzle items, unscreened) at baseline, round 64, round 128

| run | round | panel math pass1 % | panel puzzle pass1 % |
|---|---|---|---|
| baseline | 0 | 13.28 | 3.73 |
| A-sgd-H-s0 | 64 | 5.66 | 5.65 |
| A-sgd-HR-s0 | 64 | 8.79 | 11.49 |
| A-sgd-HR-s1 | 64 | 10.06 | 17.44 |
| A-adam-HR-s0 | 64 | 24.41 | 24.60 |
| A-soap-H-s0 | 64 | 18.55 | 1.61 |
| A-soap-H-s1 | 64 | 17.87 | 4.23 |
| A-muon-H-s1 | 64 | 10.45 | 5.34 |
| A-muon-H-s1 | 128 | 7.23 | 3.53 |
| A-muon-HR-s1 | 64 | 15.23 | 11.29 |
