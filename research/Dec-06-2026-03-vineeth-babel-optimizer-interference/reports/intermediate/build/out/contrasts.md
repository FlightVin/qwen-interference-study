# Paired contrasts on math success per round (percentage points)

Effect = mean over rounds 1..R of (condition - reference). Negative = condition lower. Interval = 95% moving-block bootstrap over rounds (block 8, 2000 resamples, fixed seed) within one run pair: it reflects only within-run round-to-round noise, not seed-to-seed variation. Only two seeds exist. n/a = not computable (reason given).

## Rounds 1-64 (pre-registered)

| optimizer | contrast | seed | R | effect (pts) | 95% interval | seed 0, seed 1 at this R (mean rows) | note |
|---|---|---|---|---|---|---|---|
| sgd | interference (HR - H) | 0 | 64 | -1.95 | [-2.64, -1.37] |  |  |
| sgd | interference (HR - H) | 1 | 64 | n/a |  |  | reference run absent from export (no data yet) |
| sgd | interference (HR - H) | mean | n/a | n/a |  |  | 1 of 2 seeds available; no seed mean |
| sgd | intervention (HRsep - HR) | 0 | 64 | n/a |  |  | condition run absent from export (no data yet) |
| sgd | intervention (HRsep - HR) | 1 | 64 | n/a |  |  | condition run absent from export (no data yet) |
| sgd | intervention (HRsep - HR) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |
| sgd | residual (HRsep - H) | 0 | 64 | n/a |  |  | condition run absent from export (no data yet) |
| sgd | residual (HRsep - H) | 1 | 64 | n/a |  |  | condition run and reference run absent from export (no data yet) |
| sgd | residual (HRsep - H) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |
| adam | interference (HR - H) | 0 | 64 | -1.51 | [-3.46, 0.16] |  |  |
| adam | interference (HR - H) | 1 | 64 | -5.92 | [-8.69, -2.87] |  |  |
| adam | interference (HR - H) | mean | 64 | -3.72 | [-5.45, -1.88] | -1.51, -5.92 |  |
| adam | intervention (HRsep - HR) | 0 | 64 | 0.95 | [-0.10, 2.29] |  |  |
| adam | intervention (HRsep - HR) | 1 | 64 | 6.69 | [3.69, 9.56] |  |  |
| adam | intervention (HRsep - HR) | mean | 64 | 3.82 | [2.23, 5.51] | 0.95, 6.69 |  |
| adam | residual (HRsep - H) | 0 | 64 | -0.56 | [-1.89, 0.98] |  |  |
| adam | residual (HRsep - H) | 1 | 64 | 0.77 | [-0.40, 1.79] |  |  |
| adam | residual (HRsep - H) | mean | 64 | 0.10 | [-0.71, 1.08] | -0.56, 0.77 |  |
| soap | interference (HR - H) | 0 | 64 | -1.76 | [-3.27, -0.45] |  |  |
| soap | interference (HR - H) | 1 | 64 | 0.38 | [-1.27, 1.59] |  |  |
| soap | interference (HR - H) | mean | 64 | -0.69 | [-1.87, 0.16] | -1.76, 0.38 |  |
| soap | intervention (HRsep - HR) | 0 | 64 | 4.85 | [2.87, 6.98] |  |  |
| soap | intervention (HRsep - HR) | 1 | 64 | -0.22 | [-1.22, 1.17] |  |  |
| soap | intervention (HRsep - HR) | mean | 64 | 2.31 | [1.24, 3.59] | 4.85, -0.22 |  |
| soap | residual (HRsep - H) | 0 | 64 | 3.09 | [1.73, 4.91] |  |  |
| soap | residual (HRsep - H) | 1 | 64 | 0.16 | [-0.72, 1.18] |  |  |
| soap | residual (HRsep - H) | mean | 64 | 1.62 | [0.79, 2.64] | 3.09, 0.16 |  |
| muon | interference (HR - H) | 0 | 64 | 2.87 | [0.24, 5.47] |  |  |
| muon | interference (HR - H) | 1 | 64 | 4.66 | [2.97, 6.79] |  |  |
| muon | interference (HR - H) | mean | 64 | 3.77 | [2.18, 5.38] | 2.87, 4.66 |  |
| muon | intervention (HRsep - HR) | 0 | 64 | -4.00 | [-7.01, -0.59] |  |  |
| muon | intervention (HRsep - HR) | 1 | 64 | -3.23 | [-5.69, -1.16] |  |  |
| muon | intervention (HRsep - HR) | mean | 64 | -3.62 | [-5.45, -1.41] | -4.00, -3.23 |  |
| muon | residual (HRsep - H) | 0 | 64 | -1.14 | [-4.31, 2.44] |  |  |
| muon | residual (HRsep - H) | 1 | 64 | 1.43 | [0.16, 3.41] |  |  |
| muon | residual (HRsep - H) | mean | 64 | 0.15 | [-1.45, 2.22] | -1.14, 1.43 |  |

## Rounds 1-96 (common horizon, A3)

| optimizer | contrast | seed | R | effect (pts) | 95% interval | seed 0, seed 1 at this R (mean rows) | note |
|---|---|---|---|---|---|---|---|
| sgd | interference (HR - H) | 0 | 96 | -1.81 | [-2.48, -1.46] |  |  |
| sgd | interference (HR - H) | 1 | 96 | n/a |  |  | reference run absent from export (no data yet) |
| sgd | interference (HR - H) | mean | n/a | n/a |  |  | 1 of 2 seeds available; no seed mean |
| sgd | intervention (HRsep - HR) | 0 | 96 | n/a |  |  | condition run absent from export (no data yet) |
| sgd | intervention (HRsep - HR) | 1 | 96 | n/a |  |  | condition run absent from export (no data yet) |
| sgd | intervention (HRsep - HR) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |
| sgd | residual (HRsep - H) | 0 | 96 | n/a |  |  | condition run absent from export (no data yet) |
| sgd | residual (HRsep - H) | 1 | 96 | n/a |  |  | condition run and reference run absent from export (no data yet) |
| sgd | residual (HRsep - H) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |
| adam | interference (HR - H) | 0 | 96 | -2.39 | [-4.26, -0.79] |  |  |
| adam | interference (HR - H) | 1 | 96 | -6.01 | [-8.47, -4.04] |  |  |
| adam | interference (HR - H) | mean | 96 | -4.20 | [-5.75, -2.94] | -2.39, -6.01 |  |
| adam | intervention (HRsep - HR) | 0 | 96 | 0.59 | [-0.89, 2.17] |  |  |
| adam | intervention (HRsep - HR) | 1 | 96 | 6.82 | [4.76, 9.04] |  |  |
| adam | intervention (HRsep - HR) | mean | 96 | 3.71 | [2.52, 5.19] | 0.59, 6.82 |  |
| adam | residual (HRsep - H) | 0 | 96 | -1.80 | [-3.23, -0.07] |  |  |
| adam | residual (HRsep - H) | 1 | 96 | 0.81 | [-0.46, 1.70] |  |  |
| adam | residual (HRsep - H) | mean | 96 | -0.50 | [-1.47, 0.46] | -1.80, 0.81 |  |
| soap | interference (HR - H) | 0 | 96 | -3.46 | [-5.21, -1.63] |  |  |
| soap | interference (HR - H) | 1 | 96 | 1.18 | [-0.40, 2.63] |  |  |
| soap | interference (HR - H) | mean | 96 | -1.14 | [-2.30, -0.01] | -3.46, 1.18 |  |
| soap | intervention (HRsep - HR) | 0 | 96 | 5.59 | [4.07, 7.45] |  |  |
| soap | intervention (HRsep - HR) | 1 | 96 | -1.42 | [-2.60, 0.04] |  |  |
| soap | intervention (HRsep - HR) | mean | 96 | 2.09 | [1.17, 3.28] | 5.59, -1.42 |  |
| soap | residual (HRsep - H) | 0 | 96 | 2.13 | [0.92, 4.16] |  |  |
| soap | residual (HRsep - H) | 1 | 96 | -0.24 | [-1.08, 0.69] |  |  |
| soap | residual (HRsep - H) | mean | 96 | 0.95 | [0.25, 2.09] | 2.13, -0.24 |  |
| muon | interference (HR - H) | 0 | 96 | 5.60 | [2.58, 8.63] |  |  |
| muon | interference (HR - H) | 1 | 96 | 6.81 | [4.83, 9.25] |  |  |
| muon | interference (HR - H) | mean | 96 | 6.21 | [4.43, 8.15] | 5.60, 6.81 |  |
| muon | intervention (HRsep - HR) | 0 | 96 | -8.16 | [-12.17, -4.04] |  |  |
| muon | intervention (HRsep - HR) | 1 | 96 | -7.64 | [-11.89, -3.94] |  |  |
| muon | intervention (HRsep - HR) | mean | 96 | -7.90 | [-10.94, -5.05] | -8.16, -7.64 |  |
| muon | residual (HRsep - H) | 0 | 96 | -2.56 | [-5.05, 0.11] |  |  |
| muon | residual (HRsep - H) | 1 | 96 | -0.83 | [-3.23, 1.54] |  |  |
| muon | residual (HRsep - H) | mean | 96 | -1.70 | [-3.43, 0.09] | -2.56, -0.83 |  |

## Rounds common max

| optimizer | contrast | seed | R | effect (pts) | 95% interval | seed 0, seed 1 at this R (mean rows) | note |
|---|---|---|---|---|---|---|---|
| sgd | interference (HR - H) | 0 | 111 | -1.64 | [-2.27, -1.02] |  |  |
| sgd | interference (HR - H) | 1 | 0 | n/a |  |  | reference run absent from export (no data yet) |
| sgd | interference (HR - H) | mean | n/a | n/a |  |  | 1 of 2 seeds available; no seed mean |
| sgd | intervention (HRsep - HR) | 0 | 0 | n/a |  |  | condition run absent from export (no data yet) |
| sgd | intervention (HRsep - HR) | 1 | 0 | n/a |  |  | condition run absent from export (no data yet) |
| sgd | intervention (HRsep - HR) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |
| sgd | residual (HRsep - H) | 0 | 0 | n/a |  |  | condition run absent from export (no data yet) |
| sgd | residual (HRsep - H) | 1 | 0 | n/a |  |  | condition run and reference run absent from export (no data yet) |
| sgd | residual (HRsep - H) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |
| adam | interference (HR - H) | 0 | 128 | -3.03 | [-4.68, -1.37] |  |  |
| adam | interference (HR - H) | 1 | 128 | -5.08 | [-7.30, -3.41] |  |  |
| adam | interference (HR - H) | mean | 128 | -4.06 | [-5.45, -2.86] | -3.03, -5.08 |  |
| adam | intervention (HRsep - HR) | 0 | 128 | -1.11 | [-2.84, 0.91] |  |  |
| adam | intervention (HRsep - HR) | 1 | 128 | 5.62 | [3.89, 7.92] |  |  |
| adam | intervention (HRsep - HR) | mean | 128 | 2.25 | [1.13, 3.85] | -1.11, 5.62 |  |
| adam | residual (HRsep - H) | 0 | 128 | -4.14 | [-6.20, -1.71] |  |  |
| adam | residual (HRsep - H) | 1 | 128 | 0.53 | [-0.43, 1.68] |  |  |
| adam | residual (HRsep - H) | mean | 128 | -1.81 | [-2.91, -0.40] | -4.14, 0.53 |  |
| soap | interference (HR - H) | 0 | 128 | -3.25 | [-5.04, -1.92] |  |  |
| soap | interference (HR - H) | 1 | 128 | 1.12 | [0.09, 2.55] |  |  |
| soap | interference (HR - H) | mean | 128 | -1.07 | [-2.01, -0.11] | -3.25, 1.12 |  |
| soap | intervention (HRsep - HR) | 0 | 128 | 4.83 | [3.19, 6.71] |  |  |
| soap | intervention (HRsep - HR) | 1 | 128 | -1.03 | [-2.48, 0.16] |  |  |
| soap | intervention (HRsep - HR) | mean | 128 | 1.90 | [0.81, 2.98] | 4.83, -1.03 |  |
| soap | residual (HRsep - H) | 0 | 128 | 1.57 | [-0.27, 3.30] |  |  |
| soap | residual (HRsep - H) | 1 | 128 | 0.09 | [-0.76, 1.09] |  |  |
| soap | residual (HRsep - H) | mean | 128 | 0.83 | [-0.14, 1.85] | 1.57, 0.09 |  |
| muon | interference (HR - H) | 0 | 128 | 7.04 | [4.48, 10.10] |  |  |
| muon | interference (HR - H) | 1 | 128 | 6.79 | [5.16, 8.94] |  |  |
| muon | interference (HR - H) | mean | 128 | 6.92 | [5.39, 8.88] | 7.04, 6.79 |  |
| muon | intervention (HRsep - HR) | 0 | 106 | -9.33 | [-13.44, -5.11] |  |  |
| muon | intervention (HRsep - HR) | 1 | 111 | -8.95 | [-13.01, -5.38] |  |  |
| muon | intervention (HRsep - HR) | mean | 106 | -9.03 | [-11.91, -6.23] | -9.33, -8.73 | seeds recomputed at the smaller common horizon R=106 |
| muon | residual (HRsep - H) | 0 | 106 | -2.59 | [-5.14, -0.25] |  |  |
| muon | residual (HRsep - H) | 1 | 111 | -1.74 | [-4.05, 0.65] |  |  |
| muon | residual (HRsep - H) | mean | 106 | -1.99 | [-3.68, -0.39] | -2.59, -1.39 | seeds recomputed at the smaller common horizon R=106 |

## Replicate (same seed, GPU nondeterminism reference)

- R=64: 3.98 pts [2.32, 5.41]
- R=96: 4.62 pts [3.09, 5.97]
- R=128: 4.85 pts [3.74, 6.24]
