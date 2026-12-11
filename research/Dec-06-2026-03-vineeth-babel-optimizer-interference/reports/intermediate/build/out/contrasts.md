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
| soap | interference (HR - H) | 1 | 64 | 0.87 | [-1.09, 1.95] |  |  |
| soap | interference (HR - H) | mean | 64 | -0.45 | [-1.75, 0.40] | -1.76, 0.87 |  |
| soap | intervention (HRsep - HR) | 0 | 64 | 4.85 | [2.87, 6.98] |  |  |
| soap | intervention (HRsep - HR) | 1 | 64 | -0.34 | [-1.15, 0.44] |  |  |
| soap | intervention (HRsep - HR) | mean | 64 | 2.25 | [1.18, 3.38] | 4.85, -0.34 |  |
| soap | residual (HRsep - H) | 0 | 64 | 3.09 | [1.73, 4.91] |  |  |
| soap | residual (HRsep - H) | 1 | 64 | 0.52 | [-1.28, 1.70] |  |  |
| soap | residual (HRsep - H) | mean | 64 | 1.81 | [0.60, 2.77] | 3.09, 0.52 |  |
| muon | interference (HR - H) | 0 | 64 | 2.87 | [0.24, 5.47] |  |  |
| muon | interference (HR - H) | 1 | 64 | 4.66 | [2.97, 6.79] |  |  |
| muon | interference (HR - H) | mean | 64 | 3.77 | [2.18, 5.38] | 2.87, 4.66 |  |
| muon | intervention (HRsep - HR) | 0 | 64 | n/a |  |  | needs 64 valid rounds; have 47 and 128 |
| muon | intervention (HRsep - HR) | 1 | 64 | n/a |  |  | needs 64 valid rounds; have 47 and 127 |
| muon | intervention (HRsep - HR) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |
| muon | residual (HRsep - H) | 0 | 64 | n/a |  |  | needs 64 valid rounds; have 47 and 128 |
| muon | residual (HRsep - H) | 1 | 64 | n/a |  |  | needs 64 valid rounds; have 47 and 128 |
| muon | residual (HRsep - H) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |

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
| adam | intervention (HRsep - HR) | 1 | 96 | n/a |  |  | needs 96 valid rounds; have 80 and 128 |
| adam | intervention (HRsep - HR) | mean | n/a | n/a |  |  | 1 of 2 seeds available; no seed mean |
| adam | residual (HRsep - H) | 0 | 96 | -1.80 | [-3.23, -0.07] |  |  |
| adam | residual (HRsep - H) | 1 | 96 | n/a |  |  | needs 96 valid rounds; have 80 and 128 |
| adam | residual (HRsep - H) | mean | n/a | n/a |  |  | 1 of 2 seeds available; no seed mean |
| soap | interference (HR - H) | 0 | 96 | -3.46 | [-5.21, -1.63] |  |  |
| soap | interference (HR - H) | 1 | 96 | n/a |  |  | needs 96 valid rounds; have 80 and 128 |
| soap | interference (HR - H) | mean | n/a | n/a |  |  | 1 of 2 seeds available; no seed mean |
| soap | intervention (HRsep - HR) | 0 | 96 | 5.59 | [4.07, 7.45] |  |  |
| soap | intervention (HRsep - HR) | 1 | 96 | n/a |  |  | needs 96 valid rounds; have 96 and 80 |
| soap | intervention (HRsep - HR) | mean | n/a | n/a |  |  | 1 of 2 seeds available; no seed mean |
| soap | residual (HRsep - H) | 0 | 96 | 2.13 | [0.92, 4.16] |  |  |
| soap | residual (HRsep - H) | 1 | 96 | 0.83 | [-0.60, 2.10] |  |  |
| soap | residual (HRsep - H) | mean | 96 | 1.48 | [0.57, 2.64] | 2.13, 0.83 |  |
| muon | interference (HR - H) | 0 | 96 | 5.60 | [2.58, 8.63] |  |  |
| muon | interference (HR - H) | 1 | 96 | 6.81 | [4.83, 9.25] |  |  |
| muon | interference (HR - H) | mean | 96 | 6.21 | [4.43, 8.15] | 5.60, 6.81 |  |
| muon | intervention (HRsep - HR) | 0 | 96 | n/a |  |  | needs 96 valid rounds; have 47 and 128 |
| muon | intervention (HRsep - HR) | 1 | 96 | n/a |  |  | needs 96 valid rounds; have 47 and 127 |
| muon | intervention (HRsep - HR) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |
| muon | residual (HRsep - H) | 0 | 96 | n/a |  |  | needs 96 valid rounds; have 47 and 128 |
| muon | residual (HRsep - H) | 1 | 96 | n/a |  |  | needs 96 valid rounds; have 47 and 128 |
| muon | residual (HRsep - H) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |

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
| adam | intervention (HRsep - HR) | 1 | 80 | 6.97 | [4.60, 9.39] |  |  |
| adam | intervention (HRsep - HR) | mean | 80 | 4.20 | [2.91, 5.54] | 1.44, 6.97 | seeds recomputed at the smaller common horizon R=80 |
| adam | residual (HRsep - H) | 0 | 128 | -4.14 | [-6.20, -1.71] |  |  |
| adam | residual (HRsep - H) | 1 | 80 | 0.66 | [-0.89, 1.50] |  |  |
| adam | residual (HRsep - H) | mean | 80 | -0.16 | [-1.36, 0.57] | -0.98, 0.66 | seeds recomputed at the smaller common horizon R=80 |
| soap | interference (HR - H) | 0 | 128 | -3.25 | [-5.04, -1.92] |  |  |
| soap | interference (HR - H) | 1 | 80 | 1.44 | [-0.13, 3.55] |  |  |
| soap | interference (HR - H) | mean | 80 | -0.55 | [-1.48, 0.83] | -2.53, 1.44 | seeds recomputed at the smaller common horizon R=80 |
| soap | intervention (HRsep - HR) | 0 | 128 | 4.83 | [3.19, 6.71] |  |  |
| soap | intervention (HRsep - HR) | 1 | 80 | -0.63 | [-1.58, 0.21] |  |  |
| soap | intervention (HRsep - HR) | mean | 80 | 2.31 | [1.37, 3.41] | 5.26, -0.63 | seeds recomputed at the smaller common horizon R=80 |
| soap | residual (HRsep - H) | 0 | 128 | 1.57 | [-0.27, 3.30] |  |  |
| soap | residual (HRsep - H) | 1 | 96 | 0.83 | [-0.60, 2.10] |  |  |
| soap | residual (HRsep - H) | mean | 96 | 1.48 | [0.57, 2.64] | 2.13, 0.83 | seeds recomputed at the smaller common horizon R=96 |
| muon | interference (HR - H) | 0 | 128 | 7.04 | [4.48, 10.10] |  |  |
| muon | interference (HR - H) | 1 | 127 | 6.88 | [5.18, 8.98] |  |  |
| muon | interference (HR - H) | mean | 127 | 6.96 | [5.41, 8.89] | 7.04, 6.88 | seeds recomputed at the smaller common horizon R=127 |
| muon | intervention (HRsep - HR) | 0 | 47 | -1.11 | [-1.91, 0.32] |  |  |
| muon | intervention (HRsep - HR) | 1 | 47 | -1.61 | [-3.09, -0.81] |  |  |
| muon | intervention (HRsep - HR) | mean | 47 | -1.36 | [-2.16, -0.58] | -1.11, -1.61 |  |
| muon | residual (HRsep - H) | 0 | 47 | 0.81 | [-1.30, 3.31] |  |  |
| muon | residual (HRsep - H) | 1 | 47 | 2.11 | [0.60, 4.22] |  |  |
| muon | residual (HRsep - H) | mean | 47 | 1.46 | [0.18, 3.08] | 0.81, 2.11 |  |

## Replicate (same seed, GPU nondeterminism reference)

- R=64: 3.98 pts [2.32, 5.41]
- R=96: 4.62 pts [3.09, 5.97]
- R=128: 4.85 pts [3.74, 6.24]
