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
| adam | interference (HR - H) | 0 | 64 | n/a |  |  | needs 64 valid rounds; have 67 and 63 |
| adam | interference (HR - H) | 1 | 64 | n/a |  |  | needs 64 valid rounds; have 128 and 36 |
| adam | interference (HR - H) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |
| adam | intervention (HRsep - HR) | 0 | 64 | 0.95 | [-0.10, 2.29] |  |  |
| adam | intervention (HRsep - HR) | 1 | 64 | n/a |  |  | needs 64 valid rounds; have 7 and 128 |
| adam | intervention (HRsep - HR) | mean | n/a | n/a |  |  | 1 of 2 seeds available; no seed mean |
| adam | residual (HRsep - H) | 0 | 64 | n/a |  |  | needs 64 valid rounds; have 127 and 63 |
| adam | residual (HRsep - H) | 1 | 64 | n/a |  |  | needs 64 valid rounds; have 7 and 36 |
| adam | residual (HRsep - H) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |
| soap | interference (HR - H) | 0 | 64 | -1.76 | [-3.27, -0.45] |  |  |
| soap | interference (HR - H) | 1 | 64 | n/a |  |  | needs 64 valid rounds; have 48 and 80 |
| soap | interference (HR - H) | mean | n/a | n/a |  |  | 1 of 2 seeds available; no seed mean |
| soap | intervention (HRsep - HR) | 0 | 64 | n/a |  |  | needs 64 valid rounds; have 63 and 128 |
| soap | intervention (HRsep - HR) | 1 | 64 | n/a |  |  | needs 64 valid rounds; have 43 and 48 |
| soap | intervention (HRsep - HR) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |
| soap | residual (HRsep - H) | 0 | 64 | n/a |  |  | needs 64 valid rounds; have 63 and 128 |
| soap | residual (HRsep - H) | 1 | 64 | n/a |  |  | needs 64 valid rounds; have 43 and 80 |
| soap | residual (HRsep - H) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |
| muon | interference (HR - H) | 0 | 64 | 2.87 | [0.24, 5.47] |  |  |
| muon | interference (HR - H) | 1 | 64 | 4.66 | [2.97, 6.79] |  |  |
| muon | interference (HR - H) | mean | 64 | 3.77 | [2.18, 5.38] | 2.87, 4.66 |  |
| muon | intervention (HRsep - HR) | 0 | 64 | n/a |  |  | condition run absent from export (no data yet) |
| muon | intervention (HRsep - HR) | 1 | 64 | n/a |  |  | condition run absent from export (no data yet) |
| muon | intervention (HRsep - HR) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |
| muon | residual (HRsep - H) | 0 | 64 | n/a |  |  | condition run absent from export (no data yet) |
| muon | residual (HRsep - H) | 1 | 64 | n/a |  |  | condition run absent from export (no data yet) |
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
| adam | interference (HR - H) | 0 | 96 | n/a |  |  | needs 96 valid rounds; have 67 and 63 |
| adam | interference (HR - H) | 1 | 96 | n/a |  |  | needs 96 valid rounds; have 128 and 36 |
| adam | interference (HR - H) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |
| adam | intervention (HRsep - HR) | 0 | 96 | n/a |  |  | needs 96 valid rounds; have 127 and 67 |
| adam | intervention (HRsep - HR) | 1 | 96 | n/a |  |  | needs 96 valid rounds; have 7 and 128 |
| adam | intervention (HRsep - HR) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |
| adam | residual (HRsep - H) | 0 | 96 | n/a |  |  | needs 96 valid rounds; have 127 and 63 |
| adam | residual (HRsep - H) | 1 | 96 | n/a |  |  | needs 96 valid rounds; have 7 and 36 |
| adam | residual (HRsep - H) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |
| soap | interference (HR - H) | 0 | 96 | -3.46 | [-5.21, -1.63] |  |  |
| soap | interference (HR - H) | 1 | 96 | n/a |  |  | needs 96 valid rounds; have 48 and 80 |
| soap | interference (HR - H) | mean | n/a | n/a |  |  | 1 of 2 seeds available; no seed mean |
| soap | intervention (HRsep - HR) | 0 | 96 | n/a |  |  | needs 96 valid rounds; have 63 and 128 |
| soap | intervention (HRsep - HR) | 1 | 96 | n/a |  |  | needs 96 valid rounds; have 43 and 48 |
| soap | intervention (HRsep - HR) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |
| soap | residual (HRsep - H) | 0 | 96 | n/a |  |  | needs 96 valid rounds; have 63 and 128 |
| soap | residual (HRsep - H) | 1 | 96 | n/a |  |  | needs 96 valid rounds; have 43 and 80 |
| soap | residual (HRsep - H) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |
| muon | interference (HR - H) | 0 | 96 | 5.60 | [2.58, 8.63] |  |  |
| muon | interference (HR - H) | 1 | 96 | n/a |  |  | needs 96 valid rounds; have 64 and 128 |
| muon | interference (HR - H) | mean | n/a | n/a |  |  | 1 of 2 seeds available; no seed mean |
| muon | intervention (HRsep - HR) | 0 | 96 | n/a |  |  | condition run absent from export (no data yet) |
| muon | intervention (HRsep - HR) | 1 | 96 | n/a |  |  | condition run absent from export (no data yet) |
| muon | intervention (HRsep - HR) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |
| muon | residual (HRsep - H) | 0 | 96 | n/a |  |  | condition run absent from export (no data yet) |
| muon | residual (HRsep - H) | 1 | 96 | n/a |  |  | condition run absent from export (no data yet) |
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
| adam | interference (HR - H) | 0 | 63 | -1.66 | [-3.55, 0.19] |  |  |
| adam | interference (HR - H) | 1 | 36 | -2.80 | [-5.19, 0.20] |  |  |
| adam | interference (HR - H) | mean | 36 | -1.49 | [-2.55, 0.27] | -0.17, -2.80 | seeds recomputed at the smaller common horizon R=36 |
| adam | intervention (HRsep - HR) | 0 | 67 | 1.36 | [-0.08, 2.22] |  |  |
| adam | intervention (HRsep - HR) | 1 | 7 | n/a |  |  | only 7 shared rounds (< 16); no effect reported |
| adam | intervention (HRsep - HR) | mean | n/a | n/a |  |  | 1 of 2 seeds available; no seed mean |
| adam | residual (HRsep - H) | 0 | 63 | -0.52 | [-1.86, 1.04] |  |  |
| adam | residual (HRsep - H) | 1 | 7 | n/a |  |  | only 7 shared rounds (< 16); no effect reported |
| adam | residual (HRsep - H) | mean | n/a | n/a |  |  | 1 of 2 seeds available; no seed mean |
| soap | interference (HR - H) | 0 | 128 | -3.25 | [-5.04, -1.92] |  |  |
| soap | interference (HR - H) | 1 | 48 | 0.05 | [-2.02, 1.48] |  |  |
| soap | interference (HR - H) | mean | 48 | -0.72 | [-2.11, 0.16] | -1.50, 0.05 | seeds recomputed at the smaller common horizon R=48 |
| soap | intervention (HRsep - HR) | 0 | 63 | 4.87 | [2.79, 6.97] |  |  |
| soap | intervention (HRsep - HR) | 1 | 43 | -0.42 | [-1.44, 0.38] |  |  |
| soap | intervention (HRsep - HR) | mean | 43 | 1.57 | [0.34, 2.58] | 3.56, -0.42 | seeds recomputed at the smaller common horizon R=43 |
| soap | residual (HRsep - H) | 0 | 63 | 3.06 | [1.69, 4.92] |  |  |
| soap | residual (HRsep - H) | 1 | 43 | -0.76 | [-2.38, 0.11] |  |  |
| soap | residual (HRsep - H) | mean | 43 | 0.57 | [-0.39, 1.13] | 1.91, -0.76 | seeds recomputed at the smaller common horizon R=43 |
| muon | interference (HR - H) | 0 | 118 | 7.12 | [4.38, 10.28] |  |  |
| muon | interference (HR - H) | 1 | 64 | 4.66 | [2.97, 6.79] |  |  |
| muon | interference (HR - H) | mean | 64 | 3.77 | [2.18, 5.38] | 2.87, 4.66 | seeds recomputed at the smaller common horizon R=64 |
| muon | intervention (HRsep - HR) | 0 | 0 | n/a |  |  | condition run absent from export (no data yet) |
| muon | intervention (HRsep - HR) | 1 | 0 | n/a |  |  | condition run absent from export (no data yet) |
| muon | intervention (HRsep - HR) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |
| muon | residual (HRsep - H) | 0 | 0 | n/a |  |  | condition run absent from export (no data yet) |
| muon | residual (HRsep - H) | 1 | 0 | n/a |  |  | condition run absent from export (no data yet) |
| muon | residual (HRsep - H) | mean | n/a | n/a |  |  | 0 of 2 seeds available; no seed mean |

## Replicate (same seed, GPU nondeterminism reference)

- not available: A-adam-H-s0 and/or A-adam-H-s0-rep absent from export
