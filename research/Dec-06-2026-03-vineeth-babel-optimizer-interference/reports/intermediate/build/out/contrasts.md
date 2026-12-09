# Paired contrasts on math success per round (percentage points)

Effect = mean over rounds 1..R of (condition - reference). Negative = condition lower. Interval = 95% moving-block bootstrap over rounds (block 8, 2000 resamples, fixed seed) within one run pair: it reflects only within-run round-to-round noise, not seed-to-seed variation. Only two seeds exist. n/a = not computable (reason given).

## Rounds 1-64 (pre-registered)

| optimizer | contrast | seed | R | effect (pts) | 95% interval | note |
|---|---|---|---|---|---|---|
| sgd | interference (HR - H) | 0 | 64 | -1.95 | [-2.64, -1.37] |  |
| sgd | interference (HR - H) | 1 | 64 | n/a |  | reference run absent from export (no data yet) |
| sgd | interference (HR - H) | mean | n/a | n/a |  | 1 of 2 seeds available; no seed mean |
| sgd | intervention (HRsep - HR) | 0 | 64 | n/a |  | condition run absent from export (no data yet) |
| sgd | intervention (HRsep - HR) | 1 | 64 | n/a |  | condition run absent from export (no data yet) |
| sgd | intervention (HRsep - HR) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |
| sgd | residual (HRsep - H) | 0 | 64 | n/a |  | condition run absent from export (no data yet) |
| sgd | residual (HRsep - H) | 1 | 64 | n/a |  | condition run and reference run absent from export (no data yet) |
| sgd | residual (HRsep - H) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |
| adam | interference (HR - H) | 0 | 64 | n/a |  | reference run absent from export (no data yet) |
| adam | interference (HR - H) | 1 | 64 | n/a |  | no valid rounds (valid: 111 and 0) |
| adam | interference (HR - H) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |
| adam | intervention (HRsep - HR) | 0 | 64 | 0.95 | [-0.10, 2.29] |  |
| adam | intervention (HRsep - HR) | 1 | 64 | n/a |  | no valid rounds (valid: 0 and 111) |
| adam | intervention (HRsep - HR) | mean | n/a | n/a |  | 1 of 2 seeds available; no seed mean |
| adam | residual (HRsep - H) | 0 | 64 | n/a |  | reference run absent from export (no data yet) |
| adam | residual (HRsep - H) | 1 | 64 | n/a |  | no valid rounds (valid: 0 and 0) |
| adam | residual (HRsep - H) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |
| soap | interference (HR - H) | 0 | 64 | -1.76 | [-3.27, -0.45] |  |
| soap | interference (HR - H) | 1 | 64 | n/a |  | needs 64 valid rounds; have 48 and 80 |
| soap | interference (HR - H) | mean | n/a | n/a |  | 1 of 2 seeds available; no seed mean |
| soap | intervention (HRsep - HR) | 0 | 64 | n/a |  | needs 64 valid rounds; have 32 and 109 |
| soap | intervention (HRsep - HR) | 1 | 64 | n/a |  | needs 64 valid rounds; have 3 and 48 |
| soap | intervention (HRsep - HR) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |
| soap | residual (HRsep - H) | 0 | 64 | n/a |  | needs 64 valid rounds; have 32 and 128 |
| soap | residual (HRsep - H) | 1 | 64 | n/a |  | needs 64 valid rounds; have 3 and 80 |
| soap | residual (HRsep - H) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |
| muon | interference (HR - H) | 0 | 64 | 2.87 | [0.24, 5.47] |  |
| muon | interference (HR - H) | 1 | 64 | 4.66 | [2.97, 6.79] |  |
| muon | interference (HR - H) | mean | 64 | 3.77 | [2.18, 5.38] |  |
| muon | intervention (HRsep - HR) | 0 | 64 | n/a |  | condition run absent from export (no data yet) |
| muon | intervention (HRsep - HR) | 1 | 64 | n/a |  | condition run absent from export (no data yet) |
| muon | intervention (HRsep - HR) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |
| muon | residual (HRsep - H) | 0 | 64 | n/a |  | condition run absent from export (no data yet) |
| muon | residual (HRsep - H) | 1 | 64 | n/a |  | condition run absent from export (no data yet) |
| muon | residual (HRsep - H) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |

## Rounds 1-96 (common horizon, A3)

| optimizer | contrast | seed | R | effect (pts) | 95% interval | note |
|---|---|---|---|---|---|---|
| sgd | interference (HR - H) | 0 | 96 | -1.81 | [-2.48, -1.46] |  |
| sgd | interference (HR - H) | 1 | 96 | n/a |  | reference run absent from export (no data yet) |
| sgd | interference (HR - H) | mean | n/a | n/a |  | 1 of 2 seeds available; no seed mean |
| sgd | intervention (HRsep - HR) | 0 | 96 | n/a |  | condition run absent from export (no data yet) |
| sgd | intervention (HRsep - HR) | 1 | 96 | n/a |  | condition run absent from export (no data yet) |
| sgd | intervention (HRsep - HR) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |
| sgd | residual (HRsep - H) | 0 | 96 | n/a |  | condition run absent from export (no data yet) |
| sgd | residual (HRsep - H) | 1 | 96 | n/a |  | condition run and reference run absent from export (no data yet) |
| sgd | residual (HRsep - H) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |
| adam | interference (HR - H) | 0 | 96 | n/a |  | reference run absent from export (no data yet) |
| adam | interference (HR - H) | 1 | 96 | n/a |  | no valid rounds (valid: 111 and 0) |
| adam | interference (HR - H) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |
| adam | intervention (HRsep - HR) | 0 | 96 | n/a |  | needs 96 valid rounds; have 99 and 64 |
| adam | intervention (HRsep - HR) | 1 | 96 | n/a |  | no valid rounds (valid: 0 and 111) |
| adam | intervention (HRsep - HR) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |
| adam | residual (HRsep - H) | 0 | 96 | n/a |  | reference run absent from export (no data yet) |
| adam | residual (HRsep - H) | 1 | 96 | n/a |  | no valid rounds (valid: 0 and 0) |
| adam | residual (HRsep - H) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |
| soap | interference (HR - H) | 0 | 96 | -3.46 | [-5.21, -1.63] |  |
| soap | interference (HR - H) | 1 | 96 | n/a |  | needs 96 valid rounds; have 48 and 80 |
| soap | interference (HR - H) | mean | n/a | n/a |  | 1 of 2 seeds available; no seed mean |
| soap | intervention (HRsep - HR) | 0 | 96 | n/a |  | needs 96 valid rounds; have 32 and 109 |
| soap | intervention (HRsep - HR) | 1 | 96 | n/a |  | needs 96 valid rounds; have 3 and 48 |
| soap | intervention (HRsep - HR) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |
| soap | residual (HRsep - H) | 0 | 96 | n/a |  | needs 96 valid rounds; have 32 and 128 |
| soap | residual (HRsep - H) | 1 | 96 | n/a |  | needs 96 valid rounds; have 3 and 80 |
| soap | residual (HRsep - H) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |
| muon | interference (HR - H) | 0 | 96 | n/a |  | needs 96 valid rounds; have 95 and 103 |
| muon | interference (HR - H) | 1 | 96 | n/a |  | needs 96 valid rounds; have 64 and 128 |
| muon | interference (HR - H) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |
| muon | intervention (HRsep - HR) | 0 | 96 | n/a |  | condition run absent from export (no data yet) |
| muon | intervention (HRsep - HR) | 1 | 96 | n/a |  | condition run absent from export (no data yet) |
| muon | intervention (HRsep - HR) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |
| muon | residual (HRsep - H) | 0 | 96 | n/a |  | condition run absent from export (no data yet) |
| muon | residual (HRsep - H) | 1 | 96 | n/a |  | condition run absent from export (no data yet) |
| muon | residual (HRsep - H) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |

## Rounds common max

| optimizer | contrast | seed | R | effect (pts) | 95% interval | note |
|---|---|---|---|---|---|---|
| sgd | interference (HR - H) | 0 | 105 | -1.63 | [-2.33, -1.23] |  |
| sgd | interference (HR - H) | 1 | 0 | n/a |  | reference run absent from export (no data yet) |
| sgd | interference (HR - H) | mean | n/a | n/a |  | 1 of 2 seeds available; no seed mean |
| sgd | intervention (HRsep - HR) | 0 | 0 | n/a |  | condition run absent from export (no data yet) |
| sgd | intervention (HRsep - HR) | 1 | 0 | n/a |  | condition run absent from export (no data yet) |
| sgd | intervention (HRsep - HR) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |
| sgd | residual (HRsep - H) | 0 | 0 | n/a |  | condition run absent from export (no data yet) |
| sgd | residual (HRsep - H) | 1 | 0 | n/a |  | condition run and reference run absent from export (no data yet) |
| sgd | residual (HRsep - H) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |
| adam | interference (HR - H) | 0 | 0 | n/a |  | reference run absent from export (no data yet) |
| adam | interference (HR - H) | 1 | 0 | n/a |  | no valid rounds (valid: 111 and 0) |
| adam | interference (HR - H) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |
| adam | intervention (HRsep - HR) | 0 | 64 | 0.95 | [-0.10, 2.29] |  |
| adam | intervention (HRsep - HR) | 1 | 0 | n/a |  | no valid rounds (valid: 0 and 111) |
| adam | intervention (HRsep - HR) | mean | n/a | n/a |  | 1 of 2 seeds available; no seed mean |
| adam | residual (HRsep - H) | 0 | 0 | n/a |  | reference run absent from export (no data yet) |
| adam | residual (HRsep - H) | 1 | 0 | n/a |  | no valid rounds (valid: 0 and 0) |
| adam | residual (HRsep - H) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |
| soap | interference (HR - H) | 0 | 109 | -3.52 | [-5.35, -1.96] |  |
| soap | interference (HR - H) | 1 | 48 | 0.05 | [-2.02, 1.48] |  |
| soap | interference (HR - H) | mean | 48 | -0.72 | [-2.11, 0.16] | seeds recomputed at the smaller common horizon R=48 |
| soap | intervention (HRsep - HR) | 0 | 32 | 2.17 | [0.61, 3.69] |  |
| soap | intervention (HRsep - HR) | 1 | 3 | 0.52 | [0.52, 0.52] |  |
| soap | intervention (HRsep - HR) | mean | 3 | 0.13 | [0.13, 0.13] | seeds recomputed at the smaller common horizon R=3 |
| soap | residual (HRsep - H) | 0 | 32 | 1.49 | [0.88, 2.15] |  |
| soap | residual (HRsep - H) | 1 | 3 | 0.78 | [0.78, 0.78] |  |
| soap | residual (HRsep - H) | mean | 3 | 0.52 | [0.52, 0.52] | seeds recomputed at the smaller common horizon R=3 |
| muon | interference (HR - H) | 0 | 95 | 5.41 | [2.55, 8.36] |  |
| muon | interference (HR - H) | 1 | 64 | 4.66 | [2.97, 6.79] |  |
| muon | interference (HR - H) | mean | 64 | 3.77 | [2.18, 5.38] | seeds recomputed at the smaller common horizon R=64 |
| muon | intervention (HRsep - HR) | 0 | 0 | n/a |  | condition run absent from export (no data yet) |
| muon | intervention (HRsep - HR) | 1 | 0 | n/a |  | condition run absent from export (no data yet) |
| muon | intervention (HRsep - HR) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |
| muon | residual (HRsep - H) | 0 | 0 | n/a |  | condition run absent from export (no data yet) |
| muon | residual (HRsep - H) | 1 | 0 | n/a |  | condition run absent from export (no data yet) |
| muon | residual (HRsep - H) | mean | n/a | n/a |  | 0 of 2 seeds available; no seed mean |

## Replicate (same seed, GPU nondeterminism reference)

- not available: A-adam-H-s0 and/or A-adam-H-s0-rep absent from export
