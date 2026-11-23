# Diagnostics added after the final audit (2026-11-23) — all exploratory

Built by `reports/build/diagnostics.py` from `artifacts/results/`. See the script's docstring for definitions.

## D1. Hard training success, rounds 33–48: all attempts vs non-truncated attempts (truncated = 0 reward)

| run | seed | success (%) | success among non-truncated (%) | truncated (%) |
|---|---|---|---|---|
| h | 2 | 9.7 | 10.6 | 9.1 |
| h | 3 | 14.5 | 14.5 | 0.5 |
| h | 4 | 12.6 | 12.9 | 2.4 |
| h | 5 | 12.1 | 15.4 | 21.2 |
| h | 6 | 10.6 | 11.2 | 4.6 |
| u | 2 | 3.6 | 3.6 | 0.4 |
| u | 3 | 5.9 | 5.9 | 0.9 |
| u | 4 | 5.2 | 5.2 | 1.2 |
| u | 5 | 4.4 | 4.4 | 0.5 |
| u | 6 | 3.8 | 3.8 | 0.0 |
| usep | 2 | 16.9 | 19.9 | 15.2 |
| usep | 3 | 14.6 | 16.0 | 8.4 |
| usep | 4 | 7.6 | 7.8 | 2.6 |
| usep | 5 | 14.6 | 17.6 | 16.6 |
| usep | 6 | 11.5 | 12.1 | 4.7 |
| uh | 2 | 5.8 | 5.8 | 1.3 |
| uh | 3 | 8.7 | 9.2 | 5.2 |
| uhsep | 2 | 9.5 | 10.4 | 8.6 |
| uhsep | 3 | 12.5 | 12.9 | 3.0 |

## D2. Hard step per real-gradient step (step 1 excluded), run / h of the same seed, rounds 1–48

| run | seed | mean step on hard-gradient steps | h | ratio | per block (1–6) |
|---|---|---|---|---|---|
| u | 2 | 0.0049 | 0.0203 | 0.24 | 0.17, 0.25, 0.24, 0.22, 0.27, 0.32 |
| u | 3 | 0.0058 | 0.0221 | 0.26 | 0.29, 0.14, 0.32, 0.25, 0.24, 0.30 |
| u | 4 | 0.0050 | 0.0198 | 0.25 | 0.14, 0.19, 0.19, 0.23, 0.32, 0.39 |
| u | 5 | 0.0050 | 0.0192 | 0.26 | 0.25, 0.18, 0.21, 0.28, 0.28, 0.35 |
| u | 6 | 0.0047 | 0.0223 | 0.21 | 0.23, 0.17, 0.15, 0.30, 0.19, 0.25 |
| usep | 2 | 0.0209 | 0.0203 | 1.03 | 1.09, 1.23, 1.26, 0.92, 1.05, 0.98 |
| usep | 3 | 0.0190 | 0.0221 | 0.86 | 0.95, 0.78, 0.78, 0.83, 0.82, 0.90 |
| usep | 4 | 0.0205 | 0.0198 | 1.04 | 0.92, 1.01, 1.14, 1.14, 0.97, 1.05 |
| usep | 5 | 0.0207 | 0.0192 | 1.07 | 1.04, 1.01, 0.95, 1.04, 1.15, 1.21 |
| usep | 6 | 0.0207 | 0.0223 | 0.93 | 0.90, 0.90, 1.02, 1.03, 0.92, 0.85 |
| uh | 2 | 0.0073 | 0.0203 | 0.36 | 0.57, 0.38, 0.37, 0.29, 0.30, 0.32 |
| uh | 3 | 0.0063 | 0.0221 | 0.29 | 0.32, 0.36, 0.34, 0.30, 0.21, 0.22 |
| uhsep | 2 | 0.0192 | 0.0203 | 0.95 | 1.02, 1.07, 1.10, 0.85, 0.98, 0.89 |
| uhsep | 3 | 0.0220 | 0.0221 | 1.00 | 0.99, 1.11, 1.10, 0.89, 0.95, 1.00 |
| ub2 | 2 | 0.0047 | 0.0186 | 0.25 | 0.17, 0.21, 0.24, 0.23, 0.28, 0.35 |
| hyoked | 2 | 0.0048 | 0.0203 | 0.23 | 0.16, 0.21, 0.25, 0.21, 0.22, 0.35 |
| hyoked | 3 | 0.0076 | 0.0221 | 0.34 | 0.90, 0.14, 0.29, 0.24, 0.22, 0.28 |
| hyoked2 | 2 | 0.0049 | 0.0203 | 0.24 | 0.14, 0.23, 0.30, 0.25, 0.31, 0.28 |
| hlr05 | 2 | 0.0101 | 0.0203 | 0.50 | 0.51, 0.56, 0.50, 0.44, 0.54, 0.49 |
| hlr2 | 2 | 0.0423 | 0.0203 | 2.09 | 2.13, 2.19, 2.36, 1.97, 2.21, 2.02 |
| hevent | 2 | 0.0193 | 0.0203 | 0.95 | 1.27, 1.09, 1.03, 0.77, 0.96, 0.85 |

## D3. Law: R/S when the first k optimizer steps are excluded from both runs

Old main-study runs exclude round 1 (= k 4); this study's default is k 1.

| run | seed | block-1 R/S at k = 0, 1, 2, 4, 8 | blocks outside [½, 2] at k = 0, 1, 2, 4, 8 |
|---|---|---|---|
| u | 2 | 1.25, 1.25, 1.36, 1.55, 1.61 | 0, 0, 0, 0, 0 |
| u | 3 | 7.33, 1.80, 1.53, 1.36, 1.26 | 1, 0, 0, 0, 0 |
| u | 4 | 8.52, 2.46, 2.03, 1.89, 1.71 | 1, 1, 1, 0, 0 |
| u | 5 | 1.89, 1.89, 1.69, 1.57, 1.39 | 0, 0, 0, 0, 0 |
| u | 6 | 10.40, 2.47, 1.92, 1.43, 1.29 | 1, 1, 0, 0, 0 |
| uh | 2 | 1.84, 1.50, 1.29, 1.21, 1.15 | 0, 0, 0, 0, 0 |
| uh | 3 | 0.93, 0.93, 1.00, 1.13, 1.26 | 0, 0, 0, 0, 0 |
| ub2 | 2 | 1.14, 1.14, 1.24, 1.41, 1.43 | 0, 0, 0, 0, 0 |

## D4. `ub2` (β2 0.95) against the β2-weighted share

| block | R (step 1 excl.) | S | S_b2 | R/S | R/S_b2 |
|---|---|---|---|---|---|
| 1 | 0.15 | 0.13 | 0.13 | 1.14 | 1.10 |
| 2 | 0.20 | 0.13 | 0.13 | 1.50 | 1.55 |
| 3 | 0.23 | 0.15 | 0.18 | 1.48 | 1.22 |
| 4 | 0.25 | 0.16 | 0.20 | 1.51 | 1.22 |
| 5 | 0.27 | 0.18 | 0.23 | 1.53 | 1.21 |
| 6 | 0.35 | 0.20 | 0.32 | 1.72 | 1.09 |

## D5. Within-run association of R and S: levels vs block-to-block differences (step 1 excluded)

| run | seed | corr(R, S) | corr(ΔR, ΔS) | corr(R, block) | corr(S, block) |
|---|---|---|---|---|---|
| old-r | 1 | 0.58 | -0.19 | 0.68 | 0.96 |
| old-u | 1 | 0.93 | 0.39 | 0.92 | 0.99 |
| u | 2 | 0.73 | 0.91 | 0.61 | 0.98 |
| u | 3 | 0.89 | 0.87 | 0.75 | 0.94 |
| u | 4 | 0.95 | 0.26 | 0.93 | 0.98 |
| u | 5 | 0.94 | 0.68 | 0.92 | 0.99 |
| u | 6 | 0.14 | 0.64 | -0.10 | 0.94 |
| ub2 | 2 | 0.98 | 0.35 | 0.97 | 0.98 |
| uh | 2 | 0.67 | 0.20 | -0.87 | -0.80 |
| uh | 3 | 0.69 | 0.20 | -0.68 | -0.98 |

## D6. Core recovery (usep − u)/(h − u), rounds 33–48, after removing problems from all arms

| seed | all problems | without omni-2215 | without h's top-3 problems of that seed | h's top 3 |
|---|---|---|---|---|
| 2 | 2.19 | 2.39 | 4.04 | omni-1689, omni-1391, omni-2215 |
| 3 | 1.02 | 0.99 | 1.50 | omni-1315, omni-2584, omni-2215 |
| 4 | 0.33 | 0.44 | 0.61 | omni-1391, omni-2215, omni-3926 |
| 5 | 1.33 | 1.34 | 1.59 | omni-1391, omni-2215, omni-1689 |
| 6 | 1.13 | 1.14 | 1.37 | omni-1391, omni-1362, omni-1315 |

## D7. Round 1 (identical starting weights and sampling seeds): hard correct answers of 64

Arms that put the same groups in the same sampling batch get bit-identical samples, across GPU variants (DECISIONS D31); arms whose batch also holds puzzles (u, usep) differ from h through batch composition.

| seed | h | hyoked | hevent | hlr05 | u | usep | uh | uhsep |
|---|---|---|---|---|---|---|---|---|
| 2 | 3 | 3 | 3 | 3 | 0 | 0 | 4 | 4 |
| 3 | 1 | 1 | – | – | 4 | 4 | 0 | 0 |
| 4 | 1 | – | – | – | 1 | 1 | – | – |
| 5 | 1 | – | – | – | 3 | 3 | – | – |
| 6 | 0 | – | – | – | 3 | 3 | – | – |

## D8. Where each task's squared gradient sits (median over rounds 1–48 of the per-round fraction, pre-clip) and the clipped cumulative hard share per layer group at round 48

| run | seed | hard: top groups (median fraction) | puzzles: top groups (median fraction) | hard share: L02 / embed / L27 / overall |
|---|---|---|---|---|
| u | 2 | L02 0.41, embed 0.07, L11 0.04, L27 0.04, L15 0.04 | L02 0.50, L15 0.03, L11 0.03, L14 0.03, L17 0.03 | 0.034 / 0.104 / 0.079 / 0.041 |
| u | 3 | L02 0.42, embed 0.06, L11 0.04, L27 0.04, L15 0.04 | L02 0.50, L15 0.03, L11 0.03, L17 0.03, L14 0.03 | 0.044 / 0.139 / 0.108 / 0.052 |
| u | 4 | L02 0.42, embed 0.06, L11 0.04, L15 0.04, L14 0.04 | L02 0.50, L15 0.03, L11 0.03, L17 0.03, L14 0.03 | 0.038 / 0.104 / 0.083 / 0.043 |
| u | 5 | L02 0.41, embed 0.06, L27 0.04, L15 0.04, L11 0.04 | L02 0.50, L15 0.03, L11 0.03, L14 0.03, L17 0.03 | 0.032 / 0.091 / 0.079 / 0.039 |
| u | 6 | L02 0.42, embed 0.06, L15 0.04, L11 0.04, L14 0.04 | L02 0.51, L15 0.03, L11 0.03, L17 0.03, L14 0.03 | 0.034 / 0.091 / 0.073 / 0.040 |
| uh | 2 | L02 0.43, embed 0.05, L11 0.04, L15 0.04, L14 0.04 | L02 0.49, L15 0.04, L11 0.03, L17 0.03, L14 0.03 | 0.078 / 0.158 / 0.132 / 0.089 |
| uh | 3 | L02 0.42, embed 0.06, L11 0.04, L15 0.04, L14 0.04 | L02 0.49, L15 0.04, L17 0.03, L11 0.03, L14 0.03 | 0.060 / 0.138 / 0.114 / 0.066 |

## D9. Cosine between the two tasks' gradients on steps where both arrive (chance scale 1/√N = 0.000024, N = 1720574976)

| run | seed | steps | median |cos| | 90th pct |cos| | mean cos | fraction > 0 |
|---|---|---|---|---|---|---|
| u | 2 | 54 | 0.0191 | 0.0463 | +0.0078 | 0.61 |
| u | 3 | 59 | 0.0138 | 0.0405 | +0.0012 | 0.53 |
| u | 4 | 71 | 0.0142 | 0.0382 | -0.0027 | 0.51 |
| u | 5 | 65 | 0.0197 | 0.0439 | +0.0035 | 0.58 |
| u | 6 | 56 | 0.0164 | 0.0442 | -0.0002 | 0.50 |
| uh | 2 | 70 | 0.0181 | 0.0433 | +0.0015 | 0.54 |
| uh | 3 | 63 | 0.0148 | 0.0394 | -0.0003 | 0.48 |
| ub2 | 2 | 72 | 0.0164 | 0.0396 | +0.0028 | 0.56 |

## D10. Numbers quoted in the report, recomputed here

- u-s2, rounds 1–48: median pre-clip gradient norm on arrival steps, hard 0.49, companion 2.78
- u-s3, rounds 1–48: median pre-clip gradient norm on arrival steps, hard 0.48, companion 2.72
- u-s4, rounds 1–48: median pre-clip gradient norm on arrival steps, hard 0.46, companion 3.26
- u-s5, rounds 1–48: median pre-clip gradient norm on arrival steps, hard 0.44, companion 2.63
- u-s6, rounds 1–48: median pre-clip gradient norm on arrival steps, hard 0.48, companion 2.80
- uh-s2, rounds 1–48: median pre-clip gradient norm on arrival steps, hard 0.53, companion 1.84
- uh-s3, rounds 1–48: median pre-clip gradient norm on arrival steps, hard 0.41, companion 2.11
- usep-s2, rounds 1–48: median pre-clip gradient norm on arrival steps, hard 0.43, companion 2.83
- usep-s3, rounds 1–48: median pre-clip gradient norm on arrival steps, hard 0.45, companion 2.46
- usep-s4, rounds 1–48: median pre-clip gradient norm on arrival steps, hard 0.47, companion 2.73
- usep-s5, rounds 1–48: median pre-clip gradient norm on arrival steps, hard 0.42, companion 2.19
- usep-s6, rounds 1–48: median pre-clip gradient norm on arrival steps, hard 0.53, companion 2.44
- hard answer length, rounds 33–48, h seeds 2–6: 3532, 2042, 3357, 4749, 3072 tokens
- hard answer length, rounds 33–48, u seeds 2–6: 2537, 2619, 2749, 2557, 2306 tokens
- hard answer length, rounds 33–48, usep seeds 2–6: 4293, 3998, 3333, 4318, 3065 tokens
- change of the mean log-likelihood of stored hard solutions, round 1 → 48, h seeds 2–6: -0.085, -0.147, -0.042, -0.067, -0.180
