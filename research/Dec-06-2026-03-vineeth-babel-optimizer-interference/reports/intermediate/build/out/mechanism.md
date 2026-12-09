# Mechanism diagnostics

Pooled over all valid steps of the listed runs (both seeds where available). Cosine means cover only steps where both task gradients are nonzero (n given). Per-block values are in mechanism.json. Corrected cosine: SGD = identity (equals raw); Muon = AdamW fallback tensors only. Momentum share is logged for SGD and Muon (matrices); s_coord for Adam and Muon (fallback tensors).

| optimizer | condition | runs (valid rounds) | steps | raw cos(g_H,g_R) | corrected cos | cos(u_H,u_R) | joint clip % | mean clip coef | math clip % (sep) | puzzle clip % (sep) | counterfactual joint clip % (sep) | s_coord | scalar EMA share | momentum share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sgd | H | A-sgd-H-s0 (111) | 444 | n/a | n/a | n/a | 4.1 | 0.9858 | n/a | n/a | n/a | n/a | n/a | n/a |
| sgd | HR | A-sgd-HR-s0 (128), A-sgd-HR-s1 (80) | 832 | 0.0262 (n=328) | 0.0262 (n=328) | -0.0454 | 82.9 | 0.5357 | n/a | n/a | n/a | n/a | 0.1311 | 0.1341 |
| adam | H | A-adam-H-s0 (63), A-adam-H-s1 (36) | 396 | n/a | n/a | n/a | 5.1 | 0.9927 | n/a | n/a | n/a | n/a | n/a | n/a |
| adam | HR | A-adam-HR-s0 (67), A-adam-HR-s1 (128) | 780 | 0.0037 (n=500) | 0.0003 (n=499) | -0.0101 | 79.0 | 0.6202 | n/a | n/a | n/a | 0.1466 | 0.1466 | n/a |
| adam | HRsep | A-adam-HRsep-s0 (127), A-adam-HRsep-s1 (7) | 536 | 0.0087 (n=333) | 0.0005 (n=332) | -0.0031 | n/a | n/a | 21.6 | 69.2 | 81.5 | 0.3101 | 0.3101 | n/a |
| soap | H | A-soap-H-s0 (128), A-soap-H-s1 (80) | 832 | n/a | n/a | n/a | 9.9 | 0.9806 | n/a | n/a | n/a | n/a | n/a | n/a |
| soap | HR | A-soap-HR-s0 (128), A-soap-HR-s1 (48) | 704 | 0.0013 (n=449) | -0.0001 (n=448) | -0.0112 | 72.7 | 0.6570 | n/a | n/a | n/a | n/a | 0.1576 | n/a |
| soap | HRsep | A-soap-HRsep-s0 (63), A-soap-HRsep-s1 (43) | 424 | -0.0003 (n=282) | 0.0000 (n=281) | -0.0002 | n/a | n/a | 5.7 | 79.5 | 83.0 | 0.2673 | 0.2690 | n/a |
| muon | H | A-muon-H-s0 (128), A-muon-H-s1 (128) | 1024 | n/a | n/a | n/a | 5.3 | 0.9825 | n/a | n/a | n/a | n/a | n/a | n/a |
| muon | HR | A-muon-HR-s0 (118), A-muon-HR-s1 (64) | 728 | 0.0103 (n=367) | 0.0000 (n=366) | -0.0102 | 55.9 | 0.7946 | n/a | n/a | n/a | 0.2635 | 0.1959 | 0.3212 |

## Math update size relative to the paired math-only run (per 8-round block)

- sgd|HR|s0 (rounds 1-111): b1: 0.755; b2: 0.632; b3: 0.694; b4: 0.572; b5: 0.780; b6: 0.853; b7: 0.469; b8: 0.722; b9: 0.724; b10: 0.635; b11: 0.667; b12: 0.465; b13: 0.752
- sgd|HR|s1: not computed (paired math-only or mixed run absent or no valid rounds)
- sgd|HRsep|s0: not computed (paired math-only or mixed run absent or no valid rounds)
- sgd|HRsep|s1: not computed (paired math-only or mixed run absent or no valid rounds)
- adam|HR|s0 (rounds 1-63): b1: 0.677 (sqrt s 0.365); b2: 0.376 (sqrt s 0.361); b3: 0.351 (sqrt s 0.334); b4: 0.351 (sqrt s 0.322); b5: 0.396 (sqrt s 0.329); b6: 0.369 (sqrt s 0.334); b7: 0.408 (sqrt s 0.336)
- adam|HR|s1 (rounds 1-36): b1: 0.510 (sqrt s 0.364); b2: 0.477 (sqrt s 0.339); b3: 0.358 (sqrt s 0.333); b4: 0.384 (sqrt s 0.324)
- adam|HRsep|s0 (rounds 1-63): b1: 0.992; b2: 0.989; b3: 0.947; b4: 1.001; b5: 1.025; b6: 1.018; b7: 1.069
- adam|HRsep|s1: not computed (no full common block)
- soap|HR|s0 (rounds 1-128): b1: 0.564 [1 steps missing]; b2: 0.593; b3: 0.540; b4: 0.556; b5: 0.543; b6: 0.623; b7: 0.642; b8: 0.552; b9: 0.678; b10: 0.580; b11: 0.562; b12: 0.679; b13: 0.649; b14: 0.568; b15: 0.703; b16: 0.707
- soap|HR|s1 (rounds 1-48): b1: 0.511 [1 steps missing]; b2: 0.515; b3: 0.624; b4: 0.718; b5: 0.751; b6: 0.703
- soap|HRsep|s0 (rounds 1-63): b1: 1.032; b2: 0.975; b3: 1.224; b4: 1.043; b5: 1.000; b6: 0.975; b7: 0.932
- soap|HRsep|s1 (rounds 1-43): b1: 0.990; b2: 0.898; b3: 1.022; b4: 1.085; b5: 1.217
- muon|HR|s0: not computed (u_H attributed on a fraction 0.181 of weights only (Muon: AdamW fallback tensors); not comparable with ||u|| of the H run)
- muon|HR|s1: not computed (u_H attributed on a fraction 0.181 of weights only (Muon: AdamW fallback tensors); not comparable with ||u|| of the H run)
- muon|HRsep|s0: not computed (paired math-only or mixed run absent or no valid rounds)
- muon|HRsep|s1: not computed (paired math-only or mixed run absent or no valid rounds)
