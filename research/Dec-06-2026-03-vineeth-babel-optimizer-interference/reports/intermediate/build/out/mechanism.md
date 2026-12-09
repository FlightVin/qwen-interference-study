# Mechanism diagnostics

Pooled over all valid steps of the listed runs (both seeds where available). Cosine means cover only steps where both task gradients are nonzero (n given). Per-block values are in mechanism.json. Corrected cosine: SGD = identity (equals raw); Muon = AdamW fallback tensors only. Momentum share is logged for SGD and Muon (matrices); s_coord for Adam and Muon (fallback tensors).

| optimizer | condition | runs (valid rounds) | steps | raw cos(g_H,g_R) | corrected cos | cos(u_H,u_R) | joint clip % | mean clip coef | math clip % (sep) | puzzle clip % (sep) | counterfactual joint clip % (sep) | s_coord | scalar EMA share | momentum share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sgd | H | A-sgd-H-s0 (105) | 420 | n/a | n/a | n/a | 4.0 | 0.9861 | n/a | n/a | n/a | n/a | n/a | n/a |
| sgd | HR | A-sgd-HR-s0 (128), A-sgd-HR-s1 (80) | 832 | 0.0262 (n=328) | 0.0262 (n=328) | -0.0454 | 82.9 | 0.5357 | n/a | n/a | n/a | n/a | 0.1311 | 0.1341 |
| adam | HR | A-adam-HR-s0 (64), A-adam-HR-s1 (111) | 700 | 0.0033 (n=456) | 0.0002 (n=455) | -0.0107 | 81.1 | 0.6049 | n/a | n/a | n/a | 0.1352 | 0.1352 | n/a |
| adam | HRsep | A-adam-HRsep-s0 (99) | 396 | 0.0073 (n=258) | 0.0004 (n=257) | -0.0025 | n/a | n/a | 16.9 | 74.0 | 83.3 | 0.2878 | 0.2878 | n/a |
| soap | H | A-soap-H-s0 (128), A-soap-H-s1 (80) | 832 | n/a | n/a | n/a | 9.9 | 0.9806 | n/a | n/a | n/a | n/a | n/a | n/a |
| soap | HR | A-soap-HR-s0 (109), A-soap-HR-s1 (48) | 628 | 0.0013 (n=412) | -0.0001 (n=411) | -0.0120 | 76.0 | 0.6393 | n/a | n/a | n/a | n/a | 0.1534 | n/a |
| soap | HRsep | A-soap-HRsep-s0 (32), A-soap-HRsep-s1 (3) | 140 | -0.0010 (n=89) | 0.0000 (n=88) | -0.0001 | n/a | n/a | 2.9 | 80.0 | 82.1 | 0.2640 | 0.2677 | n/a |
| muon | H | A-muon-H-s0 (103), A-muon-H-s1 (128) | 924 | n/a | n/a | n/a | 4.5 | 0.9875 | n/a | n/a | n/a | n/a | n/a | n/a |
| muon | HR | A-muon-HR-s0 (95), A-muon-HR-s1 (64) | 636 | 0.0098 (n=340) | -0.0000 (n=339) | -0.0115 | 59.1 | 0.7787 | n/a | n/a | n/a | 0.2577 | 0.1824 | 0.2822 |

## Math update size relative to the paired math-only run (per 8-round block)

- sgd|HR|s0 (rounds 1-105): b1: 0.755; b2: 0.632; b3: 0.694; b4: 0.572; b5: 0.780; b6: 0.853; b7: 0.469; b8: 0.722; b9: 0.724; b10: 0.635; b11: 0.667; b12: 0.465; b13: 0.752
- sgd|HR|s1: not computed (paired math-only or mixed run absent or no valid rounds)
- sgd|HRsep|s0: not computed (paired math-only or mixed run absent or no valid rounds)
- sgd|HRsep|s1: not computed (paired math-only or mixed run absent or no valid rounds)
- adam|HR|s0: not computed (paired math-only or mixed run absent or no valid rounds)
- adam|HR|s1: not computed (paired math-only or mixed run absent or no valid rounds)
- adam|HRsep|s0: not computed (paired math-only or mixed run absent or no valid rounds)
- adam|HRsep|s1: not computed (paired math-only or mixed run absent or no valid rounds)
- soap|HR|s0 (rounds 1-109): b1: 0.564 [1 steps missing]; b2: 0.593; b3: 0.540; b4: 0.556; b5: 0.543; b6: 0.623; b7: 0.642; b8: 0.552; b9: 0.678; b10: 0.580; b11: 0.562; b12: 0.679; b13: 0.649
- soap|HR|s1 (rounds 1-48): b1: 0.511 [1 steps missing]; b2: 0.515; b3: 0.624; b4: 0.718; b5: 0.751; b6: 0.703
- soap|HRsep|s0 (rounds 1-32): b1: 1.032; b2: 0.975; b3: 1.224; b4: 1.043
- soap|HRsep|s1: not computed (no full common block)
- muon|HR|s0: not computed (u_H attributed on a fraction 0.181 of weights only (Muon: AdamW fallback tensors); not comparable with ||u|| of the H run)
- muon|HR|s1: not computed (u_H attributed on a fraction 0.181 of weights only (Muon: AdamW fallback tensors); not comparable with ||u|| of the H run)
- muon|HRsep|s0: not computed (paired math-only or mixed run absent or no valid rounds)
- muon|HRsep|s1: not computed (paired math-only or mixed run absent or no valid rounds)
