# Mechanism diagnostics

Pooled over all valid steps of the listed runs (both seeds where available). Cosine means cover only steps where both task gradients are nonzero (n given). Per-block values are in mechanism.json. Corrected cosine: SGD = identity (equals raw); Muon = AdamW fallback tensors only. Momentum share is logged for SGD and Muon (matrices); s_coord for Adam and Muon (fallback tensors).

| optimizer | condition | runs (valid rounds) | steps | raw cos(g_H,g_R) | corrected cos | cos(u_H,u_R) | joint clip % | mean clip coef | math clip % (sep) | puzzle clip % (sep) | counterfactual joint clip % (sep) | s_coord | scalar EMA share | momentum share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sgd | H | A-sgd-H-s0 (65) | 260 | n/a | n/a | n/a | 2.3 | 0.9891 | n/a | n/a | n/a | n/a | n/a | n/a |
| sgd | HR | A-sgd-HR-s0 (83), A-sgd-HR-s1 (80) | 652 | 0.0275 (n=263) | 0.0275 (n=263) | -0.0470 | 82.8 | 0.5462 | n/a | n/a | n/a | n/a | 0.1369 | 0.1382 |
| adam | HR | A-adam-HR-s0 (64), A-adam-HR-s1 (63) | 508 | 0.0023 (n=340) | 0.0000 (n=339) | -0.0126 | 87.6 | 0.5549 | n/a | n/a | n/a | 0.1161 | 0.1161 | n/a |
| adam | HRsep | A-adam-HRsep-s0 (58) | 232 | 0.0056 (n=142) | 0.0001 (n=141) | -0.0019 | n/a | n/a | 9.1 | 83.2 | 84.9 | 0.2645 | 0.2645 | n/a |
| soap | H | A-soap-H-s0 (91), A-soap-H-s1 (80) | 684 | n/a | n/a | n/a | 7.0 | 0.9886 | n/a | n/a | n/a | n/a | n/a | n/a |
| soap | HR | A-soap-HR-s0 (63), A-soap-HR-s1 (48) | 444 | 0.0024 (n=282) | -0.0001 (n=281) | -0.0149 | 78.2 | 0.6321 | n/a | n/a | n/a | n/a | 0.1536 | n/a |
| muon | H | A-muon-H-s0 (63), A-muon-H-s1 (128) | 764 | n/a | n/a | n/a | 4.5 | 0.9872 | n/a | n/a | n/a | n/a | n/a | n/a |
| muon | HR | A-muon-HR-s0 (62), A-muon-HR-s1 (64) | 504 | 0.0103 (n=294) | -0.0000 (n=293) | -0.0144 | 65.5 | 0.7530 | n/a | n/a | n/a | 0.2531 | 0.1692 | 0.2432 |

## Math update size relative to the paired math-only run (per 8-round block)

- sgd|HR|s0 (rounds 1-65): b1: 0.755; b2: 0.632; b3: 0.694; b4: 0.572; b5: 0.780; b6: 0.853; b7: 0.469; b8: 0.722
- sgd|HR|s1: not computed (paired math-only or mixed run absent or no valid rounds)
- sgd|HRsep|s0: not computed (paired math-only or mixed run absent or no valid rounds)
- sgd|HRsep|s1: not computed (paired math-only or mixed run absent or no valid rounds)
- adam|HR|s0: not computed (paired math-only or mixed run absent or no valid rounds)
- adam|HR|s1: not computed (paired math-only or mixed run absent or no valid rounds)
- adam|HRsep|s0: not computed (paired math-only or mixed run absent or no valid rounds)
- adam|HRsep|s1: not computed (paired math-only or mixed run absent or no valid rounds)
- soap|HR|s0 (rounds 1-63): b1: 0.564 [1 steps missing]; b2: 0.593; b3: 0.540; b4: 0.556; b5: 0.543; b6: 0.623; b7: 0.642
- soap|HR|s1 (rounds 1-48): b1: 0.511 [1 steps missing]; b2: 0.515; b3: 0.624; b4: 0.718; b5: 0.751; b6: 0.703
- soap|HRsep|s0: not computed (paired math-only or mixed run absent or no valid rounds)
- soap|HRsep|s1: not computed (paired math-only or mixed run absent or no valid rounds)
- muon|HR|s0: not computed (u_H attributed on a fraction 0.181 of weights only (Muon: AdamW fallback tensors); not comparable with ||u|| of the H run)
- muon|HR|s1: not computed (u_H attributed on a fraction 0.181 of weights only (Muon: AdamW fallback tensors); not comparable with ||u|| of the H run)
- muon|HRsep|s0: not computed (paired math-only or mixed run absent or no valid rounds)
- muon|HRsep|s1: not computed (paired math-only or mixed run absent or no valid rounds)
