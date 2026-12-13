# Mechanism diagnostics

Pooled over all valid steps of the listed runs (both seeds where available). Cosine means cover only steps where both task gradients are nonzero (n given). Per-block values are in mechanism.json. Corrected cosine: SGD = identity (equals raw); Muon = AdamW fallback tensors only. Momentum share is logged for SGD and Muon (matrices); s_coord for Adam and Muon (fallback tensors).

| optimizer | condition | runs (valid rounds) | steps | raw cos(g_H,g_R) | corrected cos | cos(u_H,u_R) | joint clip % | mean clip coef | math clip % (sep) | puzzle clip % (sep) | counterfactual joint clip % (sep) | s_coord | scalar EMA share | momentum share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sgd | H | A-sgd-H-s0 (111) | 444 | n/a | n/a | n/a | 4.1 | 0.9858 | n/a | n/a | n/a | n/a | n/a | n/a |
| sgd | HR | A-sgd-HR-s0 (128), A-sgd-HR-s1 (80) | 832 | 0.0262 (n=328) | 0.0262 (n=328) | -0.0454 | 82.9 | 0.5357 | n/a | n/a | n/a | n/a | 0.1311 | 0.1341 |
| adam | H | A-adam-H-s0 (128), A-adam-H-s1 (128) | 1024 | n/a | n/a | n/a | 8.2 | 0.9869 | n/a | n/a | n/a | n/a | n/a | n/a |
| adam | HR | A-adam-HR-s0 (128), A-adam-HR-s1 (128) | 1024 | 0.0045 (n=683) | 0.0004 (n=682) | -0.0092 | 78.4 | 0.6406 | n/a | n/a | n/a | 0.1539 | 0.1539 | n/a |
| adam | HRsep | A-adam-HRsep-s0 (128), A-adam-HRsep-s1 (128) | 1024 | 0.0109 (n=644) | 0.0010 (n=643) | -0.0042 | n/a | n/a | 15.0 | 68.6 | 78.0 | 0.3036 | 0.3036 | n/a |
| soap | H | A-soap-H-s0 (128), A-soap-H-s1 (128) | 1024 | n/a | n/a | n/a | 11.9 | 0.9736 | n/a | n/a | n/a | n/a | n/a | n/a |
| soap | HR | A-soap-HR-s0 (128), A-soap-HR-s1 (128) | 1024 | 0.0011 (n=585) | -0.0000 (n=584) | -0.0092 | 60.7 | 0.7289 | n/a | n/a | n/a | n/a | 0.2037 | n/a |
| soap | HRsep | A-soap-HRsep-s0 (128), A-soap-HRsep-s1 (128) | 1024 | 0.0002 (n=539) | 0.0000 (n=538) | -0.0004 | n/a | n/a | 10.5 | 54.4 | 62.6 | 0.3429 | 0.3435 | n/a |
| muon | H | A-muon-H-s0 (128), A-muon-H-s1 (128) | 1024 | n/a | n/a | n/a | 5.3 | 0.9825 | n/a | n/a | n/a | n/a | n/a | n/a |
| muon | HR | A-muon-HR-s0 (128), A-muon-HR-s1 (128) | 1024 | 0.0112 (n=470) | 0.0000 (n=469) | -0.0074 | 51.0 | 0.8141 | n/a | n/a | n/a | 0.2719 | 0.2082 | 0.3151 |
| muon | HRsep | A-muon-HRsep-s0 (128), A-muon-HRsep-s1 (128) | 1024 | 0.0132 (n=251) | 0.0001 (n=250) | -0.0018 | n/a | n/a | 2.6 | 35.3 | 40.0 | 0.3604 | 0.2500 | 0.1831 |

## Math update size relative to the paired math-only run (per 8-round block)

- sgd|HR|s0 (rounds 1-111): b1: 0.755; b2: 0.632; b3: 0.694; b4: 0.572; b5: 0.780; b6: 0.853; b7: 0.469; b8: 0.722; b9: 0.724; b10: 0.635; b11: 0.667; b12: 0.465; b13: 0.752
- sgd|HR|s1: not computed (paired math-only or mixed run absent or no valid rounds)
- sgd|HRsep|s0: not computed (paired math-only or mixed run absent or no valid rounds)
- sgd|HRsep|s1: not computed (paired math-only or mixed run absent or no valid rounds)
- adam|HR|s0 (rounds 1-128): b1: 0.677 (sqrt s 0.365); b2: 0.376 (sqrt s 0.361); b3: 0.351 (sqrt s 0.334); b4: 0.351 (sqrt s 0.322); b5: 0.396 (sqrt s 0.329); b6: 0.369 (sqrt s 0.334); b7: 0.408 (sqrt s 0.336); b8: 0.420 (sqrt s 0.339); b9: 0.506 (sqrt s 0.354); b10: 0.501 (sqrt s 0.371); b11: 0.581 (sqrt s 0.386); b12: 0.568 (sqrt s 0.405); b13: 0.587 (sqrt s 0.423); b14: 0.614 (sqrt s 0.442); b15: 0.625 (sqrt s 0.463); b16: 0.670 (sqrt s 0.483)
- adam|HR|s1 (rounds 1-128): b1: 0.510 (sqrt s 0.364); b2: 0.477 (sqrt s 0.339); b3: 0.358 (sqrt s 0.333); b4: 0.384 (sqrt s 0.324); b5: 0.357 (sqrt s 0.339); b6: 0.401 (sqrt s 0.338); b7: 0.384 (sqrt s 0.341); b8: 0.444 (sqrt s 0.351); b9: 0.511 (sqrt s 0.369); b10: 0.481 (sqrt s 0.387); b11: 0.615 (sqrt s 0.413); b12: 0.699 (sqrt s 0.450); b13: 0.619 (sqrt s 0.477); b14: 0.636 (sqrt s 0.493); b15: 0.635 (sqrt s 0.513); b16: 0.640 (sqrt s 0.527)
- adam|HRsep|s0 (rounds 1-128): b1: 0.992; b2: 0.989; b3: 0.947; b4: 1.001; b5: 1.025; b6: 1.018; b7: 1.069; b8: 1.218; b9: 1.200; b10: 1.154; b11: 1.202; b12: 1.109; b13: 1.178; b14: 1.043; b15: 0.996; b16: 1.026
- adam|HRsep|s1 (rounds 1-128): b1: 0.976; b2: 1.078; b3: 1.029; b4: 1.012; b5: 1.011; b6: 1.015; b7: 0.947; b8: 0.913; b9: 1.031; b10: 0.908; b11: 0.949; b12: 1.008; b13: 0.980; b14: 1.041; b15: 1.043; b16: 1.012
- soap|HR|s0 (rounds 1-128): b1: 0.564 [1 steps missing]; b2: 0.593; b3: 0.540; b4: 0.556; b5: 0.543; b6: 0.623; b7: 0.642; b8: 0.552; b9: 0.678; b10: 0.580; b11: 0.562; b12: 0.679; b13: 0.649; b14: 0.568; b15: 0.703; b16: 0.707
- soap|HR|s1 (rounds 1-128): b1: 0.511 [1 steps missing]; b2: 0.515; b3: 0.624; b4: 0.718; b5: 0.751; b6: 0.703; b7: 0.720; b8: 0.773; b9: 0.802; b10: 0.722; b11: 0.649; b12: 0.630; b13: 0.633; b14: 0.729; b15: 0.626; b16: 0.711
- soap|HRsep|s0 (rounds 1-128): b1: 1.032; b2: 0.975; b3: 1.224; b4: 1.043; b5: 1.000; b6: 0.975; b7: 0.932; b8: 0.862; b9: 0.958; b10: 0.997; b11: 0.860; b12: 0.875; b13: 0.985; b14: 0.829; b15: 0.900; b16: 1.081
- soap|HRsep|s1 (rounds 1-128): b1: 0.965; b2: 0.984; b3: 1.030; b4: 1.246; b5: 1.161; b6: 1.005; b7: 1.004; b8: 1.195; b9: 1.032; b10: 0.949; b11: 1.046; b12: 0.915; b13: 0.908; b14: 0.921; b15: 1.035; b16: 0.857
- muon|HR|s0: not computed (u_H attributed on a fraction 0.181 of weights only (Muon: AdamW fallback tensors); not comparable with ||u|| of the H run)
- muon|HR|s1: not computed (u_H attributed on a fraction 0.181 of weights only (Muon: AdamW fallback tensors); not comparable with ||u|| of the H run)
- muon|HRsep|s0 (rounds 1-128): b1: 0.966; b2: 0.975; b3: 0.974; b4: 0.989; b5: 0.966; b6: 0.966; b7: 0.984; b8: 0.962; b9: 0.981; b10: 1.029; b11: 1.030; b12: 1.058; b13: 1.053; b14: 0.857; b15: 0.463; b16: 0.311
- muon|HRsep|s1 (rounds 1-128): b1: 1.014; b2: 1.008; b3: 1.016; b4: 0.998; b5: 0.993; b6: 0.985; b7: 0.975; b8: 0.979; b9: 1.013; b10: 0.989; b11: 0.949; b12: 0.895; b13: 0.864; b14: 0.857; b15: 0.829; b16: 0.847
