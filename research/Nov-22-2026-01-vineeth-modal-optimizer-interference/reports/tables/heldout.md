# F-heldout — evaluation-only re-run of saved weights (owner-requested extension, 2026-11-23)

pass@1 in % (mean over problems of correct/attempts). held-out: 32 problems × 64 attempts; training: 32 problems × 32 attempts; same model, sampler settings and per-problem seeds.

## hard_heldout

| seed | round | h | u | usep | usep − u | h − u | usep − h | trunc h/u/usep (%) |
|---|---|---|---|---|---|---|---|---|
| 2 | 64 | 3.5 | 3.7 | 4.4 | +0.7 | -0.2 | +0.9 | 3.4/0.3/19.2 |
| 3 | 64 | 4.7 | 4.7 | 4.9 | +0.1 | -0.0 | +0.2 | 3.3/0.6/10.8 |
| 6 | 48 | 3.0 | 3.1 | 4.2 | +1.1 | -0.1 | +1.2 | 2.9/0.3/4.4 |
- usep − u, final weights, seeds [2, 3, 6]: mean +0.65 points; 95% bootstrap over problems [-0.39, +1.82] (pre-set); over seeds then problems [-0.39, +1.84] (audit addition); per seed +0.7, +0.1, +1.1 (3/3 positive) → no measurable difference
- h − u, final weights, seeds [2, 3, 4, 5, 6]: mean +1.30 points; 95% bootstrap over problems [+0.58, +2.08] (pre-set); over seeds then problems [-0.30, +3.13] (audit addition); per seed -0.2, -0.0, +3.4, +3.5, -0.1 (2/5 positive) → unresolved
- usep − h, final weights, seeds [2, 3, 6]: mean +0.76 points; 95% bootstrap over problems [-0.29, +1.77] (pre-set); over seeds then problems [-0.36, +2.00] (audit addition); per seed +0.9, +0.2, +1.2 (3/3 positive) → -

## hard_train

| seed | round | h | u | usep | usep − u | h − u | usep − h | trunc h/u/usep (%) |
|---|---|---|---|---|---|---|---|---|
| 2 | 64 | 14.8 | 8.7 | 21.6 | +12.9 | +6.2 | +6.7 | 4.2/0.4/20.3 |
| 3 | 64 | 25.9 | 10.4 | 19.1 | +8.8 | +15.5 | -6.7 | 3.6/1.1/13.8 |
| 6 | 48 | 12.6 | 4.5 | 17.5 | +13.0 | +8.1 | +4.9 | 4.0/0.4/8.7 |
- usep − u, final weights, seeds [2, 3, 6]: mean +11.56 points; 95% bootstrap over problems [+5.86, +18.13] (pre-set); over seeds then problems [+6.22, +16.93] (audit addition); per seed +12.9, +8.8, +13.0 (3/3 positive) → help
- h − u, final weights, seeds [2, 3, 4, 5, 6]: mean +9.69 points; 95% bootstrap over problems [+5.31, +14.61] (pre-set); over seeds then problems [+5.59, +14.51] (audit addition); per seed +6.2, +15.5, +9.5, +9.2, +8.1 (5/5 positive) → help
- usep − h, final weights, seeds [2, 3, 6]: mean +1.63 points; 95% bootstrap over problems [-3.94, +7.68] (pre-set); over seeds then problems [-7.45, +9.67] (audit addition); per seed +6.7, -6.7, +4.9 (2/3 positive) → -

