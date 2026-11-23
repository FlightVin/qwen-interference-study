# F-heldout — evaluation-only re-run of saved weights (owner-requested extension, 2026-11-23)

pass@1 in % (mean over problems of correct/attempts). held-out: 32 problems × 64 attempts; training: 32 problems × 32 attempts; same model, sampler settings and per-problem seeds.

## hard_heldout

| seed | round | h | u | usep | usep − u | h − u | usep − h | trunc h/u/usep (%) |
|---|---|---|---|---|---|---|---|---|
| 2 | 64 | 3.5 | 3.7 | 4.4 | +0.7 | -0.2 | +0.9 | 3.4/0.3/19.2 |
| 3 | 64 | 4.7 | 4.7 | 4.9 | +0.1 | -0.0 | +0.2 | 3.3/0.6/10.8 |
| 6 | 48 | 3.0 | 3.1 | 4.2 | +1.1 | -0.1 | +1.2 | 2.9/0.3/4.4 |
- round final, seeds [2, 3, 6]: mean usep − u = +0.65 points, 95% bootstrap over problems [-0.39, +1.82], per seed +0.7, +0.1, +1.1 (3/3 positive) → no measurable difference
- round final, seeds [2, 3, 6]: mean h − u = -0.11 points, 95% bootstrap over problems [-1.01, +0.83], per seed -0.2, -0.0, -0.1 (0/3 positive) → no measurable difference
- round final, seeds [2, 3, 6]: mean usep − h = +0.76 points, 95% bootstrap over problems [-0.24, +1.81], per seed +0.9, +0.2, +1.2 (3/3 positive) → -

## hard_train

| seed | round | h | u | usep | usep − u | h − u | usep − h | trunc h/u/usep (%) |
|---|---|---|---|---|---|---|---|---|
| 2 | 64 | 14.8 | 8.7 | 21.6 | +12.9 | +6.2 | +6.7 | 4.2/0.4/20.3 |
| 3 | 64 | 25.9 | 10.4 | 19.1 | +8.8 | +15.5 | -6.7 | 3.6/1.1/13.8 |
| 6 | 48 | 12.6 | 4.5 | 17.5 | +13.0 | +8.1 | +4.9 | 4.0/0.4/8.7 |
- round final, seeds [2, 3, 6]: mean usep − u = +11.56 points, 95% bootstrap over problems [+5.86, +18.13], per seed +12.9, +8.8, +13.0 (3/3 positive) → help
- round final, seeds [2, 3, 6]: mean h − u = +9.93 points, 95% bootstrap over problems [+5.37, +15.07], per seed +6.2, +15.5, +8.1 (3/3 positive) → help
- round final, seeds [2, 3, 6]: mean usep − h = +1.63 points, 95% bootstrap over problems [-4.13, +7.52], per seed +6.7, -6.7, +4.9 (2/3 positive) → -

