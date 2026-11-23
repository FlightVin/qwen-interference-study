# F-heldout — evaluation-only re-run of saved weights (owner-requested extension, 2026-11-23)

pass@1 in % (mean over problems of correct/attempts). held-out: 32 problems × 64 attempts; training: 32 problems × 32 attempts; same model, sampler settings and per-problem seeds.

## hard_heldout

| seed | round | h | u | usep | usep − u | h − u | usep − h | trunc h/u/usep (%) |
|---|---|---|---|---|---|---|---|---|
| 6 | 48 | 3.0 | 3.1 | 4.2 | +1.1 | -0.1 | +1.2 | 2.9/0.3/4.4 |
- round final, seeds [6]: mean usep − u = +1.07 points, 95% bootstrap over problems [-0.63, +2.83], per seed +1.1 (1/1 positive) → no measurable difference
- round final, seeds [6]: mean h − u = -0.10 points, 95% bootstrap over problems [-1.32, +1.27], per seed -0.1 (0/1 positive) → no measurable difference
- round final, seeds [6]: mean usep − h = +1.17 points, 95% bootstrap over problems [-0.98, +3.42], per seed +1.2 (1/1 positive) → -

## hard_train

| seed | round | h | u | usep | usep − u | h − u | usep − h | trunc h/u/usep (%) |
|---|---|---|---|---|---|---|---|---|
| 6 | 48 | 12.6 | 4.5 | 17.5 | +13.0 | +8.1 | +4.9 | 4.0/0.4/8.7 |
- round final, seeds [6]: mean usep − u = +12.99 points, 95% bootstrap over problems [+5.08, +22.27], per seed +13.0 (1/1 positive) → help
- round final, seeds [6]: mean h − u = +8.11 points, 95% bootstrap over problems [+2.44, +15.23], per seed +8.1 (1/1 positive) → help
- round final, seeds [6]: mean usep − h = +4.88 points, 95% bootstrap over problems [-1.46, +11.91], per seed +4.9 (1/1 positive) → -

