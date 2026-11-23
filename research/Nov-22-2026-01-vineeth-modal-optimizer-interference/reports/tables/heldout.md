# F-heldout — evaluation-only re-run of saved weights (owner-requested extension, 2026-11-23)

pass@1 in % (mean over problems of correct/attempts). held-out: 32 problems × 64 attempts; training: 32 problems × 32 attempts; same model, sampler settings and per-problem seeds.

## hard_heldout

| seed | round | h | u | usep | usep − u | h − u | usep − h | trunc h/u/usep (%) |
|---|---|---|---|---|---|---|---|---|
| 2 | 64 | 3.5 | 3.7 | 4.4 | +0.7 | -0.2 | +0.9 | 3.4/0.3/19.2 |
| 3 | 64 | 4.7 | 4.7 | 4.9 | +0.1 | -0.0 | +0.2 | 3.3/0.6/10.8 |
| 4 | 64 | 9.1 | 5.7 | 3.7 | -2.0 | +3.4 | -5.4 | 20.6/4.1/5.2 |
| 5 | 48 | 6.9 | 3.5 | 7.1 | +3.7 | +3.5 | +0.2 | 17.9/1.0/14.2 |
| 6 | 48 | 3.0 | 3.1 | 4.2 | +1.1 | -0.1 | +1.2 | 2.9/0.3/4.4 |
- usep − u, final weights, seeds [2, 3, 4, 5, 6]: mean +0.72 points; 95% bootstrap over problems [-0.02, +1.50] (pre-set); over seeds then problems [-1.02, +2.57] (audit addition); per seed +0.7, +0.1, -2.0, +3.7, +1.1 (4/5 positive) → no measurable difference
  power: 32 problems × 64 attempts × 5 seeds; SE 0.40 points (problems as unit) → smallest difference detectable with 80% power 1.11; with seeds as a random factor SE 0.91 → 2.56; attempt sampling alone SE 0.28
- h − u, final weights, seeds [2, 3, 4, 5, 6]: mean +1.30 points; 95% bootstrap over problems [+0.58, +2.08] (pre-set); over seeds then problems [-0.30, +3.13] (audit addition); per seed -0.2, -0.0, +3.4, +3.5, -0.1 (2/5 positive) → unresolved
  power: 32 problems × 64 attempts × 5 seeds; SE 0.39 points (problems as unit) → smallest difference detectable with 80% power 1.10; with seeds as a random factor SE 0.88 → 2.47; attempt sampling alone SE 0.29
- usep − h, final weights, seeds [2, 3, 4, 5, 6]: mean -0.58 points; 95% bootstrap over problems [-1.35, +0.18] (pre-set); over seeds then problems [-3.25, +1.37] (audit addition); per seed +0.9, +0.2, -5.4, +0.2, +1.2 (4/5 positive) → -
  power: 32 problems × 64 attempts × 5 seeds; SE 0.39 points (problems as unit) → smallest difference detectable with 80% power 1.10; with seeds as a random factor SE 1.20 → 3.37; attempt sampling alone SE 0.30

## hard_train

| seed | round | h | u | usep | usep − u | h − u | usep − h | trunc h/u/usep (%) |
|---|---|---|---|---|---|---|---|---|
| 2 | 64 | 14.8 | 8.7 | 21.6 | +12.9 | +6.2 | +6.7 | 4.2/0.4/20.3 |
| 3 | 64 | 25.9 | 10.4 | 19.1 | +8.8 | +15.5 | -6.7 | 3.6/1.1/13.8 |
| 4 | 64 | 21.9 | 12.4 | 10.1 | -2.3 | +9.5 | -11.8 | 21.8/5.8/5.8 |
| 5 | 48 | 15.3 | 6.2 | 22.0 | +15.8 | +9.2 | +6.6 | 20.8/1.6/19.5 |
| 6 | 48 | 12.6 | 4.5 | 17.5 | +13.0 | +8.1 | +4.9 | 4.0/0.4/8.7 |
- usep − u, final weights, seeds [2, 3, 4, 5, 6]: mean +9.63 points; 95% bootstrap over problems [+5.47, +14.12] (pre-set); over seeds then problems [+2.83, +15.72] (audit addition); per seed +12.9, +8.8, -2.3, +15.8, +13.0 (4/5 positive) → help
  power: 32 problems × 32 attempts × 5 seeds; SE 2.25 points (problems as unit) → smallest difference detectable with 80% power 6.31; with seeds as a random factor SE 3.33 → 9.33; attempt sampling alone SE 0.53
- h − u, final weights, seeds [2, 3, 4, 5, 6]: mean +9.69 points; 95% bootstrap over problems [+5.31, +14.61] (pre-set); over seeds then problems [+5.59, +14.51] (audit addition); per seed +6.2, +15.5, +9.5, +9.2, +8.1 (5/5 positive) → help
  power: 32 problems × 32 attempts × 5 seeds; SE 2.42 points (problems as unit) → smallest difference detectable with 80% power 6.78; with seeds as a random factor SE 2.28 → 6.37; attempt sampling alone SE 0.54
- usep − h, final weights, seeds [2, 3, 4, 5, 6]: mean -0.06 points; 95% bootstrap over problems [-3.91, +4.12] (pre-set); over seeds then problems [-8.44, +7.32] (audit addition); per seed +6.7, -6.7, -11.8, +6.6, +4.9 (3/5 positive) → -
  power: 32 problems × 32 attempts × 5 seeds; SE 2.10 points (problems as unit) → smallest difference detectable with 80% power 5.89; with seeds as a random factor SE 4.05 → 11.33; attempt sampling alone SE 0.57

## Hard-puzzle companion (D29): uh and uhsep, round-48 weights

| set | seed | uh | uhsep | uhsep − uh | trunc uh/uhsep (%) |
|---|---|---|---|---|---|
| hard_heldout | 2 | 4.1 | 5.7 | +1.6 | 1.2/13.3 |
| hard_heldout | 3 | 7.0 | 6.1 | -0.9 | 3.8/4.2 |
| hard_heldout | mean | | | +0.32 [-0.93, +1.73] (problems resampled) | |
| hard_train | 2 | 5.8 | 13.8 | +8.0 | 2.1/15.1 |
| hard_train | 3 | 10.8 | 20.1 | +9.3 | 5.2/5.1 |
| hard_train | mean | | | +8.64 [+3.96, +14.11] (problems resampled) | |

