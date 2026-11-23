# Experiment families — study `Nov-22-2026-01-vineeth-modal-optimizer-interference`

Purpose: one entry per family of runs, written before the family runs. Predictions are those of PROJECT.md
section 2 (numeric tests there). Notation: R = U_hard(X)/U_hard(`h`, same seed, block); S = √(cumulative hard
share); N = noise floor (≥ 3 points). All runs: Qwen3-1.7B, 48 rounds (12 for H7), A100-80GB, seeds 2–4.

## F-core — `h`, `u`, `usep` (seeds 2, 3, 4)
- **Question.** Does a shared Adam state cut the hard step to about √(hard share), and do separate states
  restore hard learning (H1, H3)?
- **Competing explanations.** (a) shared divisor (the account); (b) behaviour: puzzles change hard answer length
  or format; (c) direct effect of puzzle updates on hard math; (d) total step size (`usep` steps up to √2 larger);
  (e) seed noise.
- **Held fixed.** Everything of section 4; same hard schedule and sampling seeds per seed in all three arms.
- **Predictions.** Account: R(`u`) ≤ 0.5 in all blocks and within [0.5·S, 2·S] (old logs: R/S ≈ 1.0–1.7,
  F6); R(`usep`) in [0.8, 1.25]; success `usep` ≈ `h` > `u`; puzzles in `usep` ≈ `peasy`. (b) predicts shorter
  or unboxed hard answers in `u` and `usep` alike, so `usep` stays low. (c) predicts `usep` lags too. (d) predicts
  `usep` differs from `h` in both directions on total update norm only.
- **Budget.** 9 runs; cost from the canary.
- **Cannot establish.** With 2–3 seeds no pooled test; a success gap under N is unresolved.

## F-yoked — `hyoked` (seeds 2, 3; `hyoked2` once if the validity check fails)
- **Question.** Is the step cut sufficient to produce `u`'s slowdown (H2)?
- **Predictions.** Account: `hyoked` within N of `u`. Old logs (F6) give a counter-hint: Related cut the hard
  step to ~0.45 without slowing; if `hyoked` stays near `h`, the cut is not sufficient and puzzles act otherwise.
- **Validity.** U_hard(`hyoked`) within 15% of U_hard(`u`) in every block.

## F-hardpz — `uh`, `uhsep` (seeds 2, 3), `phard` (seed 2)
- **Question.** Does the account hold for a companion that is never solved (H5)?
- **Predictions.** R(`uh`) ≤ 0.5 all blocks, no recovery (block 6 ≤ 1.5 × block 1); `uhsep` R in [0.8, 1.25];
  `uh` below `h` by ≥ N; hard puzzles in `uh` ≈ `phard`. If hard-puzzle gradients are small (rare mixed groups),
  the share stays high and the cut is weak: then the account predicts little slowdown, which is still a test.

## F-ref — `peasy`, `phard` (seed 2)
- Puzzle-only references for H3 and H5; also measure what puzzle-only updates do to hard math (d_H projections,
  hard likelihood probes).

## F-memory — `ub2`, `hb2` (seed 2)
- **Question.** Does β2's long memory keep the hard step cut after the puzzles are solved (H4)?
- **Predictions.** R(`ub2`)/R(`u`) ≥ 1.3 in late blocks; within 20% in blocks 1–2. Exploratory (one seed).

## F-event — `hevent` (seed 2)
- **Question.** Does Adam alone boost a rarely-rewarded task by stepping on zero gradients (H6)?
- **Predictions.** Update per arrival A(`hevent`) < A(`h`) in ≥ 5 of 6 blocks; weight distance < 0.9 × `h`.

## F-mech — `unoclip`, `ualt` (seed 2, 12 rounds)
- **Question.** Are clipping or step sharing the cause (H7)?
- **Predictions.** R ≤ 0.5 in rounds 1–12 for both (simulation: no-clip cut is stronger, 0.17).

**Amendment to F-hardpz (2026-11-23, after `phard` s2, F13).** The hard-puzzle pool is learned quickly when
trained (9% → 58% training success in 48 rounds; gradient norm 2.5 → 1.1). Revised prediction of the account for
`uh`: R small in blocks 1–2 (puzzle gradients ~5× hard), then rising as the puzzle gradients shrink and their share
falls; the size of the rise is set by β2's memory (v is a near whole-run average, so slowly). The pre-set H5 test is
unchanged and is reported with this note. `uhsep` is unaffected.

## F-dose — `hlr05`, `hlr2` (seed 2, 48 rounds; follow-up, written 2026-11-23 04:25 EST before the runs)
- **Question.** How does hard-math learning depend on the size of its step? The study so far has three points:
  a cut to ~0.2 (u, hyoked) stalls learning (3–4% vs 10–15%); a ~2× smaller movement (hevent, F19) and the old
  Related cut to ~0.45 (F6) leave learning nearly unchanged. Is the response graded or does it have a knee between
  0.2 and 0.5? And is learning limited by step size at all at lr 2e-6 (would a larger step help, as usep's seed-2
  overshoot might suggest)?
- **Arms.** Hard math alone, everything as `h` (seed 2, same schedule and sampling seeds) except a constant learning
  rate: `hlr05` 1e-6 (×0.5), `hlr2` 4e-6 (×2).
- **Predictions.** (a) Graded (step size is what matters, roughly linearly): hlr05 ≈ midway between hyoked (2.7%)
  and h (9.7%) in rounds 33–48, i.e. ~5–7%; hlr2 above h. (b) Knee (learning insensitive above ~0.5×): hlr05 within
  N of h; then u's slowdown needs a cut well below 0.5, which the shared state gives (R ≈ 0.2). (c) Step size is not
  limiting at 2e-6: hlr2 within N of h (or below, if 4e-6 destabilises — watch clip rate and update norms). usep's
  seed-2 overshoot is then not a step-size effect.
- **Cannot establish.** One seed; N = 4.8 points; differences under N are unresolved.
- **Budget.** 2 × ~$6.5 = ~$13 (committed $190 + $13 + storage ~$8 < $250).

## F-core-more — `h`, `u`, `usep` seeds 5 and 6 (48 rounds; follow-up, written 2026-11-23 06:25 EST before the runs)
- **Question.** Does restoring the step with separate states restore hard learning on average? Three seeds give
  recovery ratios 2.19, 1.02, 0.33 (rounds 33–48) and seed-to-seed spreads of 4.8 (h) and 9.3 (usep) points.
- **Held fixed.** Everything of F-core; new seeds 5 and 6 (schedule and sampling seeds from the seed number).
- **Predictions.** Account (step cut is the cause, F21/F27): mean over seeds of usep ≈ mean of h in rounds 33–48
  (difference < half the seed spread), u below both. Residual coupling (something besides the step): usep's mean
  stays between u and h. Pure take-off noise: usep's spread stays ~2× h's.
- **Analysis rule (pre-set here).** Report each seed, and the mean over seeds 2–6 of usep − h and of h − u with the
  range over seeds; no pooled test (PROJECT.md §8). The pre-set H3 rule ("≥ 2 of 3 seeds") is not changed; the
  extra seeds are reported beside it as follow-up evidence.
- **Budget.** 2 × (h ~$6 + u ~$6.5 + usep ~$8) ≈ $41. Committed after submission ≤ $250 (guard).
