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

## Owner-requested extensions (owner, 2026-11-23 08:39 EST; budget $280; project-instructions §12)

### F-heldout — evaluation only of saved weights (written 2026-11-23 09:05 EST, before any job runs)
- **Question.** Do separate states help on held-out hard problems, or only on the training problems?
- **Models.** Saved bf16 weights (`weights_r<NNN>.safetensors`, the exact weights the sampler used): h, u, usep at
  round 48 for seeds 2–6 (the common point of all seeds) and at round 64 for seeds 2–4 (their final weights); base
  model; uh, uhsep seeds 2–3 at round 48 (hard-puzzle case, F-hardpz-more).
- **Measurement.** 32 held-out hard problems × 64 attempts, and the 32 hard training problems × 32 attempts with the
  same model, so that training fit and held-out ability are measured in the same way. Temperature 1.0, top_p 1.0,
  8,192 tokens, per-problem seeds seed_for(id, "eval") as in every evaluation (paired across models). No training.
- **Predictions.** Account + "fit only": training-set gap as in training (h − u ≈ 6–9 points, usep ≈ h), held-out
  gaps under 1.5 points. Account + "real learning": held-out u below h and usep by 1.5–3 points (rounds 40–64 at 8
  attempts: h 5.1, u 3.5, usep 5.1, base 2.3). Seed 4's usep should be lowest of its seed on both sets.
- **Analysis rule (pre-set here).** Per seed: pass@1 (mean of correct/attempts over problems) of h, u, usep, base on
  each set, and the differences usep − u and h − u. Across seeds 2–6 at round 48: the mean difference with the range
  over seeds and a 95% interval from a bootstrap over problems (10,000 resamples of the 32 problems, the same
  resample for all seeds). Verdict on held-out: **separate states help** if mean(usep − u) ≥ 1.5 points, its interval
  excludes 0, and ≥ 4 of 5 seeds are positive; **no measurable help** if the interval includes 0; otherwise
  **unresolved**. Same rule for h − u (does the slowdown show on held-out?). Round 64 (seeds 2–4) reported beside it.
- **Amended 09:50 EST (D28, money; before any comparison was seen):** the rule is applied to the final weights
  (round 64 for seeds 2–4, round 48 for seeds 5–6); round 48 of seeds 2–4 and the 64-attempt base are dropped.
- **Cannot establish.** 32 held-out problems from one distribution; a difference smaller than ~1 point is below what
  32 problems resolve.
- **Budget.** Measured on the first job (seed 6) before the others are released; expected $15–25 in all.

### F-seed4 — why usep seed 4 restored the step but not learning (written 2026-11-23 09:05 EST)
- From logs only (no cost). Candidate explanations, each with the log quantity that would show it: (a) fewer
  informative hard groups (mixed groups per round) in usep-s4 than h-s4: arrivals per block; (b) a different
  balance of which problems are solved (per-problem success); (c) gradient spikes / clipping hitting the hard state
  (clip rate, pre-clip norm); (d) answer length and truncation; (e) direction: the hard update itself in usep-s4
  points less along the hard-solution likelihood (d_H projections per unit update); (f) the puzzle part of the
  update harming hard math (pred_vs_real comp part, hard likelihood probes); (g) take-off timing noise (compare h,
  usep across all five seeds: is usep-s4 within the spread of h trajectories?). A run is added only if these logs
  cannot separate the explanations.

### F-hardpz-more — deciding the hard-puzzle case (written 2026-11-23 09:05 EST)
- **Why the pre-set H5 test cannot be decided by a further run.** It requires the update-size and success
  conditions "in every seed"; seed 2 already fails two of them (R block 1 = 0.57; gap 3.9 < N), so no added seed
  can make it "supported" — only refuted or still undecided. The open substantive question is the H3 analogue for
  hard puzzles: do separate states remove the (smaller) slowdown?
- **Decisive additions.** (1) held-out and training-set re-evaluation of uh, uhsep s2–s3 (in F-heldout, no new
  training); (2) if money remains after F-heldout: `uh` and `uhsep` seed 4 (48 rounds; `h` s4 exists with the same
  schedule), giving three seeds for the H3-style test "uhsep recovers ≥ 0.5 of the h − uh gap in ≥ 2 of 3 seeds,
  rounds 33–48". Prediction (account): R(uh-s4) ≈ 0.3, R(uhsep-s4) in [0.8, 1.25]; gap h − uh 4–6 points; recovery
  ≥ 0.5. Budget ~$15; released only if committed spend after F-heldout leaves ≥ $17.
