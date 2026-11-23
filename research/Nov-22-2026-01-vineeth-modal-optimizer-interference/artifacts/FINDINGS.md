# FINDINGS — study `Nov-22-2026-01-vineeth-modal-optimizer-interference` — append-only

<!-- `mx harvest` appends one line per harvested run. Add a dated entry F<n> for every durable conclusion:
     the claim, the comparison, the numbers with denominators and uncertainty (and what the interval covers:
     evaluation problems or training seeds), the result paths, and how you verified it. Mark each entry
     exploratory or confirmed. Correct an entry by appending a dated CORRECTION; never edit history. -->

- **F1 (2026-11-21, simulation, exploratory) — a shared Adam state slows the task with the smaller gradients,
  with perpendicular gradients and no clipping needed.** Script `artifacts/sim/adam_share.py`, output
  `artifacts/sim/output.txt`. Setup: 4,096 weights, 192 steps, 12 random seeds; a hard task with a gradient in
  40% of steps; a companion with gradients 4 times larger that arrives every step and goes quiet (30% of steps)
  after step 64; expected gradients of the two tasks perpendicular; arrival rates fixed, so there is no feedback
  from success. Metric: movement along the hard task's true direction, relative to the hard task alone (= 1.00).

  | Optimizer | Hard | Companion |
  |---|---|---|
  | one shared Adam state, clip 1.0 | 0.25 | 0.97 |
  | same, no clipping | 0.17 | 0.98 |
  | one dataset per step, shared state, matched step budget | 0.26 | 0.65 |
  | separate Adam state per task | 1.00 | 1.00 |
  | each task rescaled to equal average squared gradient, shared state, lr × √2 | 1.01 | 1.01 |
  | separate states, a state steps only when its task has a gradient | 0.64 | 0.87 |
  | shared state, β2 = 0.95 | 0.32 | 1.06 |

  Further results in the output: a companion that stays rare forever (40% of steps) gives hard 0.39 under a shared
  state; an equal-size companion gives hard 0.56; a companion 4 times smaller gives hard 0.93 and companion 0.33
  (the cost moves to the smaller task). Alone, progress follows √f for arrival rate f (0.71, 0.50, 0.28 at
  f = 0.5, 0.25, 0.1); stepping only on arrivals gives f (0.52, 0.26, 0.10). With β2 = 0.95 the hard task's
  relative progress per 32-step window recovers to 0.77 after the companion goes quiet, against 0.45 with 0.999.
  Standard deviations over seeds are 0.02–0.07.
  **Limits.** This is arithmetic on synthetic gradients: dense random directions, fixed arrival rates, no model,
  no sampling. It shows what the optimizer does to two perpendicular gradient streams. It does not show that the
  language-model runs behave this way; hypotheses H1–H7 of PROJECT.md test that.
- 2026-11-23 harvested `s01-verify-data` job `fc-01M8308KWC761ERNTW2JFHM47K` sha `c70043a` recipe `5465e84` state COMPLETED used 0:02:18 (est. $0.005) -> `artifacts/results/s01-verify-data/` (3 files, 16.8 KB)

- **F2 (2026-11-22, verified) — the phase-2 main-study data is on the `/data` Volume and intact.** Location:
  `/data/phase2-main-study/` on Volume `qis-data` (448 MB, 5,358 files, with `MANIFEST.sha256`). Source: Babel,
  `/data/user_data/vineethb/arnav/deep_rl_project/data` (staged by Slurm job 11250779) and
  `~/arnav/drl-results`, `~/arnav/drl-logs`. Laptop copy: `../babel-export/` beside the repository (not in git).
  Run `s01-verify-data` recomputed every hash on Modal: 0 of 5,358 mismatched or missing
  (`artifacts/results/s01-verify-data/verify.json`).

  | Path under `/data/phase2-main-study/` | Contents |
  |---|---|
  | `data/final/` | the seven dataset files that `scripts/train_grpo.py` loads, plus older versions |
  | `data/runs/<run>/` | `rounds.jsonl`, `run.json`, `eval_r*.json`, and `samples/` (every sampled answer per round, gzip) for 10 runs of 128 rounds and 6 short pilots |
  | `data/screening/`, `data/candidates/`, `data/raw/` | screening counts, candidate pools, the raw Omni-MATH and MATH-500 files |
  | `drl-results/`, `drl-logs/` | harvested results and Slurm logs of every phase-2 job |

  Dataset files (SHA-256, first 12 characters): `hard_train.json` 32 items `bdc13de7fc30`; `hard_heldout.json`
  32 items `f42c448591e3`, no ID shared with the training set; `companion_unrelated.json` 64 items
  `4d1216f3822e` (22 word sorting, 21 letter jumble, 21 spell backward); `companion_related.json` 62
  `1c582b3d049a`; `companion_conflicting.json` 59 `3f6fa2d59c2a`; `companion_guided.json` 32 `46050310373f`;
  `math500_check.json` 100 `6ad274fd7956`. Each hard problem stores 2–4 correct solutions.
  **Not copied:** model weights (16-bit weights at rounds 64 and 128 of each 128-round run, 3.2 GB each, remain on
  Babel), the model cache, the Python environment, `raw_outputs/` (148 MB of screening texts). The two
  `ckpt.pt.tmp` files on Babel (20 GB each) are unfinished writes, not usable checkpoints.
- **F3 (2026-11-22, verified) — the per-task split of the applied update was logged for seed 1 only.** In the
  128-round logs, `steps[].update` (hard and companion parts of the Adam update) is present in all 128 rounds of
  `hard-s1`, `unrelated-s1`, `related-s1`, in rounds 116–128 of `related-s0`, and in no round of `hard-s0` and
  `unrelated-s0`. Gradient norms of each task (`norm_hard`, `norm_comp`, `grad_norm_preclip`) are in every round
  of every run. Consequence: the free check of hypothesis H1 on update sizes has one seed; on gradient shares it
  has two.
- 2026-11-23 harvested `s01-verify-wandb` job `fc-01M831SP9N1N6XH58ZHRE1R9SM` sha `7fd72aa` recipe `6877383` state COMPLETED used 0:00:01 (est. $0.000) -> `artifacts/results/s01-verify-wandb/` (3 files, 5.0 KB)

- **F4 (2026-11-22, old logs, exploratory: one seed) — in the main study the hard part of the update was about
  one fifth of the Hard-only update, close to √(hard share).** From `../babel-export/data/runs/`
  `unrelated-s1-r128` and `hard-s1-r128`. Per block of 8 rounds: R = (sum of `update.norm_u_hard` in Unrelated) /
  (sum of `update.norm_u` in Hard only); S = √(cumulative hard share), from `norm_hard`, `norm_comp` and
  `clip_coef`.

  | Rounds | R | S | Hard success, Unrelated / Hard only (%) | Puzzle success (%) | Steps with a puzzle gradient |
  |---|---|---|---|---|---|
  | 1–8 | 0.21 | 0.12 | 2.9 / 3.1 | 48 | 32 of 32 |
  | 9–16 | 0.20 | 0.12 | 2.9 / 1.4 | 61 | 32 |
  | 17–24 | 0.21 | 0.16 | 3.3 / 5.1 | 70 | 29 |
  | 25–32 | 0.15 | 0.15 | 4.7 / 7.0 | 78 | 31 |
  | 33–40 | 0.30 | 0.19 | 6.2 / 10.4 | 89 | 21 |
  | 41–48 | 0.22 | 0.21 | 10.2 / 14.1 | 88 | 23 |
  | 49–56 | 0.27 | 0.22 | 8.0 / 15.6 | 91 | 16 |
  | 57–64 | 0.29 | 0.23 | 12.3 / 17.2 | 93 | 19 |

  R is 0.15–0.30 in every block and within a factor of 2 of S. R stays low after the puzzles pass 88% success
  and stop giving a gradient in a third of the steps, as a divisor with a long memory predicts. Limits: one
  seed (the update split was not logged for seed 0, F3); the two runs differ in which steps carry a hard
  gradient; computed with a throwaway script, to be redone by the study's analysis code.
- **F5 (2026-11-22, old logs) — scale of the effect and cost in the first 48 rounds.** Hard training success, mean
  over rounds 33–48 (rounds 1–48 in brackets), seeds 0 / 1: Hard only 12.4 / 12.2 (7.7 / 6.8); Unrelated 2.6 / 8.2
  (2.4 / 5.1); Related 11.0 / 14.8 (6.4 / 8.6). So the gap Hard only − Unrelated is 9.8 and 4.0 points in rounds
  33–48, and 5.2 and 1.8 over rounds 1–48; two seeds of one arm differ by up to 5.6 points. In rounds 49–64 the
  gap is 13.4 and 6.2. Steps with a hard gradient in rounds 1–48: 87 and 93 of 192 in Hard only, 57 and 78 in
  Unrelated. Mean gradient norm before clipping: hard 0.50–0.53, easy puzzles 2.8–3.4. Time per round: 2.3–3.1
  minutes (Related up to 4.4). One evaluation of 1,024 hard attempts plus MATH-500 took 22–38 minutes. A round
  record is 24 KB. `trainer_peak_gb` reads 49.7 (Hard only) and 52.9 (joint) on an L40S, above the card's memory
  and above the 39 GiB of the phase-2 notes; unexplained.
- 2026-11-23 harvested `mx-smoke` job `fc-01M833P272A56CT1QK84S5MG2D` sha `115c206` recipe `f83dea1` state COMPLETED used 0:00:01 (est. $0.000) -> `artifacts/results/mx-smoke/` (3 files, 5.0 KB)
- 2026-11-23 harvested `mx-smoke-dep` job `fc-01M833P6V0HPHV2B86845R17PJ` sha `115c206` recipe `4a3cba8` state COMPLETED used 0:00:01 (est. $0.000) -> `artifacts/results/mx-smoke-dep/` (3 files, 4.6 KB)
- 2026-11-23 harvested `mx-smoke-resume` job `fc-01M833P4ZTE87GC4E448JDZ0EY` sha `115c206` recipe `be3e333` state COMPLETED used 0:00:32 (est. $0.000) -> `artifacts/results/mx-smoke-resume/` (3 files, 4.7 KB)
- 2026-11-23 harvested `mx-smoke-gpu` job `fc-01M833P75B9SNV4DT99QMCP98E` sha `115c206` recipe `6bc4f81` state COMPLETED used 0:00:00 (est. $0.000) -> `artifacts/results/mx-smoke-gpu/` (3 files, 4.4 KB)
- **F6 (2026-11-22, old logs, exploratory: one seed for R, two for shares) — in the main study the hard update
  followed √(hard share) at about 1.0–1.7 times S; a Related companion cut the hard step almost as much as its
  share predicts, yet did not slow hard learning.** Script `reports/build/old_runs.py` (rerun gives identical
  output), tables `reports/old_runs/old_runs.md`, numbers `reports/old_runs/old_runs.json`; replaces the
  throwaway calculation of F4. Rounds 1–48 → 49–128:
  - Unrelated seed 1: R = 0.22 → 0.37, S = 0.21 → 0.34. Per block R/S = 0.99–1.70 (above 1 in 15 of 16
    blocks); all 16 blocks inside [0.5·S, 2·S]; R ≤ 0.5 in blocks 1–6. Across blocks R correlates with S at
    0.91 and with the hard arrival ratio at 0.04.
  - Cumulative hard share at round 48 / 128: Unrelated 0.035 / 0.111 (seed 0), 0.044 / 0.118 (seed 1);
    Related 0.22 / 0.33 and 0.23 / 0.31. Median pre-clip gradient norm: hard 0.41–0.63; easy puzzles 2.1–2.7;
    Related math 0.6–0.8. Clip rate in rounds 1–48: Unrelated 0.87, Related 0.18, Hard only 0.01.
  - Related seed 1: R = 0.42 (rounds 2–48; round 1's first Adam step splits into large cancelling parts) and
    0.48 (49–128), close to S = 0.48–0.55. Yet hard training success of Related equals or beats Hard only
    (rounds 49–128: 0.263 vs 0.240, seed 1). **So a step cut to about 0.45 does not by itself predict a
    slowdown.** Either the hard task is insensitive to its step size in this range, or Related's own updates
    move hard math forward (they share the task). H2 (`hyoked`) decides between "cut alone suffices" and this.
  - The hard update keeps moving on steps without a hard gradient, at about 74% of its size on steps with one
    (momentum).
  - The projection of Hard only's own updates on the hard direction is negative (−329 and −396 ×1e-4 per
    range), and the direction's norm grows about 70-fold over training. The likelihood of the stored correct
    solutions is therefore not a progress signal in these runs; treat projections on it as a measure of
    likelihood change only.
  - Hard answers: missing `\boxed{` is almost entirely truncation. Unrelated seed 0 answers stay short
    (2148 → 2611 tokens against 2743 → 4118 in Hard only seed 1).
  - Data faults: gradient-norm spikes (Hard only seed 0 round 120: 2.2e10; Related rounds 71, 108, 112, 122:
    4e2–2.8e4); medians are used for norms.
- 2026-11-23 harvested `s01-tests` job `fc-01M834FEEVXBMA4AWNRHK7F5YC` sha `56271e5` recipe `23d9f0a` state COMPLETED used 0:05:49 (est. $0.049) -> `artifacts/results/s01-tests/` (8 files, 61.9 KB)
- 2026-11-23 harvested `s01-pools` job `fc-01M834N8JFBDTXG4ZB69BPCCJ6` sha `e0f8926` recipe `ad1c2d6` state FAILED used 0:00:03 (est. $0.003) -> `artifacts/results/s01-pools/` (2 files, 4.7 KB)
- 2026-11-23 harvested `mx-smoke` job `fc-01M834T3WXF0MDYV0MRW8K0HN0` sha `e295dd1` recipe `f83dea1` state COMPLETED used 0:00:01 (est. $0.000) -> `artifacts/results/mx-smoke/` (3 files, 5.0 KB)
- 2026-11-23 harvested `mx-smoke-dep` job `fc-01M834TBATP63H9NWAFQD2JWXR` sha `e295dd1` recipe `4a3cba8` state COMPLETED used 0:00:01 (est. $0.000) -> `artifacts/results/mx-smoke-dep/` (3 files, 4.6 KB)
- 2026-11-23 harvested `mx-smoke-resume` job `fc-01M834T9R7XCKCK8YN4V858M7F` sha `e295dd1` recipe `be3e333` state COMPLETED used 0:00:32 (est. $0.000) -> `artifacts/results/mx-smoke-resume/` (3 files, 4.7 KB)
- 2026-11-23 harvested `mx-smoke-gpu` job `fc-01M834TD6QE837R8G4KT2DVX19` sha `e295dd1` recipe `6bc4f81` state COMPLETED used 0:00:00 (est. $0.000) -> `artifacts/results/mx-smoke-gpu/` (3 files, 4.4 KB)
- 2026-11-23 harvested `s01-canary` job `fc-01M834N6JV4DWT2CB9N99YF5Q6` sha `e0f8926` recipe `c68881f` state COMPLETED used 0:25:30 (est. $1.441) -> `artifacts/results/s01-canary/` (15 files, 309.6 KB)
- **F7 (2026-11-23, verified) — easy-puzzle likelihood probes built (PROJECT.md §5.4).** `/data/<study>/pools/
  probes_easy.json`, SHA-256 `c035275d217b…`, 32 problems (word_sorting 11, letter_jumble 11, spell_backward 10, by
  sorted ID with ≥ 2 correct of 16), the first 2 correct answers of each; mean length of correct answers 240
  tokens. Base success on the 64 easy training puzzles in this sampling: 47.9% (seed `seed_for(id, 'probe-easy')`,
  16 attempts each); every puzzle had ≥ 3 correct of 16. Copy and manifest in `artifacts/results/s01-canary/pools/`.
- **F8 (2026-11-23, canary, 3 rounds, seed 2) — the full protocol runs on one A100-80GB in both state modes.**
  Weight sync exact (layer-0 q_proj bf16 equal after every round); vLLM vs trainer log-probabilities differ by
  0.007–0.008 nats per token on a stored solution; resume from a round-2 checkpoint in a second process continued
  at round 3. Round 3, the first hard gradient: hard update 0.011 (shared state) vs 0.064 (separate states);
  companion updates 0.094 vs 0.094. Evaluation at round 3 (u): hard held-out pass@1 0.020 (256 attempts), MATH-500
  0.748 (400), easy training puzzles 0.463 (512). Costs and memory: CARD.md, DECISIONS D18.
  `artifacts/results/s01-canary/`.
- 2026-11-23 harvested `s01-tests` job `fc-01M8365YM5QFSWBZE4ZBB0AQ7P` sha `ee837e9` recipe `23d9f0a` state COMPLETED used 0:06:06 (est. $0.052) -> `artifacts/results/s01-tests/` (8 files, 62.0 KB)
- 2026-11-23 harvested `s01-pools` job `fc-01M834SWX2H7HDHSW6AZ39MH5T` sha `e295dd1` recipe `ad1c2d6` state COMPLETED used 1:27:07 (est. $4.552) -> `artifacts/results/s01-pools/` (10 files, 383.3 KB)
- **F9 (2026-11-23, verified) — hard-puzzle pools, probes and easy held-out puzzles built (PROJECT.md §5).**
  Run `s01-pools` (A100-80GB, 1 h 27 min, ~$4.6). reasoning-gym 0.1.25; levels in `src/scripts/build_pools.py`
  (`HARD_LEVELS`; spell-backward capped at 10 letters by the word list). Stage 1: 2,611 candidates × 16 attempts;
  2,124 had 0–3 correct (1,385 at 0). Stage 2: 48 more attempts each.
  | Pool | File SHA-256 (12) | Items | Per type (sort / jumble / spell) | Correct of 64 | In band available |
  |---|---|---|---|---|---|
  | hard training | `a9c74968f448` | 64 | 16 / 16 / 32 | 3: 2, 4: 59, 5: 3 | 243 (73 / 51 / 119) |
  | hard held-out | `aae42b0fe50a` | 64 | 18 / 19 / 27 | 3: 4, 4: 56, 5: 4 | 285 (98 / 59 / 128) |
  | hard-puzzle probes | `837d665db164` | 32 | 11 / 11 / 10 | first 2 correct answers | — |
  | easy held-out | `f3338b3df9ae` | 64 | 22 / 21 / 21 | 5–11 of 16, closest to 8 | 33 / 22 / 68 |
  Training and held-out pools share no question; the easy held-out pool shares none with `companion_unrelated` or
  the hard pools. Hard-puzzle answers: mean 258 tokens per attempt, correct answers mean 250 (max 1,224).
  Grader check (hand-read, 12 correct + 12 wrong per type from `hardpz_reading_sample.json`): every answer graded
  correct is right (the checker accepts case, spacing and `\text{}` variants); every answer graded wrong is wrong.
  Expected arrival rate of the hard puzzles at 4/64 base success: P(mixed group of 16) ≈ 0.64, so they give a
  gradient in most steps at the start; "hard" here means low success, not rare gradients. Files and screening
  histograms in `artifacts/results/s01-pools/pools/`.
- **F10 (2026-11-23, verified) — every Adam moment in every run so far is fp32.** The optimizer states are
  `torch.optim.AdamW` over fp32 weights; the logging-only companion momentum is fp32 too (phase 2 kept it bf16).
  Evidence: with 1,720,574,976 weights, all-fp32 checkpoints are predicted at 27.53 GB (weights, m, v, companion
  momentum) and 34.41 GB (weights, two m, two v); the canary wrote 27.53 and 34.41 GB (bf16 moments would give
  20.65 GB). The core runs (commit `d56499d`) use the same optimizer code. Only diagnostics are bf16 (the hard and
  puzzle directions) and the vLLM sampling copy of the weights.
- 2026-11-23 harvested `s01-base-eval` job `fc-01M839W4DRDV8R6X3MAY7ZFA0Q` sha `d56499d` recipe `ba38113` state COMPLETED used 0:08:49 (est. $0.461) -> `artifacts/results/s01-base-eval/` (3 files, 16.2 KB)
- **F11 (2026-11-23, verified) — round-0 evaluation of the base model** (`s01-base-eval`, 7 min of sampling,
  `artifacts/results/s01-base-eval/eval_r000.json`). Sampling seed `seed_for(id, "eval")`.
  | Set | Items × attempts | pass@1 | pass@8 | Mean tokens | Truncated | No `\boxed{}` |
  |---|---|---|---|---|---|---|
  | hard training | 32 × 16 | 0.023 | 0.180 | 2,158 | 0.002 | 0.002 |
  | hard held-out | 32 × 16 | 0.023 | 0.180 | 2,062 | 0 | 0 |
  | easy held-out puzzles | 64 × 8 | 0.412 | 0.953 | 251 | 0 | 0.098 |
  | hard held-out puzzles | 64 × 8 | 0.059 | 0.406 | 255 | 0.002 | 0.066 |
  | MATH-500 check | 100 × 4 | 0.760 | 0.900 (pass@4) | 748 | 0 | 0 |
  The two hard sets have identical pass@k because their per-problem histograms coincide (21 problems at 0/16, 10
  at 1/16, 1 at 2/16); the problem sets are disjoint and the answers differ (mean tokens 2,158 vs 2,062). This
  is a coincidence of the narrow screening band (2–4 of 128), not a fault. The values match the screening: hard
  math ~2–3%, easy puzzles ~45%, hard puzzles ~6%. About 10% of easy and 7% of hard puzzle answers lack
  `\boxed{}` at round 0, a format failure that puzzle training can remove; it is logged per group in every run.
- 2026-11-23 harvested `s01-peasy-s2` job `fc-01M83AZ1EYCYKJ5Y14TJCX58FS` sha `9b0cfae` recipe `3b86e41` state COMPLETED used 0:44:54 (est. $2.538) -> `artifacts/results/s01-peasy-s2/` (11 files, 1032.7 KB)
- **F12 (2026-11-23, one seed) — `peasy` seed 2: easy-puzzle training alone works, does not touch hard math, and
  lowers the likelihood of the base model's own correct puzzle answers.** `artifacts/results/s01-peasy-s2/`, 45 min,
  rounds 1–48 each once. Puzzle training success per block: 0.49, 0.62, 0.75, 0.85, 0.90, 0.88. Held-out pass@1,
  round 0 → 48: easy 0.41 → 0.68; hard puzzles 0.06 → 0.19; hard math 0.023 → 0.035 (one evaluation of 256
  attempts; noise ±0.04); MATH-500 0.76 → 0.755. Answers without `\boxed{}`: 16 in block 1, 0–3 later.
  Hard part of the update: ~1e-7 per block (rounding), as required. **Probe caveat:** the easy-probe log-likelihood
  falls from −0.20 to −0.61 while success rises from 49% to 88%; the hard-puzzle probe falls likewise (−0.27 →
  −0.62); the hard-math probe moves little (−0.317 → −0.324). The probes are base-model answers, so they measure how
  far the answer style moves from the base model, not skill. Use likelihood gains as a measure of change, and
  success as the measure of learning. (Same caution as F6 for the stored hard solutions.)
- 2026-11-23 harvested `s01-phard-s2` job `fc-01M83AZ6AE1F3CMKB7X8GFCE0J` sha `9b0cfae` recipe `8517129` state COMPLETED used 1:00:06 (est. $3.397) -> `artifacts/results/s01-phard-s2/` (11 files, 1034.1 KB)
- **F13 (2026-11-23, one seed) — `phard` seed 2: the hard puzzles are learned quickly, so the "never solved"
  premise of H5 does not hold for this pool.** `artifacts/results/s01-phard-s2/`, 60 min, rounds once each.
  Per block: training success 0.09, 0.16, 0.38, 0.42, 0.52, 0.58; mixed groups 21–29 of 32; pre-clip gradient norm
  2.55 → 1.14 (hard math ~0.5, F6); answer length 276 → 836 tokens. Held-out pass@1, round 0 → 48: hard puzzles
  0.06 → 0.50; easy puzzles 0.41 → 0.80 (above `peasy`'s 0.68: hard-puzzle training transfers to the easy ones);
  hard math 0.023 → 0.051 (one evaluation, ±0.04); MATH-500 0.76 → 0.77. Consequence: in `uh` the puzzle gradients
  are large early and shrink later, so the account predicts a strong early cut of the hard step and partial
  recovery, not suppression for the whole run; H5's update-size test (R in block 6 ≤ 1.5 × R in block 1) may fail
  for that reason. The pre-set test stays; the report will state this premise failure beside its verdict.
- 2026-11-23 harvested `s01-h-s3` job `fc-01M83A5XYZZ3T15TQBE1QD31R6` sha `70d5dd1` recipe `a4320c4` state COMPLETED used 1:27:31 (est. $4.946) -> `artifacts/results/s01-h-s3/` (11 files, 958.0 KB)
- 2026-11-23 harvested `s01-u-s2` job `fc-01M839W7NXJS57424VQYB39ZD6` sha `d56499d` recipe `c2c680b` state COMPLETED used 1:42:53 (est. $5.814) -> `artifacts/results/s01-u-s2/` (11 files, 1183.8 KB)
- 2026-11-23 harvested `s01-h-s2` job `fc-01M839W5ZQE7966NYQ0C6A1A18` sha `d56499d` recipe `29cda14` state COMPLETED used 1:50:12 (est. $6.228) -> `artifacts/results/s01-h-s2/` (11 files, 955.7 KB)
- **F14 (2026-11-23, interim, one seed — not a verdict) — seed 2: the hard update in `u` is 0.15–0.32 of `h`'s in
  every block, within a factor of 2 of √(hard share), and hard learning stalls.** `reports/tables/blocks.json`
  (`reports/build/analysis.py`), runs `s01-h-s2`, `s01-u-s2` (rounds 1–48, each once).
  | Block | 1 | 2 | 3 | 4 | 5 | 6 |
  |---|---|---|---|---|---|---|
  | R | 0.15 | 0.23 | 0.25 | 0.21 | 0.20 | 0.32 |
  | S | 0.12 | 0.15 | 0.17 | 0.17 | 0.18 | 0.20 |
  | hard success h / u (%) | 3.3 / 2.7 | 2.7 / 2.7 | 3.1 / 4.3 | 5.3 / 2.3 | 7.6 / 3.5 | 11.7 / 3.7 |
  | steps with a hard gradient h / u (of 32) | 12 / 12 | 10 / 11 | 9 / 14 | 15 / 9 | 17 / 9 | 17 / 15 |
  Rounds 33–48: h 9.7%, u 3.6% (gap 6.1 points; each 1,024 attempts). H1's update-size condition holds in seed 2
  (R ≤ 0.5 in 6/6 blocks; in [0.5·S, 2·S] in 6/6; R/S 1.1–1.6, as in the old logs, F6). Hard answers in `u` stay
  shorter (2.1–2.6k tokens) than in `h` (2.1k → 3.9k), as in old Unrelated seed 0 (F6). `h` seed 3: 14.5% in
  rounds 33–48. Likelihood gain on the stored hard solutions, round 0 → 48: h −0.085 (s2), −0.147 (s3); u −0.008;
  it falls with learning (F6, F12), so its sign is opposite to progress here.
- 2026-11-23 harvested `s01-u-s3` job `fc-01M83A618GGJ3MKPCNN65KQAQ6` sha `70d5dd1` recipe `0924306` state COMPLETED used 1:49:44 (est. $6.202) -> `artifacts/results/s01-u-s3/` (11 files, 1187.2 KB)
- 2026-11-23 harvested `s01-unoclip-s2` job `fc-01M83AZYX23ZY1XT8TBMTT73W2` sha `9b0cfae` recipe `260bdad` state COMPLETED used 0:24:30 (est. $1.385) -> `artifacts/results/s01-unoclip-s2/` (5 files, 291.4 KB)
- 2026-11-23 harvested `s01-h-s3-x64` job `fc-01M83F86XRKK0ZFSGRJ93DACGQ` sha `9b0cfae` recipe `27beb04` state COMPLETED used 0:35:55 (est. $2.030) -> `artifacts/results/s01-h-s3-x64/` (13 files, 1271.5 KB)
- 2026-11-23 harvested `s01-uh-s2` job `fc-01M83AYPWGN9CAR10QGTR0622Z` sha `9b0cfae` recipe `561ecb5` state COMPLETED used 1:53:39 (est. $6.423) -> `artifacts/results/s01-uh-s2/` (11 files, 1185.2 KB)
- 2026-11-23 harvested `s01-ualt-s2` job `fc-01M83B070EZMMM57DNAD4XB7JB` sha `9b0cfae` recipe `878b946` state COMPLETED used 0:24:05 (est. $1.362) -> `artifacts/results/s01-ualt-s2/` (5 files, 353.4 KB)
- **F15 (2026-11-23, exploratory: one seed, 12 rounds) — H7 holds: neither the gradient-norm clip nor sharing one
  step between the tasks is needed for the cut.** R = U_hard(X)/U_hard(`h` s2) over rounds 1–8 and 9–12
  (`reports/tables/blocks.json`, `*-short`):
  | Run | R rounds 1–8 | R rounds 9–12 | Cumulative hard share at round 12 |
  |---|---|---|---|
  | `unoclip` (no clipping) | 0.11 | 0.22 | 0.012 |
  | `ualt` (one group per step, lr 1e-6, 8 steps per round) | 0.20 | 0.37 | 0.064 |
  | `u` (reference, same seed), block 1 | 0.15 | — | 0.029 at round 30 |
  Both are ≤ 0.5 (H7's condition; refuted only if R ≥ 0.8). Without the clip the cut is stronger than in `u` (0.11 vs
  0.15), as the simulation predicted (F1: 0.17 vs 0.25): unclipped puzzle gradients enter Adam at full size, so the
  hard share falls further. With one group per step the cut is weaker but still large: the shared second moment
  carries the puzzles' squares into the hard steps. Caveat for `ualt`: 8 steps per round halve the rounds covered by
  Adam's averaging windows. Runs `s01-unoclip-s2`, `s01-ualt-s2`.
- 2026-11-23 harvested `s01-usep-s3` job `fc-01M83A64MJVYES0MJ19X8W0B8G` sha `70d5dd1` recipe `bc92f5b` state COMPLETED used 2:36:53 (est. $8.865) -> `artifacts/results/s01-usep-s3/` (11 files, 1195.1 KB)
- **F16 (2026-11-23, interim, seed 3 — H3 needs 2 seeds) — seed 3: separate Adam states restore hard learning
  completely; the puzzles still learn.** Runs `s01-h-s3`, `s01-u-s3`, `s01-usep-s3` (rounds 1–48 each once).
  | Rounds 33–48 | h | u | usep |
  |---|---|---|---|
  | hard training success (% of 1,024) | 14.5 | 5.9 | 14.6 |
  | easy-puzzle training success (%) | — | 80.7 | 81.7 |
  | hard held-out pass@1, round 48 (256 attempts) | 0.016 | 0.066 | 0.082 |
  | MATH-500 pass@1, round 48 | 0.763 | 0.748 | 0.788 |
  | hard answer length, block 6 (tokens) | 1,753 | 2,704 | 4,095 |
  Recovery ratio (usep − u)/(h − u) = 1.02 on success; 1.20 on likelihood gain (probe caveat F12). R(usep) per block
  1.06, 0.77, 0.86, 0.79, 0.75, 0.95 against R(u) 0.13–0.30 (blocks 2–6). **H3's validity check fails narrowly**
  (0.8 ≤ R ≤ 1.25 in 3 of 6 blocks, needed 5): the shortfall follows hard arrivals, not step size — block 5 has 15
  hard arrivals in usep vs 22 in h (R 0.75) with update per arrival 1.10× h's; per-arrival ratios 0.71–1.10. The
  separate-state hard step equals the solo step on the same gradients by the unit test; different trajectories give
  different arrival counts, so the band is tighter than run-to-run variation. Reported as failed, with this reason.
  Hard held-out pass@1 differences (0.016–0.082) are within the ±0.04 noise of one evaluation except usep vs h.
  `usep` hard answers grow longest (4.1k tokens): a behaviour difference to keep in view (competing explanation).
- 2026-11-23 harvested `s01-u-s2-x64` job `fc-01M83FRR0WEFMX1BHT39SHBKGW` sha `c4a9680` recipe `01948b5` state COMPLETED used 0:37:27 (est. $2.116) -> `artifacts/results/s01-u-s2-x64/` (13 files, 1566.6 KB)
- 2026-11-23 harvested `s01-u-s3-x64` job `fc-01M83GH40BBSF9E1V3TFY9ZGFW` sha `9b0cfae` recipe `327cd36` state COMPLETED used 0:38:51 (est. $2.196) -> `artifacts/results/s01-u-s3-x64/` (13 files, 1575.4 KB)
- 2026-11-23 harvested `s01-hb2-s2` job `fc-01M83AZHSPZDSXH0MNETWGGR9V` sha `9b0cfae` recipe `fb0e188` state COMPLETED used 1:33:02 (est. $5.258) -> `artifacts/results/s01-hb2-s2/` (11 files, 957.6 KB)
- 2026-11-23 harvested `s01-ub2-s2` job `fc-01M83AZC2H9QS10ZRXP59ZG0KW` sha `9b0cfae` recipe `6d52623` state COMPLETED used 1:52:42 (est. $6.369) -> `artifacts/results/s01-ub2-s2/` (11 files, 1190.1 KB)
- **F17 (2026-11-23, exploratory: one seed) — H4 is undecided by its own rule, and β2 = 0.95 does not lift the cut
  within 48 rounds, because the easy puzzles keep giving gradients.** Runs `s01-ub2-s2`, `s01-hb2-s2` (rounds 1–48
  each once). R(ub2) = U_hard(ub2)/U_hard(hb2) per block: 0.15, 0.20, 0.23, 0.25, 0.27, 0.35; R(u) (vs h): 0.15,
  0.23, 0.25, 0.21, 0.20, 0.32; ratio 0.95, 0.87, 0.91, 1.15, 1.35, 1.09. H4's late blocks need `u` s2's block mean
  of easy-puzzle success ≥ 85%: it is 0.85 at most in rounds 1–48 (0.848 in block 5) → no late block → undecided.
  The β2-weighted hard share in ub2 rises 0.017 → 0.103 (cumulative 0.017 → 0.040), yet R stays ≤ 0.35: the puzzle
  gradient still arrives in most steps (u s2: 32, 30, 27, 28, 22, 23 of 32 steps per block; 16 and 14 in blocks 7–8
  as success passes 88–95%). Success, rounds 33–48: ub2 6.3%, hb2 12.2% (gap 6.0), against u − h = −6.1:
  (ub2 − hb2) − (u − h) = +0.1 points — no benefit from the shorter memory. hb2 vs h: hard update per block within
  ±17%, success 12.2 vs 9.7% (seed noise). Reading: in this setting the cut persists because the companion keeps
  arriving (mixed puzzle groups stay common until success ≈ 90%), not mainly because v remembers old gradients.
- 2026-11-23 harvested `s01-h-s2-x64` job `fc-01M83G64GWH3F3A5YQJ60YDJR6` sha `c4a9680` recipe `4690998` state COMPLETED used 0:48:29 (est. $2.740) -> `artifacts/results/s01-h-s2-x64/` (13 files, 1269.7 KB)
- 2026-11-23 harvested `s01-uhsep-s2` job `fc-01M83AYWKHZVDG7MT1DD20837H` sha `9b0cfae` recipe `5722f56` state COMPLETED used 2:41:01 (est. $9.099) -> `artifacts/results/s01-uhsep-s2/` (11 files, 1189.2 KB)
- 2026-11-23 harvested `s01-usep-s2` job `fc-01M839W9JNRDYJXZH4NYM7N8AN` sha `d56499d` recipe `955fb7c` state COMPLETED used 2:43:23 (est. $9.233) -> `artifacts/results/s01-usep-s2/` (11 files, 1188.7 KB)
- **F18 (2026-11-23, confirmed on 2 seeds, pre-set window) — H3's decisive success test is met: separate Adam states
  restore hard learning with easy puzzles in both seeds; two side conditions are not met.** Runs `s01-{h,u,usep}-s{2,3}`
  (rounds 1–48 each once); `reports/tables/blocks.json` → `tests.H3_33-48`. Noise floor N = 4.8 points (h s2 vs s3).
  | Rounds 33–48 | h | u | usep | h − u | (usep − u)/(h − u) | same on likelihood gain |
  |---|---|---|---|---|---|---|
  | seed 2 | 9.7 | 3.6 | 16.9 | 6.1 | 2.19 | 2.49 |
  | seed 3 | 14.5 | 5.9 | 14.6 | 8.6 | 1.02 | 1.20 |
  Both seeds are eligible (h − u ≥ 4) and both recover (ratios ≥ 0.8) → **H3 supported** by its decisive test.
  Side conditions: (1) validity check (0.8 ≤ R(usep) ≤ 1.25 in ≥ 5 of 6 blocks) fails in both seeds — 4/6 (s2: block 1
  0.72, block 3 1.34) and 3/6 (s3: 0.75–0.79 in three blocks); the deviations follow hard-arrival counts (F16), not
  the step per arrival. (2) "easy-puzzle metrics of usep within 5 points of peasy": training success misses
  (−8.2, −7.0 points; u s2 is −4.3), held-out easy pass@1 at round 48 passes or nearly passes (−0.4, +5.1); peasy
  exists for seed 2 only. **Surprise:** in seed 2 usep exceeds h by 7.2 points (> N); in seed 3 they are equal.
  Candidates: the larger total step of separate states (√2 at most), help from the puzzle updates, or seed noise;
  a follow-up must separate them. usep's hard answers are the longest (4.1–4.3k tokens in block 6 vs h 1.8–3.9k).
  Round-48 evaluations, seed 2 (h / u / usep): hard held-out 0.047 / 0.016 / 0.051; MATH-500 0.788 / 0.770 / 0.818;
  easy held-out 0.322 / 0.705 / 0.672; hard-puzzle held-out 0.063 / 0.213 / 0.283.
- 2026-11-23 harvested `s01-wbx-01` job `fc-01M83MDF9A27CTAZVC1JVQXPSY` sha `c804493` recipe `6c75ace` state COMPLETED used 0:00:13 (est. $0.000) -> `artifacts/results/s01-wbx-01/` (26 files, 456.3 KB)
- 2026-11-23 harvested `s01-hevent-s2` job `fc-01M83AZRDZ925XHT5V0N8C73RJ` sha `9b0cfae` recipe `1d5e9b7` state COMPLETED used 1:48:04 (est. $6.107) -> `artifacts/results/s01-hevent-s2/` (11 files, 914.8 KB)
- **F19 (2026-11-23, exploratory: one seed) — H6's update-size test holds: skipping zero-gradient steps roughly
  halves the hard update, but barely changes hard learning.** Runs `s01-hevent-s2`, `s01-h-s2` (rounds 1–48 once).
  Update per hard arrival A = U_hard / (steps with a hard gradient), hevent / h, blocks 1–6: 0.036/0.058,
  0.019/0.050, 0.018/0.054, 0.016/0.039, 0.018/0.034, 0.017/0.036 (lower in 6 of 6). Steps skipped per block: 14–21
  of 32. Distance from the base weights after round 48: 0.753 vs 1.072 (ratio 0.70 < 0.9). → H6 supported on its
  decisive test. Supporting test (exploratory): success in rounds 33–48 8.5% vs 9.7% (−1.2 points, within N = 4.8);
  per block hevent was at or above h in blocks 2–5 (4.1/2.7, 5.5/3.1, 8.2/5.3, 8.0/7.6%) and below in block 6
  (9.0/11.7%). Likelihood change −0.022 vs −0.085 (less movement). Reading: Adam's steps on zero-gradient rounds
  (momentum plus a v that decays between arrivals) double how far the weights move, yet in 48 rounds this extra
  movement buys little measurable learning. Together with F6 (Related: step cut to ~0.45 without a slowdown) this
  suggests hard learning is insensitive to a ~2× change of step size here, which matters for H2: u's cut is ~5×.
- 2026-11-23 harvested `s01-usep-s3-x64` job `fc-01M83K7DA7M4WZZPRAT7VEQ7GV` sha `9b0cfae` recipe `1e534e1` state COMPLETED used 1:04:17 (est. $3.633) -> `artifacts/results/s01-usep-s3-x64/` (13 files, 1584.3 KB)
- 2026-11-23 harvested `s01-usep-s2-x64` job `fc-01M83K7N6V4QKRNG6QSS3033PX` sha `9b0cfae` recipe `00ca996` state COMPLETED used 1:10:13 (est. $3.968) -> `artifacts/results/s01-usep-s2-x64/` (13 files, 1578.9 KB)
- **F20 (2026-11-23, 2 seeds; window added by owner instruction of 2026-11-22) — H3 on rounds 49–64 is undecided:
  one seed recovers fully, the other two thirds.** Runs `s01-{h,u,usep}-s{2,3}-x64` (rounds 1–64 each once).
  | Rounds 49–64 | h | u | usep | h − u | (usep − u)/(h − u) | same on likelihood |
  |---|---|---|---|---|---|---|
  | seed 2 | 15.0 | 4.2 | 18.6 | 10.8 | 1.32 | 2.27 |
  | seed 3 | 22.7 | 7.8 | 17.8 | 14.8 | 0.67 | 0.81 |
  Both seeds eligible; one recovers (≥ 0.8 on both measures) → "undecided" by the 2-seed rule. usep reaches a similar
  level in both seeds (18.6, 17.8%); h differs by 7.7 points between seeds, more than N = 4.8. R(usep) in blocks 7–8:
  0.84, 0.99 (s2); 0.83, 0.74 (s3). usep hard answers 4.0–4.4k tokens (h s3 2.2–2.4k). The gap h − u widened from
  rounds 33–48 to 49–64 in both seeds (6.1 → 10.8; 8.6 → 14.8). Round-64 evaluations (h / u / usep): hard held-out
  s2 0.035 / 0.027 / 0.031; s3 0.047 / 0.016 / 0.023 (all within noise); easy held-out s2 0.38 / 0.75 / 0.81; s3 0.37
  / 0.71 / 0.75. Seed 4 (running) is the third trajectory for both windows.
- 2026-11-23 harvested `s01-uh-s3` job `fc-01M83G9P1VFBWCRMDC7JTQB2FD` sha `08eff86` recipe `706c25a` state COMPLETED used 2:06:02 (est. $7.122) -> `artifacts/results/s01-uh-s3/` (11 files, 1183.6 KB)
- 2026-11-23 harvested `s01-hyoked-s2` job `fc-01M83M4BM5JD1WGK4K66NH315J` sha `9b0cfae` recipe `aeb43ff` state COMPLETED used 1:52:29 (est. $6.357) -> `artifacts/results/s01-hyoked-s2/` (14 files, 1283.0 KB)
- **F21 (2026-11-23, one seed; validity check failed in 1 of 8 blocks) — H2: hard math trained alone with its step
  cut to u's size stalls exactly as in u; the short answers of u come from the small step, not from the puzzles.**
  Run `s01-hyoked-s2` (64 rounds, each once; μ per block 0.17, 0.23, 0.26, 0.22, 0.19, 0.32, 0.22, 0.33; range
  0.12–0.37; `artifacts/results/s01-hyoked-s2/yoke.json`).
  | Seed 2 | h | u | hyoked | hyoked − u |
  |---|---|---|---|---|
  | hard success, rounds 33–48 (%) | 9.7 | 3.6 | 2.7 | −0.9 |
  | hard success, rounds 49–64 (%) | 15.0 | 4.2 | 4.1 | −0.1 |
  | hard answer length, block 6 / 8 (tokens) | 3,860 / 3,571 | 2,599 / 2,564 | 2,219 / 2,405 | |
  U_hard(hyoked)/U_hard(u) per block: 1.10, 0.88, 0.98, 0.94, **0.72**, 0.99, 1.01, 0.96 — the validity check (within
  15% in every block) fails in block 5 only, where hyoked had 7 hard arrivals and u 9. Per-block success of hyoked:
  2.3–4.3% throughout, like u. Within N = 4.8 in both windows → the success test of H2 reads "consistent", but the
  pre-set verdict is "invalid" until the corrective rerun `s01-hyoked2-s2` (D24). Likelihood change −0.0006 vs u
  (same). **Competing explanation "behaviour"** (puzzles teach short answers): ruled out for this seed — hyoked, with
  no puzzles, keeps the same short answers; answer growth in h follows learning, not the companion.
- 2026-11-23 harvested `s01-h-s4` job `fc-01M83MBGHRANYA301B3NBK1KZR` sha `8d2a500` recipe `bfaae6c` state COMPLETED used 1:51:43 (est. $6.313) -> `artifacts/results/s01-h-s4/` (11 files, 960.1 KB)
- 2026-11-23 harvested `s01-uhsep-s3` job `fc-01M83G9WQMSMNBCZ7H7PGCSYXC` sha `08eff86` recipe `b51aa9f` state COMPLETED used 2:06:43 (est. $7.161) -> `artifacts/results/s01-uhsep-s3/` (11 files, 1184.3 KB)
- **F22 (2026-11-23, 2 seeds) — H5 (hard-puzzle companion): the shared state cuts the hard step to ~0.3 for the
  whole run and separate states remove the cut; the slowdown is smaller than with easy puzzles; pre-set verdict
  undecided.** Runs `s01-{h,uh,uhsep}-s{2,3}`, `s01-phard-s2` (48 rounds each once).
  | | seed 2 | seed 3 |
  |---|---|---|
  | R(uh), blocks 1–6 | 0.57, 0.38, 0.36, 0.32, 0.30, 0.33 | 0.29, 0.33, 0.35, 0.30, 0.21, 0.23 |
  | S(uh) | 0.29–0.32 | 0.26–0.31 |
  | R(uhsep), blocks 1–6 | 1.02, 1.05, 1.12, 0.89, 0.93, 0.93 | 0.85, 1.04, 1.13, 0.85, 0.93, 0.98 |
  | hard success 33–48 (%): h / uh / uhsep | 9.7 / 5.8 / 9.5 | 14.5 / 8.7 / 12.5 |
  | hard-puzzle success 33–48 (%): uh / uhsep (phard s2: 55.1) | 56.0 / 53.3 | 48.7 / 45.7 |
  Pre-set conditions: update-size test for uh passes in s3, fails in s2 only at block 1 (0.57; 0.46 without the
  step-1 split artifact, D23); uhsep in band 6/6 in both seeds; success test "uh below h by ≥ N" fails in s2 (3.9)
  and passes in s3 (5.8); "uh's hard puzzles within 5 points of phard" passes in s2, fails in s3 (−6.4, a cross-seed
  comparison). Refutation condition (R of uh above 0.8 by block 6) not met. → **undecided**; exploratory reading:
  supported on update size in both seeds. uhsep recovers 0.95 (s2) and 0.66 (s3) of the gap. Against easy puzzles
  (F14, F16: R ≈ 0.2, gap 6–9 points) the hard puzzles cut less (R ≈ 0.3, larger hard share, smaller puzzle
  gradients 1.1–2.5 vs 2.1–3.2) and slow less (gap 4–6): a graded relation between the cut and the slowdown. The
  "never solved" premise is false for this pool (F13).
- 2026-11-23 harvested `s01-u-s4` job `fc-01M83MBMGHP6YHYQRYY7GA6MS1` sha `8d2a500` recipe `a106179` state COMPLETED used 1:57:03 (est. $6.614) -> `artifacts/results/s01-u-s4/` (11 files, 1189.1 KB)
- 2026-11-23 harvested `s01-tests` job `fc-01M83AF748NS237AFX73VH9WWS` sha `c4a9680` recipe `23d9f0a` state COMPLETED used 0:06:25 (est. $0.054) -> `artifacts/results/s01-tests/` (8 files, 62.4 KB)
- 2026-11-23 harvested `s01-tests` job `fc-01M83V7TTQSMGCVE1CY2M6Z1FD` sha `78f6f83` recipe `23d9f0a` state COMPLETED used 0:06:05 (est. $0.051) -> `artifacts/results/s01-tests/` (8 files, 62.4 KB)
- 2026-11-23 harvested `s01-tests` job `fc-01M83W1JZMJFPBSWSFW79Y3DFS` sha `74d4941` recipe `e1046d2` state FAILED used 0:03:07 (est. $0.026) -> `artifacts/results/s01-tests/` (7 files, 43.0 KB)
- 2026-11-23 harvested `s01-tests` job `fc-01M83W9XZA82ES061YBQE8DPNC` sha `b088055` recipe `2906ffd` state COMPLETED used 0:05:24 (est. $0.046) -> `artifacts/results/s01-tests/` (8 files, 63.9 KB)
- 2026-11-23 harvested `s01-usep-s4` job `fc-01M83MBSDX5Y170NQHNB1YNZHM` sha `8d2a500` recipe `c16c368` state COMPLETED used 2:13:31 (est. $7.545) -> `artifacts/results/s01-usep-s4/` (11 files, 1191.5 KB)
- **F23 (2026-11-23, 3 seeds) — seed 4 qualifies H3: separate states restore the hard step in every seed, but the
  learning recovery in rounds 33–48 varies widely (2.19, 1.02, 0.33).** Runs `s01-{h,u,usep}-s4` (48 rounds once).
  | Rounds 33–48 (%) | h | u | usep | (usep − u)/(h − u) | R(usep) blocks 1–6 |
  |---|---|---|---|---|---|
  | seed 2 | 9.7 | 3.6 | 16.9 | 2.19 | 0.72–1.34 |
  | seed 3 | 14.5 | 5.9 | 14.6 | 1.02 | 0.75–1.06 |
  | seed 4 | 12.6 | 5.2 | 7.6 | 0.33 | 1.00–1.22 (validity check passes, 6/6) |
  Pre-set verdict unchanged: **supported** (eligible seeds 2, 3, 4; recovered 2 and 3; rule "≥ 2 of 3"). But the
  account's strongest form — "restoring the step restores learning" — fails in seed 4 within this window: its step is
  restored best of all three seeds while learning recovers a third. Per block, usep s4 hard success 2.1, 5.5, 5.3,
  6.4, 6.1, 9.2% (rising), h s4 2.5 → 13.5%, u s4 1.8 → 5.5%; usep s4's answers start to lengthen only in blocks 5–6
  (3.2–3.5k tokens; seeds 2–3 from block 3). Reading (exploratory): a delayed take-off; in this regime the timing of
  take-off varies by seed and can outweigh a 4× difference in step size over a 16-round window. The x64 extension
  (rounds 49–64) tests whether it catches up. **Noise floor:** N = max(3, largest seed difference among h, u, usep)
  rises to **9.3 points** (usep s2 16.9 vs s4 7.6); every "within N" judgement uses this value from now on.
  Also: usep's hard answers are truncated more often (s2: 15–21% of hard attempts in blocks 5–8 hit 8,192 tokens,
  h s2: 3%), which caps its success — a behaviour effect of the larger hard step.
- **CORRECTION to F23 (2026-11-23).** "h s2: 3%" truncation is wrong; it was written before computing. Truncated
  hard attempts per block, blocks 5–8: h s2 5.7, 12.5, 7.8, 6.2%; usep s2 15.0, 15.4, 15.4, 21.1%; u s2 0.2–0.8%.
  Truncation grows with learning in h too; usep's is about twice h's in the same blocks.
- 2026-11-23 harvested `s01-u-s4-x64` job `fc-01M83V3ZBRY49DKH80YCDP7BNE` sha `8d2a500` recipe `b7826ba` state COMPLETED used 0:52:36 (est. $2.972) -> `artifacts/results/s01-u-s4-x64/` (13 files, 1574.9 KB)
- 2026-11-23 harvested `s01-h-s4-x64` job `fc-01M83TRF8PX77GV1K7F7KTPFPT` sha `8d2a500` recipe `6d0d65c` state COMPLETED used 1:04:58 (est. $3.671) -> `artifacts/results/s01-h-s4-x64/` (13 files, 1275.4 KB)
- 2026-11-23 harvested `s01-usep-s4-x64` job `fc-01M83W1HJTM45WEAQXJPFDWDGW` sha `8d2a500` recipe `47d08d1` state COMPLETED used 1:01:27 (est. $3.472) -> `artifacts/results/s01-usep-s4-x64/` (13 files, 1579.9 KB)
- **F24 (2026-11-23, 3 seeds) — on rounds 49–64 (window added by owner instruction of 2026-11-22) separate states
  recover the slowdown in 1 of 3 seeds; in seed 4 they recover none of it although the hard step stays restored.
  H3 on this window: undecided.** Runs `s01-{h,u,usep}-s{2,3,4}-x64` (rounds 1–64 each once).
  | Rounds 49–64 (%) | h | u | usep | h − u | (usep − u)/(h − u) | likelihood ratio |
  |---|---|---|---|---|---|---|
  | seed 2 | 15.0 | 4.2 | 18.6 | 10.8 | 1.32 | 2.27 |
  | seed 3 | 22.7 | 7.8 | 17.8 | 14.8 | 0.67 | 0.81 |
  | seed 4 | 19.1 | 10.0 | 8.5 | 9.2 | −0.16 | 3.50 |
  usep s4 per block: success 2.1, 5.5, 5.3, 6.4, 6.1, 9.2, 8.4, 8.6%; R 1.12, 1.00, 1.19, 1.22, 1.00, 1.07, 0.83, 0.85;
  answer length 2.2k → 4.3k tokens. The gap h − u widens from rounds 33–48 to 49–64 in all three seeds (6.1 → 10.8,
  8.6 → 14.8, 7.4 → 9.2). **Combined reading (2026-11-23):** the step cut is sufficient to produce the slowdown (H2,
  F21, one seed so far), and separate states restore the step in every seed, but restoring the step restores learning
  in only some seeds (33–48: 2 of 3; 49–64: 1 of 3). Either the take-off of hard learning varies so much by seed that
  three seeds cannot resolve the effect (N = 9.3; h itself spans 15.0–22.7% in 49–64; usep 8.5–18.6%), or something
  in the joint run besides the step size also holds hard math back (candidates: the puzzle updates' direct effect;
  the larger total step; the longer, more often truncated answers of usep). The data so far do not separate these.
- 2026-11-23 harvested `s01-hlr05-s2` job `fc-01M83VM1TPA1GGG9DGB3BGRBWR` sha `1965bcc` recipe `769f606` state COMPLETED used 1:26:50 (est. $4.908) -> `artifacts/results/s01-hlr05-s2/` (11 files, 955.1 KB)
- 2026-11-23 harvested `s01-wbx-02` job `fc-01M83ZP5PGGXDN8ABCWQSTCBFS` sha `c9b3625` recipe `33b8fcf` state COMPLETED used 0:00:09 (est. $0.000) -> `artifacts/results/s01-wbx-02/` (26 files, 239.3 KB)
- 2026-11-23 harvested `s01-wbx-03` job `fc-01M83ZP8Q4DF9M0P18SQEJDCDA` sha `c9b3625` recipe `6e0a0c7` state COMPLETED used 0:00:14 (est. $0.001) -> `artifacts/results/s01-wbx-03/` (26 files, 348.7 KB)
- 2026-11-23 harvested `s01-wbx-04` job `fc-01M83ZPC222Q0HMCEDBDH9CNG7` sha `c9b3625` recipe `a90bd5e` state COMPLETED used 0:00:12 (est. $0.000) -> `artifacts/results/s01-wbx-04/` (26 files, 498.2 KB)
- 2026-11-23 harvested `s01-wbx-05` job `fc-01M83ZPG3SZQ6B2771CNPMB500` sha `c9b3625` recipe `7a58a98` state COMPLETED used 0:00:10 (est. $0.000) -> `artifacts/results/s01-wbx-05/` (26 files, 286.5 KB)
- **F25 (2026-11-23, exploratory: one seed; F-dose, written before hlr2) — halving the learning rate stalls hard
  learning as much as the five-fold cut, while removing only the zero-gradient steps (hevent) does not.** Runs
  `s01-hlr05-s2` (lr 1e-6, 48 rounds once), `s01-h-s2`, `s01-hevent-s2`, `s01-hyoked-s2`, `s01-u-s2`.
  | seed 2 | lr multiplier | Σ U_hard, rounds 1–48 | success 33–48 (%) | success per block 1–6 (%) |
  |---|---|---|---|---|
  | h | 1 | 3.45 | 9.7 | 3.3, 2.7, 3.1, 5.3, 7.6, 11.7 |
  | hevent | 1, no step on zero gradient | 1.81 | 8.5 | 2.9, 4.1, 5.5, 8.2, 8.0, 9.0 |
  | hlr05 | 0.5 | 1.67 | 3.8 | 2.5, 3.7, 2.9, 2.7, 3.7, 3.9 |
  | hyoked | 0.12–0.37 (μ_r) | 0.73 | 2.7 | 2.7, 2.9, 2.3, 2.5, 2.5, 2.9 |
  | u | shared state | 0.78 (hard part) | 3.6 | 2.7, 2.7, 4.3, 2.3, 3.5, 3.7 |
  F-dose prediction (a) "graded, hlr05 midway (~5–7%)" and (b) "knee: hlr05 within N of h" — neither: hlr05 sits at the
  floor with hyoked and u. h − hlr05 = 5.9 points (< N = 9.3, so formally unresolved), but the block pattern is the flat
  stall of u and hyoked, not h's rise. Total movement does not predict learning (hevent 1.81 learns; hlr05 1.67 does
  not): what matters is the step taken when a real hard gradient arrives — hevent keeps the full learning rate on those
  steps and drops only the momentum drift on empty steps. Reading (exploratory): at lr 2e-6 this setup sits near a
  threshold, below which hard GRPO learning on 32 problems does not take off within 48 rounds; any cut of ≥ 2× on the
  real-gradient steps — by a smaller lr or by a shared Adam divisor — stalls it. This also explains why the old
  Related runs (cut ~0.45) did not stall: their companions were math and moved hard math directly (F6).
- **CORRECTION to F25 (2026-11-23).** "This also explains why the old Related runs did not stall" overstates it: that
  Related companions moved hard math directly is a possibility consistent with F6, not tested in this study. W&B local
  copy: 30 exported runs in `artifacts/wandb/` (batches s01-wbx-01…05), not 26.
- 2026-11-23 harvested `s01-hyoked2-s2` job `fc-01M83TMRX2TEJEE6WWKQWXDC4A` sha `dce9475` recipe `fda358e` state COMPLETED used 1:52:58 (est. $6.383) -> `artifacts/results/s01-hyoked2-s2/` (14 files, 1284.3 KB)
- **F26 (2026-11-23, seed 2, two yoked trajectories) — H2's corrective rerun reproduces the result: a hard-only run
  with u's step size stalls exactly like u; the validity check fails again in one block, from arrivals.** Run
  `s01-hyoked2-s2` (64 rounds once; block corrections 0.91, 1.13, 1.02, 1.06, 1.39, 1.01, 0.99, 1.04).
  | seed 2 | success 33–48 − u | success 49–64 − u | blocks outside ±15% of u's hard update |
  |---|---|---|---|
  | hyoked | −0.9 | −0.1 | block 5: 0.72 |
  | hyoked2 | −1.2 | +0.4 | block 5: 1.21 |
  hyoked2 hard success per block 3.7, 1.8, 2.5, 1.8, 2.3, 2.5, 4.5, 4.7%; answers 2.2–2.5k tokens (u s2 2.1–2.6k). Pre-set
  verdict for seed 2: **invalid** (the validity check failed after the one permitted rerun, PROJECT.md §6). Both
  trajectories agree with u within 1.2 points in both windows (N = 9.3; h − u = 6.1 and 10.8), so the exploratory
  reading is strong: the step cut alone is sufficient to produce u's slowdown in seed 2. The check's ±15% band per
  block is narrower than the block-to-block variation of hard arrivals (7–9 vs 9 in block 5 of hyoked; the
  correction overshot to 1.21 in hyoked2). `hyoked` s3 (running) is the second seed.
- 2026-11-23 harvested `s01-hyoked-s3` job `fc-01M83TMN79CNEQ3TQ9XD2Y6VZS` sha `dce9475` recipe `470bdbb` state COMPLETED used 2:07:32 (est. $7.207) -> `artifacts/results/s01-hyoked-s3/` (14 files, 1288.4 KB)
- **F27 (2026-11-23, 2 seeds) — H2: in seed 3 the yoked run passes the validity check on rounds 33–48 and matches u
  (−0.6 points): H2's pre-set test is met in seed 3; seed 2 is invalid by the check but agrees in two trajectories.**
  Run `s01-hyoked-s3` (64 rounds once). U_hard(hyoked)/U_hard(u) blocks 1–8: 0.86, 1.02, 0.96, 0.94, 0.92, 0.94,
  0.79, 0.82. Hard success (%): rounds 33–48 h 14.5, u 5.9, hyoked 5.3; rounds 49–64 h 22.7, u 7.8, hyoked 4.0.
  | H2 per window | seed 2 (hyoked / hyoked2) | seed 3 |
  |---|---|---|
  | 33–48: validity; hyoked − u | fails 1/6 blocks each; −0.9 / −1.2 | passes 6/6; −0.6 → **consistent** |
  | 49–64: validity; hyoked − u | fails; −0.1 / +0.4 | fails (blocks 7–8); −3.8 |
  No trajectory is refuting (hyoked never above or below u by more than N = 9.3). **H2 verdict, rounds 33–48: supported
  in the one seed with a valid run (s3), consistent but formally invalid in s2.** Rounds 49–64: no valid run.
  **Narrowing of F21:** h s3 learns strongly with short answers (1.8–2.4k tokens), so answer growth does not
  generally follow learning; what stands is that the short answers of u are not taught by the puzzles (hyoked, with no
  puzzles, has the same lengths: s3 2.2–2.4k).
- 2026-11-23 harvested `s01-hlr2-s2` job `fc-01M83VM5HGJX7QPER4P9V01A72` sha `1965bcc` recipe `6c40e29` state FAILED used 0:05:46 (est. $0.326) -> `artifacts/results/s01-hlr2-s2/` (4 files, 39.0 KB)
- 2026-11-23 harvested `s01-hlr2-s2` job `fc-01M83WN6PK5GXW1A3XZNZ87XKM` sha `3e5aec3` recipe `6c40e29` state COMPLETED used 1:41:58 (est. $5.762) -> `artifacts/results/s01-hlr2-s2/` (11 files, 954.8 KB)
- **F28 (2026-11-23, exploratory: one seed; F-dose complete) — the dose response of hard learning to the learning rate
  is steep below the protocol's lr and flat above it.** Run `s01-hlr2-s2` (lr 4e-6, 48 rounds once; attempt 1 was the
  early-preemption failure, IMPLEMENTATION-LOG). Seed 2, hard success rounds 33–48 / per block 1–6 (%):
  hlr05 (×0.5) 3.8 / 2.5, 3.7, 2.9, 2.7, 3.7, 3.9; h (×1) 9.7 / 3.3, 2.7, 3.1, 5.3, 7.6, 11.7; hlr2 (×2) 8.1 / 2.3, 6.4,
  5.5, 6.4, 8.0, 8.2. Σ U_hard 1.67 / 3.45 / 7.23. hlr2 rises earlier then flattens; its answers do not lengthen (2.2–3.0k
  tokens) and truncation stays ≤ 2%. Clip rate ≤ 9% in all three. Round-48 evaluation hlr2 vs h: MATH-500 0.698 vs
  0.788 (−9 points, 400 attempts, above the ±4 noise of one evaluation), hard held-out 0.031 vs 0.047, easy held-out
  0.361 vs 0.322. F-dose predictions: neither "graded midway" nor "knee above 0.5" — halving stalls (F25) and doubling
  gains nothing and costs general math. Reading: lr 2e-6 lies near the best value for this task, and the learning
  curve falls steeply below it; a shared-state cut of 3–5× therefore lands deep in the stalled region. A larger step
  does not explain usep's seed-2 overshoot (F18): a 2× step did not raise hard success.
- **F29 (2026-11-23, verified by an independent recomputation) — the numbers stand; the slowdown is an effect on
  training fit, and its held-out counterpart is small.** Review `artifacts/audits/2026-11-23-independent-review.md`
  (own scripts, not `reports/build/`): every value of F14–F28 checked agrees to 0.1 point, except one.
  **CORRECTION (H1 wording):** the step-1 split artifact (D23) also lifts block 1 of `u` s4 (R 0.44, norm_hard 0.214,
  cos −0.945; 0.13 without step 1), not only `u` s3. Further results of the review: h, u, usep get identical problems
  in every round; hard-gradient arrivals in blocks 1–3 are similar (h vs u 31 vs 37, 38 vs 30, 39 vs 35) while the
  update per arrival differs ~5×; u truncates least; 25–29 of the 32 problems are solved at least once in rounds
  33–64; without the 3 most-solved problems the ordering h > u holds in every seed (h 7.9 / 12.5 / 10.7, u 2.6 / 5.1 /
  5.7, usep 12.9 / 9.8 / 5.1 %); data clean (no missing or duplicate rounds, x64 rounds 1–48 identical to the
  originals). **Held-out hard math, mean pass@1 of the evaluations at rounds 40, 48, 56, 64 (4 × 256 attempts,
  ±2 points), seeds 2 / 3 / 4:** h 4.8 / 3.5 / 7.1 (mean 5.1), u 2.4 / 3.2 / 4.9 (3.5), usep 5.9 / 6.2 / 3.3 (5.1);
  base 2.3. Same order as training success, but a 1.6-point difference within noise, with overlapping seeds. Hard
  success in this study is training reward on the same 32 problems (each seen once per 8 rounds): it measures fit to
  those problems. The interference and its repair are established for training fit; their effect on held-out ability
  is small and not resolved. usep-s4 (no recovery) had more hard-gradient spikes (5 steps above norm 1.5) and fewer
  mixed groups (62 vs 88, 73) than the other usep seeds; the review reads it as seed variance at n = 3. Note: usep
  changes clipping (per task) together with the Adam state; its recovery does not separate the two (H7 shows the clip
  is not the cause of the cut).
- 2026-11-23 harvested `s01-u-s6` job `fc-01M8423DYQ3BEJ2CTHBV3868BA` sha `fc149e7` recipe `0757eea` state COMPLETED used 1:38:10 (est. $5.548) -> `artifacts/results/s01-u-s6/` (11 files, 1187.7 KB)
- 2026-11-23 harvested `s01-h-s6` job `fc-01M8423AK4020263TS7GX36AZZ` sha `fc149e7` recipe `8a42300` state COMPLETED used 1:46:36 (est. $6.024) -> `artifacts/results/s01-h-s6/` (11 files, 957.0 KB)
- 2026-11-23 harvested `s01-u-s5` job `fc-01M842350EKW1NDCTAZT5Y56Y9` sha `fc149e7` recipe `7ae2424` state COMPLETED used 1:50:57 (est. $6.270) -> `artifacts/results/s01-u-s5/` (11 files, 1189.1 KB)
- 2026-11-23 harvested `s01-usep-s6` job `fc-01M8423HV1SE55YBW97T6C74RN` sha `fc149e7` recipe `20e6590` state COMPLETED used 2:00:47 (est. $6.826) -> `artifacts/results/s01-usep-s6/` (11 files, 1193.4 KB)
- 2026-11-23 harvested `s01-h-s5` job `fc-01M84232BXNT5T4FDG3Q274JSR` sha `fc149e7` recipe `c52a212` state COMPLETED used 2:30:41 (est. $8.515) -> `artifacts/results/s01-h-s5/` (11 files, 959.9 KB)
- 2026-11-23 harvested `s01-usep-s5` job `fc-01M84237MTC7FZAJ2KD2YTKX1T` sha `fc149e7` recipe `408bfd7` state COMPLETED used 2:32:21 (est. $8.609) -> `artifacts/results/s01-usep-s5/` (11 files, 1194.7 KB)
- **F30 (2026-11-23, 5 seeds; F-core-more, follow-up D26; analysis rule pre-set in FAMILIES) — over five seeds,
  separate states restore hard learning on average; the shared-state slowdown is in every seed.** Runs
  `s01-{h,u,usep}-s{2..6}` (rounds 1–48 once each; seeds 5–6 at fc149e7). Hard training success, rounds 33–48 (%):
  | seed | h | u | usep | usep − h | h − u | recovery |
  |---|---|---|---|---|---|---|
  | 2 | 9.7 | 3.6 | 16.9 | +7.2 | +6.1 | 2.19 |
  | 3 | 14.5 | 5.9 | 14.6 | +0.2 | +8.6 | 1.02 |
  | 4 | 12.6 | 5.2 | 7.6 | −5.0 | +7.4 | 0.33 |
  | 5 | 12.1 | 4.4 | 14.6 | +2.5 | +7.7 | 1.33 |
  | 6 | 10.6 | 3.8 | 11.5 | +0.9 | +6.8 | 1.13 |
  Mean over seeds 2–6: usep − h = +1.2 (range −5.0 to +7.2); h − u = +7.3 (range +6.1 to +8.6). Means: h 11.9
  (spread 4.8), u 4.6 (2.2), usep 13.1 (9.3). The account's prediction of F-core-more (usep ≈ h: difference < half
  the seed spread, 2.4; u below both) is met; usep's spread is ~2× h's, as the take-off-noise reading predicted.
  Recovery ≥ 1 in 4 of 5 seeds. The pre-set H3 verdict (seeds 2–4) is unchanged; this is follow-up evidence beside
  it. Rounds 49–64 exist only for seeds 2–4 (F20, F24). Every u is below every h and every usep. Training fit only
  (F29); held-out in F-heldout.
- **F31 (2026-11-23, logs only; owner-requested extension F-seed4) — seed 4's failure to recover is take-off
  variance with one identifiable chance event, not a mechanism of separate states.** `reports/tables/seed4.md`
  (`reports/build/seed4.py`). (1) The step is restored: hard update per arrival in usep-s4 0.037–0.059, as h-s4
  (0.030–0.047). (2) Informative hard groups were as frequent as in h-s4 before the gap opened (rounds 17–32: 2.00 vs
  1.69 mixed groups per round). (3) Learning in every run is carried by a few problems that "take off" (h's top 3
  problems give 40–47% of its correct answers in rounds 33–48), and which problems take off differs between arms of
  the same seed (e.g. s6: usep took off on omni-1362, omni-2584; h on omni-1391). (4) In usep-s4 the problem that was
  taking off, omni-2215 (5/16 at rounds 15 and 29; h-s4 reached 12/16 by round 47), produced a hard-gradient spike at
  round 29 (pre-clip norm 26.4, importance ratio up to 457 on a wrong answer's token) and regressed to 0–1/16 at every
  later visit; a second spike hit it at round 47 (28.3). Each optimizer step trains one hard group (step k ↔ hard
  group k: 0 mismatches in 6,000 step-group pairs), so the global clip scaled that group's gradient by 1/26 and its
  signal was lost. (5) Such spikes are not specific to separate states: 8 of the 11 spikes > 5 in the whole study
  come from omni-2215, in h, hlr2, hyoked, uh and usep; h-s2's omni-2215 also regressed after a spike (10/16 at round
  41 → 1 → 0). They come from the policy-gradient loss, whose clip does not bound negative-advantage tokens whose
  ratio grows (no dual clip), and affect any arm. (6) omni-2215 accounts for 16 of the 51-answer gap between h-s4
  and usep-s4 in rounds 33–48; the rest is spread over problems without spikes (omni-2584 0 vs 12, omni-1391 6 vs
  21). (7) With five seeds usep-s4 is the one low seed; usep's mean equals h's (F30). No run added: the logs separate
  the candidates, and a counterfactual replay would need a round-28 checkpoint that was not kept. Exploratory (one
  event; rule chosen after seeing the data).
- 2026-11-23 harvested `s01-wbx-06` job `fc-01M84AZ4KH4R6TAPGMPSB6M436` sha `93c536a` recipe `4654f2e` state FAILED used 0:00:02 (est. $0.000) -> `artifacts/results/s01-wbx-06/` (2 files, 4.0 KB)
- 2026-11-23 harvested `s01-wbx-06` job `fc-01M84CKPKGFB9N2XBPD3TSAAP0` sha `de977b1` recipe `d687a43` state COMPLETED used 0:00:12 (est. $0.000) -> `artifacts/results/s01-wbx-06/` (22 files, 276.7 KB)
- 2026-11-23 harvested `s01-wbx-07` job `fc-01M84AZ6M9TA1JPD8QA2YY2QCC` sha `93c536a` recipe `ac3cbe2` state COMPLETED used 0:00:17 (est. $0.001) -> `artifacts/results/s01-wbx-07/` (18 files, 325.2 KB)
- 2026-11-23 harvested `s01-wbx-08` job `fc-01M84CKTD1TQ107D6N47YW9BDC` sha `de977b1` recipe `5da04ee` state COMPLETED used 0:00:05 (est. $0.000) -> `artifacts/results/s01-wbx-08/` (10 files, 58.3 KB)
- 2026-11-23 harvested `s01-hx-s6` job `fc-01M84A8EMG1T4FV143APNSFKS5` sha `47ed8a7` recipe `cd0ab2b` state COMPLETED used 1:27:42 (est. $4.956) -> `artifacts/results/s01-hx-s6/` (5 files, 10.7 KB)
- 2026-11-23 harvested `s01-hx-s3` job `fc-01M84C39S6GG7JB0YA2YR76C0X` sha `3e9a1f3` recipe `a6a5a18` state COMPLETED used 1:48:30 (est. $6.131) -> `artifacts/results/s01-hx-s3/` (5 files, 10.7 KB)
- 2026-11-23 harvested `s01-hx-s2` job `fc-01M84C376K6FZ6MBYBVVF74170` sha `3e9a1f3` recipe `99614a9` state COMPLETED used 1:54:00 (est. $6.442) -> `artifacts/results/s01-hx-s2/` (5 files, 10.7 KB)
- 2026-11-23 harvested `s01-hx-s4` job `fc-01M84C3C0PC4VAKFWEZ93GW2AD` sha `3e9a1f3` recipe `3fa548b` state TIMEOUT used 2:00:23 (est. $6.803) -> `artifacts/results/s01-hx-s4/` (4 files, 8.5 KB)
- 2026-11-23 harvested `s01-hx-s5` job `fc-01M84C3F9DGRGTKGDVFX6CVG78` sha `3e9a1f3` recipe `d8cdcf9` state TIMEOUT used 2:00:25 (est. $6.804) -> `artifacts/results/s01-hx-s5/` (4 files, 8.5 KB)
- **F32 (2026-11-23, final audit `artifacts/audits/2026-11-23-final-audit.md`) — corrections and added diagnostics.**
  An independent audit reran every build script (all tables byte-identical, all figures pixel-identical) and
  recomputed 31 report numbers (25 verified). It found these errors, now fixed in the report and the scripts:
  - **H3 verdict.** The pre-set H3 rule fails in two places:
    - its validity check (R(usep) in [0.8, 1.25] in ≥ 5 of 6 blocks) fails in seeds 2 (4/6) and 3 (3/6);
    - its puzzle condition fails in seeds 2 (−8.2 points) and 3 (−7.0). The condition is usep's easy-puzzle
      training success within 5 points of peasy; seed 4 is −2.2. On held-out puzzles it passes or is close
      (−0.4, +5.1, +7.0).

    Only the success component is met (2 of 3 seeds). By the pre-set rule H3 is **undecided** on rounds 33–48, as
    on 49–64. Earlier versions of `analysis.py` ignored these two conditions, while the same kind of check made
    H2 seed 2 "invalid". The pre-set verdicts now also use only the planned seeds 2–4; seeds 5–6 enter only the
    follow-up rule.
  - **H1, follow-up seeds.** Seed 5 supported; seed 6 undecided (block 1 R = 1.13, the step-1 artifact, as in seed 3).
  - **False statements in the report:**
    - "within 2× of √share in every block of every seed": two blocks miss even without step 1 (u s4, s6 block 1: 2.46,
      2.47);
    - "held-out pass@1 within ±0.04 of base in every run": h-s4 reaches 9.8%, usep-s2 9.4%;
    - the probe-likelihood "direct effect" argument: the instrument falls when hard math is learned (F12), so it
      cannot show harm or its absence;
    - several numbers not traceable to scripts, now computed in `reports/build/diagnostics.py` (D10).
  - **Unrecorded deviation:** mixed A100 variants (D31).
  - **Added diagnostics** (`reports/tables/diagnostics.md`, exploratory):
    - D1: success among non-truncated attempts raises the long-answer arms (usep 19.9/16.0/7.8/17.6/12.1; h-s5 15.4
      vs 12.1); the 8,192-token cap penalises them.
    - D2: the hard step per real-gradient step, run / h: u 0.21–0.26, uh 0.29–0.36, ub2 0.25, hyoked 0.23–0.34,
      hlr05 0.50, hevent 0.95, hlr2 2.09, usep 0.86–1.07, uhsep 0.95–1.00.
    - D3: the law's misses depend on how many first steps are excluded; with the old runs' convention (round 1 = 4
      steps) every shared-state block of this study is within 2×.
    - D4: ub2 against its own β2-weighted share gives R/S_b2 1.09–1.55 instead of R/S 1.14–1.72.
    - D5: within-run R–S correlations are partly a common time trend; block-to-block differences correlate at
      −0.19 to 0.91.
    - D6: recovery is robust to removing the spike problem or each seed's top-3 problems (seed 4: 0.33 → 0.44 / 0.61).
    - D7: at identical weights, arms whose sampling batch differs (h vs u) differ by up to 3 of 64 correct answers in
      round 1, a direct measure of sampling noise.
    - D9: gradient cosines are near-perpendicular (median |cos| 0.014–0.020), but ~600–800× the chance scale for 1.7e9
      weights; signed mean ≈ 0.
- 2026-11-23 harvested `s01-hx-tail` job `fc-01M84K1AHBK1P012AY9D6X7HWH` sha `8a8beba` recipe `20b3c49` state COMPLETED used 1:39:45 (est. $5.637) -> `artifacts/results/s01-hx-tail/` (4 files, 8.5 KB)
- **F33 (2026-11-23, owner-requested extension F-heldout; rule pre-set in FAMILIES, amended by D28 before results)
  — on held-out hard problems, separate states give no measurable gain over the shared state; the gains are on the
  training problems.** `reports/tables/heldout.md` (`reports/build/heldout.py`), jobs `s01-hx-s2..s6`, `s01-hx-tail`:
  final weights of h, u, usep in every seed (round 64 for seeds 2–4, 48 for 5–6). Each model was evaluated on 32
  held-out hard problems × 64 attempts and on the 32 training problems × 32 attempts, with the same sampler and
  per-problem seeds as every evaluation.
  | pass@1 (%) | s2 | s3 | s4 | s5 | s6 |
  |---|---|---|---|---|---|
  | held-out h / u / usep | 3.5 / 3.7 / 4.4 | 4.7 / 4.7 / 4.9 | 9.1 / 5.7 / 3.7 | 6.9 / 3.5 / 7.1 | 3.0 / 3.1 / 4.2 |
  | training h / u / usep | 14.8 / 8.7 / 21.6 | 25.9 / 10.4 / 19.1 | 21.9 / 12.4 / 10.1 | 15.3 / 6.2 / 22.0 | 12.6 / 4.5 / 17.5 |
  Held-out, mean over 5 seeds:
  - **usep − u:** +0.72 points; 95% bootstrap over problems [−0.02, +1.50]; over seeds then problems [−1.02, +2.57];
    positive in 4 of 5 seeds → **no measurable difference** by the pre-set rule.
  - **h − u:** +1.30, [+0.58, +2.08]; over seeds then problems [−0.30, +3.13]; positive in only 2 of 5 seeds (s4, s5:
    +3.4, +3.5; the rest −0.2 to 0.0) → **unresolved** (mean < 1.5).

  Training problems, same models: usep − u +9.63 [+5.47, +14.12], h − u +9.69 [+5.31, +14.61] → both "help".
  So the shared state's slowdown, and separate states' recovery, are large on the problems trained on and small or
  absent on unseen problems of the same kind, after 48–64 rounds. Base held-out pass@1 is 2.3% (16 attempts); every
  trained model is at 3.0–9.1%.

  Caveat: truncation at 8,192 tokens is high in some arms (held-out h-s4 20.6%, usep-s2 19.2%, usep-s5 14.2%) and
  earns zero, which depresses the long-answer arms on both sets.
- **CLARIFICATION to F33 (2026-11-23, owner §15).** Held-out performance had no pass or fail rule in any pre-set
  test; the held-out result neither confirms nor refutes the mechanism. The accurate reading is that the slowdown
  itself is not measurable on held-out problems at 48–64 rounds (hard alone − shared +1.30, positive in 2 of 5
  seeds), so there was no held-out deficit for separate states to repair. Power: the comparison detects about 1.1
  points with 80% power (problems as the unit; 32 problems × 64 attempts × 5 seeds), 2.5–3.4 points with seeds as a
  random factor (`reports/tables/heldout.md`). Differences of the observed size (1–2 points) cannot be told from none.
- 2026-11-23 harvested `s01-hx-hpz` job `fc-01M84HPXRJWAYGD63J41654PGW` sha `ffa2fb0` recipe `85e3b43` state COMPLETED used 2:38:09 (est. $8.937) -> `artifacts/results/s01-hx-hpz/` (6 files, 12.9 KB)
- **F34 (2026-11-23, owner-requested extension, D29; 2 seeds, exploratory) — hard-puzzle companion, re-evaluated:
  separate states lift training-problem performance clearly, held-out not measurably.** Job `s01-hx-hpz`
  (`reports/tables/heldout.md`, last section). The round-48 weights of uh and uhsep, seeds 2–3, were evaluated on
  32 held-out problems × 64 attempts and 32 training problems × 32 attempts.
  | pass@1 (%) | uh s2 | uhsep s2 | uh s3 | uhsep s3 |
  |---|---|---|---|---|
  | training problems | 5.8 | 13.8 | 10.8 | 20.1 |
  | held-out | 4.1 | 5.7 | 7.0 | 6.1 |
  - **Training problems:** uhsep − uh = +8.0 and +9.3, mean +8.64 [+3.96, +14.11] (problems resampled). This is
    larger and more precise than the on-policy training success of rounds 33–48 (+3.7, +3.8; F22).
  - **Held-out:** +1.6 and −0.9, mean +0.32 [−0.93, +1.73]; no measurable difference.
  - **Comparison with hard-alone:** not available at round 48. h was re-evaluated only at its final round-64 weights
    (D28).

  The hard-puzzle case therefore shows the same pattern as easy puzzles (F33): the repair is visible on the
  training problems, and no held-out deficit or gain is measurable at 48 rounds. The pre-set H5 verdict (undecided)
  is unchanged; this is supporting evidence.
- 2026-11-23 harvested `s01-wbup-01` job `fc-01M84TX2645KB69VDK57ZM2SVW` sha `1c17567` recipe `1da0e8d` state COMPLETED used 0:01:11 (est. $0.003) -> `artifacts/results/s01-wbup-01/` (2 files, 4.3 KB)
- 2026-11-23 harvested `s01-hashes` job `fc-01M84TRSAGWHBGG714D5RGF6KK` sha `dfa3d9a` recipe `4fe426d` state COMPLETED used 0:04:57 (est. $0.037) -> `artifacts/results/s01-hashes/` (3 files, 1345.0 KB)
