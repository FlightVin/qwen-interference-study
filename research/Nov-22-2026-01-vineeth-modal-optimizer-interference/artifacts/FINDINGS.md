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
