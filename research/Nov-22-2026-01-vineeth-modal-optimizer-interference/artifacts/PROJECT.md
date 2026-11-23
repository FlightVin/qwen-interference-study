# PROJECT — study `Nov-22-2026-01-vineeth-modal-optimizer-interference`

Purpose: the complete mandate of this study. Short name: **s01**. Owner: Vineeth. Deadline: **2026-11-28**.
Budget: **$250** of Modal credits, for this study alone.

This file is always the current mandate. The owner's changes are written into it in place; it has no amendment
list. The owner's words are kept verbatim, with dates, in `project-instructions.md`; where the two differ, that
file wins. `reports/00-initial-hypothesis.md` explains the reasoning behind the hypotheses below.

## Start here

State on 2026-11-22: no training run has been made. Done so far: the phase-2 data is on Modal and verified
(FINDINGS F2, F3); the W&B secret works (run `s01-verify-wandb`); the study's Modal app `qis-nov22-01` is
deployed with the `base` image; a simulation backs the hypotheses (FINDINGS F1). `STATE.md`, `CHECKLIST.md` and
`FAMILIES.md` are still empty templates, and the repository has no training code (`src/` does not exist).

Your first session, in this order:
1. Read this file once in full, then `reports/00-initial-hypothesis.md`, `FINDINGS.md`, `DECISIONS.md`,
   `harness/modal/CARD.md`, and the phase-2 code named in section 4.
2. Run the four harness self-tests under this study (`harness/agent.md`, "First session", step 3).
3. Write `STATE.md` and `CHECKLIST.md` from sections 7 and 8, and one `FAMILIES.md` entry per row of the table
   in section 6, with the predictions of section 2.
4. Start section 7, step 1 (port the code) and step 4 (free analysis of the old logs) at once. Do not wait for
   the owner at any point.

## 0. How to work on this study

You are an independent, competent researcher. The owner will not watch the runs. Proceed without asking.

- **Decide, record, continue.** When this file leaves a choice open, make it with sound judgement, write it in
  `DECISIONS.md` with the reason, and go on. Do not wait for approval.
- **Solve blockers yourself.** A failed run, an out-of-memory error, a missing package, a dataset that cannot be
  filled, a slow GPU type, a Modal incident: diagnose it from the evidence, try the alternatives, and record
  what you did in `IMPLEMENTATION-LOG.md`. A blocker on one run must not stop the other runs.
- **Keep the controls fixed.** Sections 3 to 7 fix every setting that a comparison depends on. Do not change one
  to make a run easier or cheaper. If a fixed setting proves impossible, change it for every run of the affected
  comparison, record the deviation in `DECISIONS.md`, and state it in the report.
- **Ask the owner only for these:** spending beyond $250; deleting data that this study did not create; a secret
  that only the owner can create; a change to the objective or to a hypothesis. Ask in one message, with your
  recommendation, and continue with all work that does not depend on the answer.
- **Follow evidence, not the plan.** If a result contradicts the account in section 2, that is a finding. Design
  the run that explains it, inside the budget, and say what you dropped to pay for it.
- Commit to `main` and push after every change (`harness/agent.md`).

## 1. Objective

In the main study of the midway report (`context/midway-report.pdf`), easy word puzzles slowed GRPO learning on
hard math problems, although the gradients of the two tasks were perpendicular. This study answers three
questions.

1. **Mechanism.** How does the optimizer make one task slow another when their gradients do not conflict?
2. **Fix.** Which change to the optimizer removes the slowdown and still lets the companion task learn?
3. **Generality.** Does the fix hold when the companion is hard as well as when it is easy?

**North star (owner).** Hard math trained together with an unrelated companion reaches the same hard-problem
performance, at the same number of rounds, as hard math trained alone, and the companion learns as well as it
does alone. The change must be in the optimizer dynamics. Two task sets only; more domains are future work.

The owner also asks: which changes to Adam would help GRPO in general? Section 9 requires a ranked answer.

## 2. Hypotheses

The account: Adam divides each weight's update by the running average size of that weight's gradients. In a
joint run that average covers both tasks, so the tasks share one step of fixed size and the task with the larger
gradients takes most of it.

| # | Claim | Prediction | Refuted if |
|---|---|---|---|
| H1 | **Shared divisor.** The hard task's step in a joint run equals its solo step times √(hard share) (share: section 3) | In the old logs and in the `u` runs: (hard update norm in `u`) / (update norm in `h`), same seed and round, follows √(hard share); about 0.2–0.4 in rounds 1–16 | the ratio does not follow the share |
| H2 | **Sufficiency.** The slowdown is this step cut and nothing else | `hyoked` reproduces the hard curve of `u` with no companion: its primary metric is within 2 points of `u`, same seed | `hyoked` is more than 2 points above `u` in both seeds |
| H3 | **Fix.** Separate optimizer states remove the slowdown | (`usep` − `u`) / (`h` − `u`) ≥ 0.8 on the primary metric, in both seeds; easy-puzzle success of `usep` within 5 points of `peasy` (seed 0) on the two puzzle metrics of section 8, for both seeds | the ratio is under 0.5 in both seeds |
| H4 | **Memory.** With β2 = 0.999 and 192 steps, the divisor is close to a whole-run average | `ub2` is within 2 points of `u` over rounds 1–16 and above `u` over rounds 25–48 (hard training success, seed 0) | `ub2` tracks `u` throughout |
| H5 | **A companion that is never solved suppresses for the whole run; the task with the smaller gradients pays** | `uh`: hard training success stays below `h` in each 8-round block through round 48, while hard-puzzle success is within 5 points of `phard`. `uhsep`: (`uhsep` − `uh`) / (`h` − `uh`) ≥ 0.8 | hard math in `uh` catches up with `h` by rounds 41–48 |
| H6 | **Alone, Adam boosts a task that rarely gets a gradient** | `hevent` is below `h` (seed 0) on hard training success over rounds 1–32 | `hevent` matches or beats `h` |
| H7 | **Clipping and step sharing are not the cause** | `unoclip` and `ualt` keep the hard update norm within 20% of `u` over rounds 1–12 (section 6, "Judging H7") | either restores the solo hard update norm |

Arm names (`h`, `u`, `usep`, …) are defined in section 6; "points" are percentage points of success. **If the
slowdown does not reproduce** (`h` − `u` under 2 points on the primary metric in a seed), H2, H3 and H4 cannot
be judged from that seed: say so, and report what `u` did instead. That outcome is itself a finding about the
main study.

Explanations that compete with the account, to be checked in every joint run:
- **Behaviour.** Puzzle training makes hard answers shorter, truncated or unboxed. Compare answer length,
  truncation and format failures of hard answers between arms.
- **Direct effect of the companion's update** on the hard objective. Report the summed projection of each task's
  update on the hard direction, per arm.
- **Seed variation.** The main study's two +Unrelated seeds reached 10% hard success at rounds 48 and 75.

## 3. Definitions

| Term | Meaning |
|---|---|
| hard math | `hard_train.json` (32 problems) and `hard_heldout.json` (32) of the main study. The base model solves each 2–4 times in 128 attempts |
| easy puzzles | `companion_unrelated.json`: 64 Reasoning Gym problems (22 word sorting, 21 letter jumble, 21 spell backward), base success 5–11 of 16 |
| hard puzzles | a pool built in this study (section 5): the same puzzle types at harder settings, base success 2–6 of 64 |
| group | the 16 attempts at one problem in one round. A **mixed** group has at least one correct and one wrong attempt; only it gives a gradient |
| round | sampling, then the optimizer steps of section 4 |
| arrival | a step in which a task's gradient is not exactly zero |
| hard share | at step t: (sum over steps 1..t of the hard task's squared gradient norm after clipping) / (the same sum for both tasks). Also logged with the weights of Adam's second-moment average (β2, bias-corrected) |
| update split | the hard part and the companion part of the applied update, obtained from the per-task first moments (phase 2: `Trainer._update_terms`) |
| hard direction | the gradient that raises the mean log-likelihood of the stored correct solutions of the 32 training problems, each problem weighted equally |
| puzzle direction | the same, for the puzzle likelihood probes of section 5 |

## 4. Training protocol, identical in every run unless section 6 says otherwise

Reference implementation: `previous-phases/qwen-interference-study-phase-2/` (`ri/`, `scripts/train_grpo.py`).
Port it to `src/` and keep these settings exactly.

| Setting | Value |
|---|---|
| Model | `Qwen/Qwen3-1.7B`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, non-thinking chat template, all weights trained, every run starts from these base weights |
| Sampling | vLLM in the training process, 16-bit weights, temperature 1.0, top-p 1.0, at most 8,192 new tokens, context 12,288, 16 attempts per problem |
| Prompts and graders | as in `ri/prompts.py` and `ri/grading.py`; a truncated answer earns 0 |
| Round | 4 hard problems and 4 companions sampled; then 4 optimizer steps; step k trains hard group k and companion group k |
| Schedule | `ri/schedule.py` with the run's seed: the 32 training problems are reshuffled every 8 rounds, so each problem is trained exactly once in rounds 1–8, 9–16, ..., 41–48. Puzzles: a seeded shuffle of the pool, 4 per round |
| Sampling seeds | `seed_for(problem id, "train/s<seed>/r<round>")` as in phase 2 |
| Objective | GRPO: advantage = (reward − group mean) / (group std + 1e-6); clipped ratio 0.8–1.2; step 1 of a round on-policy, later steps against the sampling policy; no KL or entropy term |
| Loss scale | per attempt, mean over its tokens; sum over attempts divided by **32** in every run, including runs with one task |
| Optimizer | AdamW, learning rate 2e-6, β1 0.9, β2 0.999, ε 1e-8, weight decay 0, weights and state in 32-bit, forward and backward under 16-bit autocast |
| Clipping | global gradient norm clipped to 1.0 |
| Zero gradient | a step whose gradient is exactly zero is still taken (Adam moves on its momentum) |
| Length | 48 rounds = 192 optimizer steps |
| Seeds | 0 and 1 |

**GPU rule.** All runs that are compared with each other use the same GPU type. The separate-state runs need an
80 GB GPU, so the default is A100-80GB for every run. The canary (section 7) may show that another single type
is cheaper for the whole plan; record the choice. Never mix types inside one hypothesis test.

## 5. Data

**Already on Modal, verified (FINDINGS F2).** Volume `qis-data`, path `/data/phase2-main-study/`. Read from it;
never write to it. Dataset files are in `data/final/`; check these hashes at the start of every run:

| File | Items | SHA-256, first 12 characters |
|---|---|---|
| `hard_train.json` | 32 | `bdc13de7fc30` |
| `hard_heldout.json` | 32 | `f42c448591e3` |
| `companion_unrelated.json` | 64 | `4d1216f3822e` |
| `math500_check.json` | 100 | `6ad274fd7956` |

Paths: datasets from `/data/phase2-main-study/data/final/`; this study's pools from `/data/<study ID>/pools/`;
run outputs to `/data/<study ID>/runs/<run>/`; the model cache on the `/hf` Volume (the model is public; the
canary downloads it once).

The related, conflicting and guided files are there too; this study does not train on them. Remove the phase-2
check that refuses to start without them. The same folder holds the logs and all sampled answers of the ten
128-round main-study runs (`data/runs/`). A laptop copy is at `../babel-export/` beside the repository.

**To build in this study**, under `/data/<study ID>/pools/`, each with a manifest (generator settings, seeds,
screening counts per problem, SHA-256) recorded in FINDINGS before any run uses it:

1. **Hard-puzzle training pool, 64 problems.** Generator: `reasoning-gym` 0.1.25, the three puzzle types, at
   settings harder than those of `scripts/build_unrelated.py`. Start from the phase-2 "version 1" settings,
   which were too hard for the easy pool (`data/final/companion_unrelated.v1.json`,
   `drl-results/collect/unrelated_diag.json`). Screen with the base model and the training sampling settings in
   two stages: 16 attempts, keep problems with 0–3 correct; then 48 more attempts, keep problems with **2–6
   correct of 64** (3.1–9.4%). Aim for at least 16 problems of each type; fill to 64 with the problems closest
   to 4 of 64. Sixteen attempts alone cannot resolve this band, hence the second stage.
2. **Held-out hard puzzles, 64 problems.** Same procedure and band, generated with different seeds, no problem
   text shared with the training pool.
3. **Held-out easy puzzles, 64 problems.** Generator settings and band of the main study's pool (5–11 correct of
   16), different seeds, no problem text shared with `companion_unrelated.json`.
4. **Likelihood probes.** For each puzzle training pool, 32 problems (spread over the types) with 2 correct
   base-model answers each, taken from the screening samples. For hard math, the stored `correct_solutions`:
   the first 2 per problem, for the 32 training and the 32 held-out problems.

**If the three puzzle types cannot fill a hard pool**, you may use other generators or datasets, or write
problems yourself. Conditions: an exact automatic grader; correct answers under about 300 tokens, so that the
companion's gradients stay large; the same two-stage screening and band; nothing related to the hard math
problems. Read 12 wrong and 12 correct base answers per new task by hand before use, to confirm that the grader
is right. Record source and counts.

## 6. The runs

Run name and experiment ID: `s01-<arm>-s<seed>`. Every run trains from the base weights; no saved model is
loaded. "Joint" means hard math plus a puzzle pool under section 4.

| Arm | Seeds | What differs from section 4 | Tests |
|---|---|---|---|
| `h` | 0, 1 | hard math only: 4 hard groups per round, one per step | reference |
| `u` | 0, 1 | joint with easy puzzles; nothing else | reference, H1 |
| `usep` | 0, 1 | joint with easy puzzles; **separate optimizer states** (below) | H3 |
| `hyoked` | 0, 1 | hard math only; learning rate of round r multiplied by μ_r (below) | H2 |
| `uh` | 0, 1 | joint with the hard-puzzle training pool; nothing else | H5 |
| `uhsep` | 0, 1 | joint with hard puzzles; separate optimizer states | H5 |
| `peasy` | 0 | easy puzzles only: 4 puzzle groups per round, the same puzzles in the same rounds as `u` seed 0 | reference for H3 |
| `phard` | 0 | hard puzzles only, the same puzzles in the same rounds as `uh` seed 0 | reference for H5 |
| `ub2` | 0 | joint with easy puzzles; β2 = 0.95 | H4 |
| `hevent` | 0 | hard math only; **skip on zero gradient** (below) | H6 |
| `unoclip` | 0 | joint with easy puzzles; no gradient-norm clipping; **12 rounds** | H7 |
| `ualt` | 0 | joint with easy puzzles; **one group per step** (below); **12 rounds** | H7 |

**Separate optimizer states (`usep`, `uhsep`).** Keep two Adam states, each with its own first and second
moments in 32-bit, the same β1, β2, ε and the same step counter. At every step: clip the hard gradient to norm
1.0 and the companion gradient to norm 1.0, each on its own; update each state with its own clipped gradient,
zeros included; apply θ ← θ − lr·(m̂_h/(√v̂_h + ε) + m̂_c/(√v̂_c + ε)). Required unit test before any such run: on
the CPU test model and a recorded gradient stream, the hard part of this update equals the update of a hard-only
run on the same hard gradients, to within 1e-6 relative error at every step.

**Learning-rate multiplier (`hyoked`).** Needs `h` and `u` of the same seed to be finished. For round r, let
a_r be the mean over the 4 steps of the hard update norm in `u`, and b_r the mean over the 4 steps of the update
norm in `h`. μ_r = (a_{r−2} + … + a_{r+2}) / (b_{r−2} + … + b_{r+2}), with the window cut at rounds 1 and 48,
limited to [0.05, 1.5]. Write the 48 values to `artifacts/results/` and to the Volume before the run starts.
All 4 steps of round r use μ_r. Everything else as `h`, including the seed.

**Skip on zero gradient (`hevent`).** If no hard group of a step is mixed, do not call the optimizer: weights,
moments and step counter stay unchanged. Log the number of skipped steps per round.

**One group per step (`ualt`).** 8 steps per round in the order hard 1, companion 1, hard 2, companion 2, …;
each step trains one group; one shared Adam state; global clip 1.0 per step; learning rate 1e-6, so that the
round's total step budget equals that of `u`. Step 1 on-policy, later steps against the sampling policy.

**Judging H7.** Compare the sum over a round's steps of the hard update norm (`ualt`, `unoclip`) with the same
sum in `u` seed 0, rounds 1–12. These two runs have no evaluations and no kept weights.

## 7. Order of work

1. **Port and test** the code on the laptop: unit tests and the CPU test with the fake sampler pass; new options
   each have a test; the separate-state equivalence test passes.
2. **Image.** Add a new image name in `envs/images.py` with the `grpo` pins plus `wandb==0.31.0`; do not edit
   `grpo`. Save its `pip freeze` under `envs/`. Every run of this study, the base evaluation and the pool
   screening use this one image.
3. **Canary** (`s01-canary`): `train_grpo.py --smoke` equivalent on the chosen GPU: 3 joint rounds, weight-sync
   check between trainer and sampler, a checkpoint, a resume in a second process, W&B logging, and one
   evaluation of each cost class (hard held-out at 8 attempts; MATH-500 at 4; the 64 easy training puzzles at 8,
   as a stand-in for the puzzle sets that do not exist yet). Then the same with separate states, to measure
   peak memory. Record seconds and dollars per round, per evaluation kind, and peak GPU memory in
   `harness/modal/CARD.md`. Recompute the budget table of section 10 from these numbers, write it to
   `DECISIONS.md`, and only then submit anything else.
4. **Free analysis** of the old logs (section 8, "old runs"). It needs no GPU and runs beside steps 1–3.
5. **Pools** of section 5, and the **base evaluation** `s01-base-eval` (round 0): all evaluation sets of
   section 8 on the base model, hard sets at 16 attempts. One run serves all arms.
6. **Core:** `h`, `u`, `usep`, both seeds, in parallel.
7. **Second wave**, in parallel as soon as their inputs exist: `hyoked` (after step 6 of the same seed), `uh`,
   `uhsep`, `peasy`, `phard`, `ub2`, `hevent`, `unoclip`, `ualt`.
8. **Audit, report, handover** (section 9). Results by 2026-11-26; writing on the last two days.

Read the first real metrics line of the first run of each arm before you release its second seed.

`study.toml` allows 8 GPU runs at once. Set `time=` of each recipe to 1.3 times the canary's measured need.
A run that Modal interrupts resumes from its last checkpoint; check after every resume that `rounds.jsonl` has
each round exactly once.

## 8. What every run measures

`rounds.jsonl` on the Volume is the record of truth. Every scalar below is also logged to W&B.

**Every optimizer step**
- Per task: gradient norm before clipping; clip coefficient; squared norm after clipping; whether it arrived;
  surrogate loss; number of attempts with a non-zero advantage; fraction of tokens with a clipped ratio; largest
  ratio.
- Hard share: cumulative and second-moment-weighted (section 3), overall and per layer.
- Update: norm of the total, of the hard part and of the companion part; the total as a fraction of
  lr·√(number of weights); per-layer norm of each part. In separate-state runs, also each state's own values.
- Adam state: norm of the first moment; mean of √(bias-corrected second moment).
- Cosine between the two tasks' gradients, raw and after Adam's rescaling.
- Projection of each task's update on the hard direction and, in joint runs, on the puzzle direction.
- Per layer: squared gradient norm of each task.

**Every round**
- Per task: success (correct of 64), number of mixed groups, number of groups with exactly one correct attempt.
- Per group: problem ID, correct count, mean tokens, mean tokens of correct and of wrong attempts, truncated
  count, attempts without a boxed answer, mean token entropy.
- Likelihood probes (section 5): mean log-likelihood per problem for hard training, hard held-out, the
  easy-puzzle probes and the hard-puzzle probes, in **every** run, whatever it trains. No sampling is needed.
  This shows what each run does to the task it does not train.
- Predicted change of the hard-training likelihood (sum of the projections of the round's updates) against the
  realised change.
- Weights: distance from the base weights; movement in this round; fraction of weights whose 16-bit sampling
  copy changed.
- Every sampled answer with its grade, to a compressed file per round on the Volume (not to W&B).
- Time per stage, peak GPU memory, learning-rate multiplier (`hyoked`), skipped steps (`hevent`).

**Directions.** Recompute the hard direction before rounds 1, 9, 17, 25, 33 and 41 in every run that trains
hard math, and the puzzle direction (from the probes of the trained puzzle pool) at the same rounds in joint
runs. `peasy` and `phard` compute the hard direction too, so that the effect of puzzle-only updates on hard math
is measured; they have no hard update to project.

**Evaluations** (fixed sampling seeds per problem, the same in every run; `seed_for(id, "eval")`):

| Set | Size | Attempts | When | In which runs |
|---|---|---|---|---|
| hard math, held-out | 32 | 8 | after rounds 8, 16, 24, 32, 40, 48 | every 48-round run that trains hard math; in `peasy` and `phard` after round 48 only |
| easy puzzles, held-out | 64 | 8 | after rounds 8, 16, …, 48 | every 48-round run |
| hard puzzles, held-out | 64 | 8 | after rounds 8, 16, …, 48 | every 48-round run |
| MATH-500 check | 100 | 4 | after rounds 24 and 48 | every 48-round run |
| base model (`s01-base-eval`) | all four sets and hard training | 16 for hard math, 8 for puzzles, 4 for MATH-500 | round 0 | once |

Per set and round: pass@1, pass@k for k = 2, 4, 8, mean tokens, truncation rate, success within 1k, 2k, 4k and 8k tokens, and
the per-problem counts. Hard training problems need no evaluation: rounds 1–8, 9–16, … each visit all 32 once
with 16 attempts, which gives per-problem curves in 8-round blocks.

The held-out sets never guide a choice. Choices use training-round metrics.

Write the round's checkpoint before an evaluation starts. An evaluation that was interrupted is redone in full
after the restart. Two evaluations of the same weights differed by up to 4 points of pass@1 in phase 1, because
the sampler is not bit-reproducible: treat a difference of under 4 points at a single evaluation as noise.

**If GPU memory forces a choice**, drop diagnostics in this order and apply the same drop to every run of the
comparison: puzzle direction; per-layer update norms; per-layer gradient norms; Adam-rescaled cosines. Never
drop the update split, the gradient norms, the hard share or the likelihood probes.

**Metrics for the hypotheses**
- **Primary:** mean hard training success over rounds 1–48. Report it per seed; the gap between arms is paired by
  seed. With two seeds, report both values, never a pooled test.
- **Secondary:** gain in hard-training likelihood from round 0 to 48; hard held-out pass@1 per evaluation;
  hard held-out likelihood per round.
- **Puzzle metrics:** mean puzzle training success over rounds 1–48, and held-out pass@1 after round 48.
- **Mechanism:** hard update norm per step, against √(hard share).

**Old runs (free analysis).** From `data/runs/` of the main study, the Hard, Unrelated and Related runs only:
(a) hard update norm in Unrelated against Hard and against √(hard share), seed 1 only, because the update split
was not logged for seed 0 (FINDINGS F3); (b) hard share from gradient norms, both seeds; (c) summed projection
of companion updates on the hard direction, Related against Unrelated; (d) hard answer length, truncation and
format in Unrelated against Hard. One seed makes (a) exploratory.

## 9. Records, checkpoints, W&B, deliverables

**Each run writes** to `$MX_RESULTS` (harvested; keep under the cap by downsampling per-layer series to one
value per round if needed): `run.json` (full configuration, commit, recipe hash, dataset hashes, GPU, package
versions), `rounds.jsonl`, `eval_r<NNN>.json`. Large files stay on the Volume under
`/data/<study ID>/runs/<run>/`.

**Checkpoints.** A resumable checkpoint (weights, optimizer states, round, random state) after every 8th round,
newest only, written to a temporary name and renamed. After round 48: keep the 16-bit weights of every 48-round
run as `weights_r048.safetensors`; keep the full checkpoint only for the six core runs (`h`, `u`, `usep`, both
seeds); delete every other full checkpoint. Delete the six after the final report is pushed, and record it.

**W&B (Weights & Biases).** Entity `RL-experiments`, project `qis-optimizer-interference`; run name =
experiment ID; group = arm; tags = study ID, seed, GPU type; config = `run.json`. A run that restarts resumes
the same W&B run (fixed run ID = experiment ID). Log online from the container through the Modal Secret
`wandb` (`WANDB_API_KEY`): put `secrets=wandb` in the header of every recipe. The secret exists and W&B accepts
it (run `s01-verify-wandb`, 2026-11-22). If W&B is unreachable, set `WANDB_MODE=offline`, write to
`/data/<study ID>/wandb/`, continue, and sync later: W&B never blocks a run. Log metrics and configuration only,
never sampled answers.

**Local copy of W&B.** After every `mx harvest`, and at least once per working session, bring the W&B data to
the laptop: for every run of the project, `history.csv` (all logged scalars), `summary.json` and `config.json`
under `artifacts/wandb/<run>/`. The laptop has no W&B key, so do the export in a small CPU experiment with
`secrets=wandb` that writes these files to `$MX_RESULTS` (compress them if they approach the harvest cap), then
harvest and copy them into place. Write the export script once (`reports/build/wandb_pull.py`) and reuse it.
Commit and push the result. If W&B and `rounds.jsonl` disagree,
`rounds.jsonl` wins; record the disagreement.

**Deliverables**
- `reports/report.md`: the account; a verdict with evidence for each of H1–H7; the north-star result for easy
  and for hard puzzles, with numbers per seed; the competing explanations; a ranked list of optimizer choices
  for GRPO (separate second moments, β2, stepping on zero gradient, loss averaging, clipping), each marked
  tested or predicted only; limits. Every claim is labelled exploratory or confirmed, with its number of
  training seeds.
- Figures, built by scripts in `reports/build/` from harvested files only: success per task and arm (the
  objective J), and per problem in 8-round blocks; likelihood per arm, training and held-out; held-out pass@1
  per evaluation for all four sets; gradient norm of each task before and after clipping; hard share; hard
  update norm against √(hard share); update projections; answer length and truncation; weight distance.
- `reports/handover.md`; `artifacts/audits/<date>.md` before the report.
- A complete negative result is acceptable. A mechanism claim without the run that tests it is not.

## 10. Budget

Estimates from Babel timings; step 3 of section 7 replaces them. `mx submit` enforces the $250 total.

| Item | Estimate |
|---|---|
| Canary, base evaluation, pool screening | $10 |
| `h`, `u`, `usep`, both seeds | $93 |
| `hyoked`, both seeds | $23 |
| `uh`, `uhsep`, both seeds | $70 |
| `peasy`, `phard` | $6 |
| `ub2`, `hevent` | $29 |
| `unoclip`, `ualt` | $8 |
| **Total** | **$239** |

Storage on the Volumes is billed too (about $0.09 per GB per month); include it in the recomputed table.

**If the recomputed plan does not fit in $250, cut in this order** until it does, and record each cut: MATH-500
evaluations; `hevent`; `ualt` and `unoclip`; hard held-out evaluations in the single-seed arms (keep round 48);
`ub2`; seed 1 of `hyoked`; seed 1 of `uh` and `uhsep`. Never cut `h`, `u` or `usep`, their evaluations, or the
logging of section 8. If money is left after all runs, spend it in this order: a third seed of `h`, `u` and
`usep`; then `usep` with the related companions of the main study.

## 11. Out of scope

- Arnav's work: the search over eight companion datasets, and the memory-free fix (rescale each task's gradient
  to equal average size, one shared Adam state). His credits are separate.
- More than two task sets; other model sizes; any change to the reward or to the loss averaging.
- "8 hard + 4 companions" from the team's task list: it changes signal and data together.

## Writing standard

The owner's full text is in `harness/agent.md`, "Writing standard". It applies to every record of this study.
