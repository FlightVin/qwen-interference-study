# PROJECT — study `Nov-22-2026-01-vineeth-modal-optimizer-interference`

Purpose: the complete mandate of this study. Short name: **s01**. Owner: Vineeth. Deadline: **2026-11-28**.
Budget: **$280** of Modal credits, for this study alone (raised from $250 by the owner on 2026-11-23 08:39 EST
for three owner-requested extensions: held-out re-evaluation, the seed-4 exception, the hard-puzzle case).

This file is always the current mandate. The owner's changes are written into it in place; it has no amendment
list. The owner's words are kept verbatim, with dates, in `project-instructions.md`; where the two differ, that
file wins. `reports/00-initial-hypothesis.md` explains the reasoning behind the hypotheses; it was written
before the tests were made numeric, and the table in section 2 of this file overrides the tests it lists.

**This file overrides `harness/agent.md` wherever the two differ.** In particular: do not stop and wait for the
owner after a failed step; do not ask the owner to approve drafts or plans; use the GPU type of section 4, not
an L40S; write owner changes into this file in place, not as an appended list; run tests on Modal, not on the
laptop (section 7).

## Start here

State on 2026-11-22: no training run has been made. Done so far:
- the phase-2 data is on Modal and verified (FINDINGS F2, F3);
- the old logs already agree with the first hypothesis in one seed (FINDINGS F4, F5);
- the W&B secret works (run `s01-verify-wandb`);
- the study's Modal app `qis-nov22-01` is deployed with the `base` image;
- a simulation backs the hypotheses (FINDINGS F1).

`STATE.md`, `CHECKLIST.md` and `FAMILIES.md` are still empty templates, and the repository has no training code
(`src/` does not exist).

Your first session, in this order:
1. Read this file once in full, then `reports/00-initial-hypothesis.md`, `FINDINGS.md`, `DECISIONS.md`,
   `harness/modal/CARD.md`, and the phase-2 code named in section 4.
2. Run the four harness self-tests under this study (`harness/agent.md`, "First session", step 3).
3. Write `STATE.md` and `CHECKLIST.md` from sections 7 and 8, and one `FAMILIES.md` entry per row of the run
   table in section 6, with the predictions of section 2.
4. Start section 7, step 1 (port the code) and step 4 (analysis of the old logs) at once. Do not wait for the
   owner at any point.

## 0. How to work on this study

You are an independent, competent researcher. The owner will not watch the runs. Proceed without asking.

- **Decide, record, continue.** When this file leaves a choice open, make it with sound judgement, write it in
  `DECISIONS.md` with the reason, and go on. Do not wait for approval.
- **Solve blockers yourself.** A failed run, an out-of-memory error, a missing package, a pool that cannot be
  filled, a slow GPU type, a Modal incident: diagnose it from the evidence, try the alternatives, and record
  what you did in `IMPLEMENTATION-LOG.md`. A blocker on one run must not stop the other runs.
- **Keep the controls fixed.** Sections 3 to 8 fix every setting that a comparison depends on. Do not change one
  to make a run easier or cheaper. If a fixed setting proves impossible, change it for every run of the affected
  comparison, record the deviation in `DECISIONS.md`, and state it in the report.
- **Ask the owner only for these:** spending beyond $280; deleting data that this study did not create; a secret
  that only the owner can create; a change to the objective or to a hypothesis. Ask in one message, with your
  recommendation, and continue with all work that does not depend on the answer.
- **Follow evidence, not the plan.** If a result contradicts the account in section 2, that is a finding. Design
  the run that explains it, inside the budget, and say what you dropped to pay for it.
- **Aim at understanding, not at finishing the table.** The planned runs are the minimum. The owner wants a
  fundamental account of how optimizer dynamics couple tasks under GRPO, and has reserved time for follow-up
  work of your own design (section 7, step 8).
- Commit to `main` and push after every change.
- **Precision (owner, 2026-11-23).** All Adam state stays fp32: both moments, and both states in separate-state
  runs, including moments kept on the CPU under the memory fallback. If memory is tight, follow the fallback
  order of section 4; never lower precision.
- **Two-hour reviews (owner, 2026-11-23), until the study is frozen.** Every 2 hours, pause and answer briefly in
  writing: (a) progress against CHECKLIST.md and the dates of section 7, ahead or behind and by how much;
  (b) money: `bin/mx cost --metered` against the plan, and whether the rest fits; (c) evidence for each of H1–H7
  and how sure; (d) direction: is the next planned run still the most informative, what would change if starting
  now, is anything in progress no longer worth finishing; (e) the one risk most likely to make the study fail or
  mislead, and the response; (f) waste since the last review and the rule that avoids it; (g) the decision for
  the next 2 hours and what to stop. If (d) says change course, change it and record why in DECISIONS.md. Append
  each review, dated and timed, under about 40 lines, to `artifacts/log/reviews.md`; update STATE and CHECKLIST
  if it changed anything; commit and push. A review is a pause to think, not a status poll: keep waiting on runs
  with `bin/mx-watch`. The orchestrator schedules the reviews itself.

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

What the old runs say about scale (FINDINGS F4, F5; 48 of their 128 rounds): hard training success in rounds
33–48 was 12.4% and 12.2% for Hard only, and 2.6% and 8.2% with easy puzzles. The hard part of the update in
the joint run was 0.15–0.30 of the Hard-only update. Success differences are therefore a few points and the two
seeds of one arm differ by up to 5.6 points, while update sizes differ by a factor of about 5 with little noise.
**For this reason every hypothesis has an update-size test (decisive) and a success test (supporting).**

Notation. Arms (`h`, `u`, `usep`, …) are defined in section 6. A **block** is 8 rounds (1–8, 9–16, …, 41–48).
For a run X and a block, U_hard(X) is the sum over the block's optimizer steps of the norm of the hard part of
the applied update. R(X) = U_hard(X) / U_hard(`h`, same seed, same block). S(X) = √(cumulative hard share of X)
at the end of the block (section 3). "Success" is hard training success in rounds 33–48, in percentage points.
**Second window (owner, 2026-11-22).** Every success test is also reported on rounds 49–64, labelled "added by
owner instruction of 2026-11-22"; rounds 33–48 remain the pre-set test. The 4-point rule of H2 and H3 is applied
to each window separately. Whether the slowdown reproduced is judged from seeds 2 and 3 together, never from one
seed.
The **noise floor** N is the larger of 3 points and the largest difference between two seeds of the same arm
among `h`, `u`, `usep`.

| # | Claim | Update-size test (decisive) | Success test (supporting) | Refuted if |
|---|---|---|---|---|
| H1 | **Shared divisor.** The hard step in a joint run is its solo step times √(hard share) | In `u`, every seed: R ≤ 0.5 in all 6 blocks, and 0.5·S ≤ R ≤ 2·S in at least 5 of 6 blocks | `u` below `h` | R > 0.8 in most blocks, or R outside [0.5·S, 2·S] in 3 or more blocks |
| H2 | **Sufficiency.** The slowdown is this step cut and nothing else | Validity check: U_hard(`hyoked`) within 15% of U_hard(`u`) in every block | `hyoked` within N of `u`, same seed; likelihood gain within the seed spread | `hyoked` above `u` by more than N in every seed (the companion harms beyond the step cut), or below by more than N (the companion helps) |
| H3 | **Fix.** Separate optimizer states remove the slowdown | Validity check only (it holds almost by construction, given the unit test): in `usep`, every seed, 0.8 ≤ R ≤ 1.25 in at least 5 of 6 blocks | **Decisive for H3.** In at least 2 of 3 seeds with `h` − `u` ≥ 4 points: (`usep` − `u`) / (`h` − `u`) ≥ 0.8, and the same ratio on likelihood gain ≥ 0.8. Easy-puzzle metrics of `usep` within 5 points of `peasy` | the validity check holds but `usep` stays within N of `u` in every seed where `h` − `u` ≥ 4 points: the step cut is not what slows learning |
| H4 | **Memory.** With β2 = 0.999 and 192 steps the divisor is close to a whole-run average | Here R(`ub2`) = U_hard(`ub2`) / U_hard(`hb2`), because β2 changes the solo step too. A **late block** is any block after the first block whose mean easy-puzzle training success in `u` seed 2 is at least 85%. R(`ub2`) ≥ 1.3 × R(`u`) in every late block; within 20% of R(`u`) in blocks 1 and 2 | (`ub2` − `hb2`) − (`u` − `h`) > 0 (exploratory, one seed) | R(`ub2`) within 20% of R(`u`) in the late blocks. If there is no late block, H4 is undecided |
| H5 | **A companion that is never solved suppresses for the whole run; the task with the smaller gradients pays** | In `uh`, every seed: R ≤ 0.5 in all 6 blocks, and R in block 6 at most 1.5 × R in block 1. In `uhsep`: 0.8 ≤ R ≤ 1.25 in at least 5 of 6 blocks | `uh` below `h` by at least N; hard-puzzle training success of `uh` within 5 points of `phard` | R of `uh` rises above 0.8 by block 6 |
| H6 | **Alone, Adam boosts a task that rarely gets a gradient** | Per block, A = U_hard / (number of steps with a hard gradient in the block). A(`hevent`) < A(`h`) in at least 5 of 6 blocks, and the distance of the weights from the base model after round 48 is under 0.9 × that of `h` | `hevent` below `h` on success and on likelihood gain (exploratory, one seed) | the weight distance of `hevent` is at least 0.9 × that of `h` |
| H7 | **Clipping and step sharing are not the cause** | Rounds 1–12: R(`unoclip`) ≤ 0.5 and R(`ualt`) ≤ 0.5 | none (12 rounds) | either R ≥ 0.8 |

If a test lands between its "supported" and "refuted" conditions, report the numbers and call it undecided.
**If the slowdown does not reproduce** (`h` − `u` under 4 points in every seed), the success tests of H2 and H3
cannot be judged; the update-size tests still can. Say so plainly.

Explanations that compete with the account, to be checked in every joint run:
- **Behaviour.** Puzzle training makes hard answers shorter, truncated or unboxed. Compare answer length,
  truncation and format failures of hard answers between arms.
- **Direct effect of the companion's update** on the hard objective: the summed projection of each task's update
  on the hard direction, per arm.
- **Total step size.** `usep` and `uhsep` apply a larger total update than `u`. Report total update norms, and
  the easy-puzzle and MATH-500 results, beside every `usep` claim.
- **Seed variation**, through the noise floor N.

## 3. Definitions

| Term | Meaning |
|---|---|
| hard math | `hard_train.json` (32 problems) and `hard_heldout.json` (32) of the main study. The base model solves each 2–4 times in 128 attempts |
| easy puzzles | `companion_unrelated.json`: 64 Reasoning Gym problems (22 word sorting, 21 letter jumble, 21 spell backward), base success 5–11 of 16 |
| hard puzzles | a pool built in this study (section 5): the same puzzle types at harder settings, base success 2–6 of 64 |
| group | the 16 attempts at one problem in one round. A **mixed** group has at least one correct and one wrong attempt; only it gives a gradient |
| arrival | a step in which a task's gradient is not exactly zero |
| hard share | at step t: (sum over steps 1..t of the hard task's squared gradient norm, as it enters the optimizer after clipping) / (the same sum for both tasks). This cumulative form is the one the hypotheses use. A second form with Adam's own weights (β2, bias-corrected) is logged beside it |
| update split | the hard part and the companion part of the applied update. In shared-state runs: from a running companion first moment, as `Trainer._update_terms` of phase 2 does. In separate-state runs: each state's own Adam step. In a hard-only run the hard part is the whole update |
| hard direction | the gradient that raises the mean log-likelihood of **all** stored correct solutions of the 32 training problems, each problem weighted equally (phase 2: `Trainer.hard_direction`) |
| puzzle direction | the same, for the likelihood probes of the trained puzzle pool |
| likelihood probe | a fixed set of correct answers whose mean token log-likelihood is logged every round (section 5) |

## 4. Training protocol, identical in every run unless section 6 says otherwise

Reference implementation: `previous-phases/qwen-interference-study-phase-2/` (`ri/`, `scripts/train_grpo.py`).
Port it to `src/` and keep these settings exactly.

| Setting | Value |
|---|---|
| Model | `Qwen/Qwen3-1.7B`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, non-thinking chat template, all weights trained; every run starts from these base weights |
| Sampling | vLLM in the training process, 16-bit weights, temperature 1.0, top-p 1.0, at most 8,192 new tokens, context 12,288, 16 attempts per problem |
| Prompts and graders | as in `ri/prompts.py` and `ri/grading.py`; a truncated answer earns 0 |
| Round | 4 hard problems and 4 companions sampled; then 4 optimizer steps; step k trains hard group k and companion group k |
| Schedule | `ri/schedule.py` with the run's seed: the 32 training problems are reshuffled every 8 rounds, so each is trained exactly once per block. Puzzles: a seeded shuffle of the pool, 4 per round |
| Sampling seeds | hard: `seed_for(id, "train/s<seed>/r<round>")`; companion in slot i: `seed_for(id, "train/s<seed>/r<round>/c<i>")`, as in `train_grpo.py` |
| Objective | GRPO: advantage = (reward − group mean) / (group std + 1e-6); clipped ratio 0.8–1.2; step 1 of a round on-policy, later steps against the sampling policy; no KL or entropy term |
| Loss scale | per attempt, mean over its tokens; sum over attempts divided by **32** in every run, including runs with one task |
| Optimizer | AdamW, learning rate 2e-6, β1 0.9, β2 0.999, ε 1e-8, weight decay 0; weights and state in 32-bit; forward and backward under 16-bit autocast |
| Clipping | global gradient norm clipped to 1.0 |
| Zero gradient | a step whose gradient is exactly zero is still taken (Adam moves on its momentum) |
| Length | 48 rounds = 192 optimizer steps; `h`, `u`, `usep` (seeds 2 and 3; seed 4 if money allows) continue to round 64 (section 6) |
| Seeds | **2 and 3** (and 4 for the third core seed). Seeds 0 and 1 produced the old logs that suggested the hypotheses; new seeds keep the test independent of them |

**GPU rule.** All runs that are compared with each other use the same GPU type. The separate-state runs need
the most memory, so the default is A100-80GB for every run, with `cpu=8 mem=64G`. The canary decides (section
7). Never mix GPU types inside one hypothesis test.

**Memory is not settled.** The old logs record a trainer peak of 49.7–52.9 GiB on an L40S (FINDINGS F5), above
the 39 GiB the phase-2 notes state. Separate states add two 32-bit moment tensors (about 12.8 GiB) and a second
gradient. If the full-size canary does not fit in 80 GB, in this order: keep the companion state's moments in
pinned CPU memory and stream them through the GPU in chunks, as phase 2 does for the companion first moment
(`ri/grpo.py`, `comp_m`), with `mem=128G`; drop diagnostics in the order of section 8; move every run to H200. An H200 costs about 1.6 times as much per
hour, so the plan no longer fits: apply the cut order of section 10 at once.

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
   to 4 of 64. Sixteen attempts alone cannot resolve this band.
2. **Held-out hard puzzles, 64 problems.** Same procedure and band, different generator seeds, no problem text
   shared with the training pool.
3. **Held-out easy puzzles, 64 problems.** Generator settings and band of the main study's pool (5–11 correct of
   16), different seeds, no problem text shared with `companion_unrelated.json`.
4. **Likelihood probes**, fixed for the whole study:
   - hard math, training and held-out: the first 2 stored `correct_solutions` of each of the 32 problems;
   - hard puzzles: 32 training-pool problems (11, 11 and 10 of the three types, lowest IDs first), the first 2
     correct answers of each from the screening samples;
   - easy puzzles: the stored pool has no answer texts. The canary (section 7) samples all 64 easy
     training puzzles 16 times; take 11, 11 and 10 problems by sorted ID that have at least 2 correct answers,
     and their first 2 correct answers.

**If the three puzzle types cannot fill a hard pool**, you may use other generators or datasets, or write
problems yourself. Conditions: an exact automatic grader; correct answers under about 300 tokens, so that the
companion's gradients stay large; the same two-stage screening and band; nothing related to the hard math
problems. Read 12 wrong and 12 correct base answers per new task by hand before use, to confirm the grader.
Record source and counts.

## 6. The runs

Run name and experiment ID: `s01-<arm>-s<seed>`. Every run trains from the base weights; no saved model is
loaded. The one exception is the extension to round 64 below.

**Extension to round 64 (owner, 2026-11-22).** `h`, `u` and `usep`, seeds 2 and 3, continue from their kept
round-48 checkpoint to round 64 as soon as each finishes round 48, without waiting to see the gap; seed 4 too if
money allows. Every setting, the evaluation schedule (plus rounds 56 and 64) and all logging stay unchanged. The
extension continues the same run on the Volume (experiment ID `s01-<arm>-s<seed>-x64`). "Joint" means hard math plus a puzzle pool under section 4.

| Arm | Seeds | What differs from section 4 | Tests |
|---|---|---|---|
| `h` | 2, 3, 4 | hard math only: 4 hard groups per round, one per step | reference |
| `u` | 2, 3, 4 | joint with easy puzzles; nothing else | reference, H1 |
| `usep` | 2, 3, 4 | joint with easy puzzles; **separate optimizer states** | H3 |
| `hyoked` | 2, 3 | hard math only; learning rate of round r multiplied by μ_r | H2 |
| `uh` | 2, 3 | joint with the hard-puzzle training pool; nothing else | H5 |
| `uhsep` | 2, 3 | joint with the hard-puzzle training pool; separate optimizer states | H5 |
| `peasy` | 2 | easy puzzles only: 4 puzzle groups per round; the same puzzles, slots and sampling seeds as `u` seed 2 | reference for H3 |
| `phard` | 2 | hard puzzles only; the same puzzles, slots and sampling seeds as `uh` seed 2 | reference for H5 |
| `ub2` | 2 | joint with easy puzzles; β2 = 0.95 | H4 |
| `hb2` | 2 | hard math only; β2 = 0.95 | control for H4 |
| `hevent` | 2 | hard math only; **skip on zero gradient** | H6 |
| `unoclip` | 2 | joint with easy puzzles; no gradient-norm clipping; **12 rounds** | H7 |
| `ualt` | 2 | joint with easy puzzles; **one group per step**; **12 rounds** | H7 |

That is 20 runs of 48 rounds and 2 runs of 12 rounds.

**Separate optimizer states (`usep`, `uhsep`).** Keep two Adam states, each with its own first and second
moments in 32-bit, the same β1, β2 and ε, and one shared step counter for the bias correction. At every step:
1. compute the hard gradient g_h and the companion gradient g_c (zero if the task has no mixed group);
2. clip each on its own to norm 1.0;
3. update state h with clipped g_h and state c with clipped g_c, zeros included;
4. apply θ ← θ − lr·( m̂_h/(√v̂_h + ε) + m̂_c/(√v̂_c + ε) ).

Required unit test before any such run: on the CPU test model and a recorded gradient stream, the hard part of
this update equals the update of a hard-only run on the same hard gradients, to within 1e-6 relative error at
every step.

**Learning-rate multiplier (`hyoked`).** Needs `h` and `u` of the same seed to be finished. For round r, a_r is
the sum over the 4 steps of the hard update norm in `u`, and b_r the sum over the 4 steps of the update norm in
`h`. μ_r = (a_{r−2} + … + a_{r+2}) / (b_{r−2} + … + b_{r+2}), with the window cut at rounds 1 and 48, limited to
[0.05, 1.5]. All 4 steps of round r use learning rate 2e-6·μ_r. Write the 48 values to the Volume and to
`artifacts/results/` before the run starts. Everything else as `h`, including the seed. After the run, apply the
validity check of H2. If it fails, the multiplier was wrong because `hyoked` received fewer gradients than `h`:
multiply each block's μ by U_hard(`u`)/U_hard(`hyoked`) of that block and rerun once, as `s01-hyoked2-s<seed>`.
A rerun is paid for by dropping `hevent` first, then by the cut order of section 10.

**Skip on zero gradient (`hevent`).** If no hard group of a step is mixed, do not call the optimizer: weights,
moments and step counter stay unchanged. Log the number of skipped steps per round.

**One group per step (`ualt`).** 8 steps per round in the order hard 1, companion 1, hard 2, companion 2, …;
each step trains one group; one shared Adam state; global clip 1.0 per step; learning rate 1e-6, so that the
round's total step budget equals that of `u`. Step 1 on-policy, later steps against the sampling policy. The
step count doubles, so Adam's averaging windows cover half as many rounds; state this beside its result.

`unoclip` and `ualt` have no evaluations and keep no weights. Their R uses `h` seed 2, rounds 1–8 and 9–12.

## 7. Order of work

1. **Port the code** to `src/` with its tests. The laptop has no PyTorch: run the unit tests and the
   fake-sampler test (`scripts/test_grpo_cpu.py`) as a `gpu=none` experiment on the study's image, not on the
   laptop. Every new option has a test; the separate-state equivalence test passes. Remove three phase-2
   behaviours that do not fit Modal: the shared checkpoint lock file, the free-disk check before a checkpoint,
   and the deletion of the checkpoint at the end of a run. Add pass@2 to the metrics.
2. **Image.** Add a new image name in `envs/images.py` with the `grpo` pins plus `wandb==0.31.0`; do not edit
   `grpo`. Save its `pip freeze` under `envs/`. Every run, the base evaluation and the pool screening use it.
3. **Canary** (`s01-canary`), at **full size**, on the chosen GPU. It first samples the 64 easy training
   puzzles 16 times and builds the easy-puzzle probes of section 5 (these are final, and the base evaluation
   reuses them). The hard-puzzle probes do not exist yet: the canary uses the easy probes twice in their place,
   which costs the same. Then: 3 joint rounds with 16 attempts and the 8,192-token limit, all probes and both
   directions at full size, the weight-sync check between trainer and
   sampler, a checkpoint, a resume in a second process, W&B logging, and one evaluation of each cost class
   (hard held-out at 8 attempts; MATH-500 at 4; the 64 easy training puzzles at 8). Then the same with separate
   states. Record seconds and dollars per round and per evaluation, and peak GPU memory, in
   `harness/modal/CARD.md`. Recompute the budget table of section 10, write it to `DECISIONS.md`, and only then
   submit anything else.
4. **Analysis of the old logs** (section 8, "old runs"). No GPU; runs beside steps 1–3.
5. **Pools** of section 5 and the **base evaluation** `s01-base-eval` (round 0): every evaluation set of
   section 8 and the 32 hard training problems on the base model, hard math at 16 attempts. One run serves
   all arms.
6. **Core:** `h`, `u`, `usep`, seeds 2 and 3. Start them by the end of 2026-11-24. If the hard-puzzle sets are
   not ready then, start all six without the hard-puzzle evaluation and probes, and say so in the report.
7. **Second wave**, as soon as their inputs exist: `hyoked` (after `h` and `u` of the same seed), `uh`, `uhsep`,
   `peasy`, `phard`, `ub2`, `hb2`, `hevent`, `unoclip`, `ualt`; then seed 4 of `h`, `u`, `usep`.
8. **Open-ended follow-up, 2026-11-26 and 2026-11-27.** The planned runs should be finished by the end of
   2026-11-25. The owner has left these two days for you to pursue what the results call for: the run that
   explains a surprise, a sharper test of a hypothesis that came out undecided, or a deeper look at the
   mechanism. Choose by what would teach the most about how the optimizer couples the two tasks, write the
   prediction in `FAMILIES.md` before each run, and stay inside the budget (section 10 lists the first uses
   of leftover money; you may put a better idea ahead of them and record why).
9. **Audit, report, handover** (section 9). All results by the end of 2026-11-27. Write the report as results
   arrive, so that 2026-11-28 is for the audit, the final figures and the handover.

Rules for submitting:
- Read the first real metrics line of the first run of each arm before you release its other seeds.
- Every training recipe has `secrets=wandb`, `attempts=8` (a preemption counts as an attempt) and `time=` set to
  1.3 times the canary's measured need.
- The budget guard counts every active run at its full `time=`. Submit in waves of at most 6 runs and harvest
  finished runs before the next wave, or the guard refuses runs that would fit.
- A run that Modal interrupts resumes from its last checkpoint. After every resume, check that `rounds.jsonl`
  holds each round exactly once.

## 8. What every run measures

`rounds.jsonl` on the Volume is the record of truth. Every scalar below is also logged to W&B.

**Every optimizer step**
- Per task: gradient norm before clipping; clip coefficient; squared norm as it enters the optimizer; whether it
  arrived; surrogate loss; number of attempts with a non-zero advantage; fraction of tokens with a clipped
  ratio; largest ratio.
- Hard share: cumulative and β2-weighted (section 3), overall and per layer.
- Update: norm of the total, of the hard part and of the companion part; the total as a fraction of
  lr·√(number of weights); per-layer norm of each part. In separate-state runs, each state's own values.
- Adam state: norm of the first moment; mean of √(bias-corrected second moment); per state where there are two.
- Cosine between the two tasks' gradients, raw and after Adam's rescaling.
- Projection of each task's update on the hard direction and, in joint runs, on the puzzle direction.
- Per layer: squared gradient norm of each task.

**Every round**
- Per task: success (correct of 64), number of mixed groups, number of groups with exactly one correct attempt.
- Per group: problem ID, correct count, mean tokens, mean tokens of correct and of wrong attempts, truncated
  count, attempts without a boxed answer, mean token entropy.
- Likelihood probes (section 5): mean log-likelihood per problem for hard training, hard held-out, easy puzzles
  and hard puzzles, in **every** run, whatever it trains. No sampling is needed. This shows what each run does
  to the task it does not train.
- Predicted change of the hard-training likelihood (sum of the projections of the round's updates) against the
  realised change.
- Weights: distance from the base weights; movement in this round; fraction of weights whose 16-bit sampling
  copy changed.
- Every sampled answer with its grade, to a compressed file per round on the Volume (not to W&B).
- Time per stage, peak GPU memory, learning-rate multiplier (`hyoked`), skipped steps (`hevent`).

**Directions.** Recompute the hard direction before rounds 1, 9, 17, 25, 33 and 41 in every run, including
`peasy` and `phard` (there it measures what puzzle-only updates do to hard math). Recompute the puzzle direction
at the same rounds in joint runs.

**Evaluations** (sampling seed `seed_for(id, "eval")` per problem, the same in every run):

| Set | Size | Attempts | When | In which runs |
|---|---|---|---|---|
| hard math, held-out | 32 | 8 | after rounds 8, 16, 24, 32, 40, 48 (and 56, 64 in runs extended to 64) | every 48-round run that trains hard math; in `peasy` and `phard` after round 48 only |
| easy puzzles, held-out | 64 | 8 | after rounds 8, 16, …, 48 (and 56, 64) | every 48-round run |
| hard puzzles, held-out | 64 | 8 | after rounds 8, 16, …, 48 (and 56, 64) | every 48-round run |
| MATH-500 check | 100 | 4 | after rounds 24 and 48 | every 48-round run |
| base model (`s01-base-eval`) | the four sets and hard training | 16 for hard math, 8 for puzzles, 4 for MATH-500 | round 0 | once |

Per set and round: pass@1, pass@k for k = 2, 4, 8, mean tokens, truncation rate, success within 1k, 2k, 4k and
8k tokens, and the per-problem counts. Hard training problems need no evaluation: each block visits all 32 once
with 16 attempts, which gives per-problem curves per block.

Rules for evaluations:
- The held-out sets never guide a choice. Choices use training-round metrics.
- Write the round's checkpoint before an evaluation starts. An interrupted evaluation is redone in full.
- Two evaluations of the same weights differed by up to 4 points of pass@1 in phase 1, because the sampler is
  not bit-reproducible. Treat a difference under 4 points at a single evaluation as noise.

**If GPU memory forces a choice**, drop diagnostics in this order, for every run of the comparison: puzzle
direction; per-layer update norms; per-layer gradient norms; Adam-rescaled cosines. Never drop the update
split, the gradient norms, the hard share or the likelihood probes.

**Reporting the metrics**
- Report every number per seed. With two or three seeds, never report a pooled test or a p-value.
- **Decisive:** the block quantities R and S of section 2.
- **Supporting:** hard training success in rounds 33–48 (1,024 attempts per run) and, where a run reaches round 64,
  in rounds 49–64 (owner, 2026-11-22), and for the whole run; gain in
  hard-training likelihood from round 0 to 48; hard held-out pass@1 per evaluation and hard held-out likelihood
  per round.
- **Puzzle metrics:** puzzle training success in rounds 33–48, and held-out pass@1 after round 48.

**Old runs.** From `data/runs/` of the main study, the Hard, Unrelated and Related runs only, rounds 1–48 and
1–128: (a) R and S per block for Unrelated seed 1, the only seed with an update split (F3, F4); (b) hard share
from gradient norms, both seeds; (c) summed projection of companion updates on the hard direction, Related
against Unrelated; (d) hard answer length, truncation and format in Unrelated against Hard. Label (a)
exploratory.

## 9. Records, checkpoints, W&B, deliverables

**Each run writes** to `$MX_RESULTS`: `run.json` (full configuration, commit, recipe hash, dataset hashes, GPU,
package versions), `rounds.jsonl`, `eval_r<NNN>.json`. The harvest cap of this study is 20 MB per experiment
(`study.toml`). Keep per-layer series to one value per round in `rounds.jsonl`; the per-step per-layer values
go to a compressed file on the Volume. Large files stay under `/data/<study ID>/runs/<run>/`.

**Checkpoints.** A resumable checkpoint (weights, optimizer states, round, random state) after every 8th round,
including round 48, newest only, written to a temporary name and renamed. After round 48: keep the 16-bit
weights of every 48-round run as `weights_r048.safetensors`; keep the full checkpoint only for `h`, `u` and
`usep` (all seeds); delete every other full checkpoint. Delete the kept ones after the final report is pushed,
and record it.

**W&B (Weights & Biases).** Entity `RL-experiments`, project `qis-optimizer-interference`; run ID and name =
`<experiment ID>-<run key>`, where the run key is the last path component of `$MX_RUNDIR` (so a `--fresh`
rerun is a new W&B run); group = arm;
tags = study ID, seed, GPU type; config = `run.json`. Start with `resume="allow"`. Log per-step metrics against
the optimizer step and per-round metrics against the round, with `define_metric`, never against W&B's own
counter. After a restart, rounds since the last checkpoint are logged again; the export below keeps the last
row per step. Log online through the Modal Secret `wandb` (`WANDB_API_KEY`), which exists and works (run
`s01-verify-wandb`). If W&B is unreachable, set `WANDB_MODE=offline`, write to `/data/<study ID>/wandb/`,
continue, and sync later: W&B never blocks a run. Log metrics and configuration only, never sampled answers.

**Local copy of W&B.** After every `mx harvest`, and at least once per working session, bring the W&B data to
the laptop: for every run of the project, `history.csv` (all logged scalars, last row per step), `summary.json`
and `config.json` under `artifacts/wandb/<run>/`. The laptop has no W&B key: do the export in a small CPU
experiment with `secrets=wandb` that writes compressed files to `$MX_RESULTS`, at most 6 runs per experiment,
then harvest and unpack them into place. Write the export script once (`reports/build/wandb_pull.py`). Commit
and push the result. If W&B and `rounds.jsonl` disagree, `rounds.jsonl` wins; record the disagreement.

**Deliverables**
- `reports/report.md`: the account; for each of H1–H7 the verdict (supported, refuted or undecided) with its
  update-size and success evidence per seed; the north-star result for easy and for hard puzzles; the competing
  explanations; a ranked list of optimizer choices for GRPO (separate second moments, β2, stepping on zero
  gradient, loss averaging, clipping), each marked tested or predicted only; limits. Every claim is labelled
  exploratory or confirmed, with its number of training seeds.
  Two further sections (owner, 2026-11-23 10:07 EST; project-instructions §13): **"The quantitative law"** — the
  law hard step (joint) ≈ hard step (alone) × √(hard share), defined, derived from Adam's update with its
  assumptions, a worked example, tested per run, seed and block against every run with an update split (old Related
  runs, easy- and hard-puzzle runs) in one table and one R-against-S figure, how well it holds (R/S range, fraction
  within 2×, correlation, offset; with and without step 1), what it does not claim (step size, not learning), who pays
  and why, limits, each claim labelled; and **"Related work"** — each listed paper read in full text (or marked
  unread and not cited), 3–5 sentences each, a comparison table, and "What is and is not new here".
- Figures, built by scripts in `reports/build/` from harvested files only: success per task and arm (the
  objective J), and per problem per block; likelihood per arm, training and held-out; held-out pass@1 per
  evaluation for all four sets; gradient norm of each task before and after clipping; hard share; R against S
  per block; update projections; answer length and truncation; weight distance.
- `reports/handover.md`; `artifacts/audits/<date>.md` before the report.
- A complete negative result is acceptable. A mechanism claim without the run that tests it is not.

## 10. Budget

Estimates use the old logs: about 3.0 minutes per training round (F5), a 256-attempt hard evaluation of about
7 minutes, and $3.39 per hour for an A100-80GB with 8 cores and 64 GiB. That gives about $11 per 48-round run.
Step 3 of section 7 replaces these numbers. `mx submit` enforces the total, $280 since 2026-11-23 (owner).

| Item | Runs | Estimate |
|---|---|---|
| Tests, canary, base evaluation, pool screening, W&B exports | – | $15 |
| `h`, `u`, `usep`, seeds 2 and 3 | 6 | $67 |
| `hyoked`, seeds 2 and 3 | 2 | $20 |
| `uh`, `uhsep`, seeds 2 and 3 | 4 | $45 |
| `peasy`, `phard` | 2 | $10 |
| `ub2`, `hb2`, `hevent` | 3 | $32 |
| `unoclip`, `ualt` (12 rounds) | 2 | $5 |
| `h`, `u`, `usep`, seed 4 | 3 | $34 |
| **Total** | 22 | **$228** |

The margin is $22. It does not cover the two possible `hyoked` reruns (about $10 each) together with failed
runs: a rerun displaces `hevent` first.

Storage on the Volumes is billed too (about $0.09 per GB per month); include it in the recomputed table.

**If the recomputed plan does not fit in $250, cut in this order** until it does, and record each cut:
MATH-500 evaluations; `ualt`; `unoclip`; `hevent`; `ub2` and `hb2` together; seed 3 of `hyoked`; seed 4 of the
core; seed 3 of `uh` and `uhsep`. Never cut seeds 2 and 3 of `h`, `u` and `usep`, their evaluations, or the
logging of section 8. **The extension of `h`, `u`, `usep` seeds 2 and 3 to round 64 (owner, 2026-11-22) is
funded first**, by cutting in this order: MATH-500 evaluations, `hevent`, then the cut order above; seed 4 is
extended if money allows. **If money is left**, spend it in this order: extend `h`, `u` and `usep` from round 48 to
64 from their kept checkpoints (the old runs show a wider gap there); then `usep` with the related companions
of the main study.

## 11. Out of scope

- Arnav's work: the search over eight companion datasets, and the memory-free fix (rescale each task's gradient
  to equal average size, one shared Adam state). His credits are separate.
- More than two task sets; other model sizes; any change to the reward or to the loss averaging.
- "8 hard + 4 companions" from the team's task list: it changes signal and data together.

## Writing standard

The owner's full text is in `harness/agent.md`, "Writing standard". It applies to every record of this study.
