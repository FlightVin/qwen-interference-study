# PROJECT — study `Nov-22-2026-01-vineeth-modal-optimizer-interference`

Purpose: the mandate of this study, in operational form. The owner's text is in `project-instructions.md`
(received 2026-11-21). Where the two differ, that file wins. Short name: **s01**. Owner: Vineeth.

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

## 2. Operational definitions

| Term | Meaning |
|---|---|
| hard task | the 32 training and 32 held-out Omni-MATH problems of the main study; the base model solves each 2–4 times in 128 attempts |
| companion | the second task trained with the hard task. **Easy puzzles:** the 64 Reasoning Gym word puzzles of the main study (base success 30–70%). **Hard puzzles:** the same three puzzle types at harder settings, screened in this study to 2–10% base success |
| group | the 16 attempts at one problem in one round. A **mixed** group has at least one correct and one wrong attempt. Only a mixed group gives a GRPO gradient |
| round | sample 16 attempts for 4 hard problems (and 4 companions), then 4 optimizer steps; step k trains hard group k and companion group k. Loss, clipping and learning rate as in the main study (`previous-phases/qwen-interference-study-phase-2/ri/grpo.py`) |
| arrival rate f | the fraction of optimizer steps in which a task has a non-zero gradient |
| squared-gradient share | for one task, its time-averaged squared gradient norm divided by the sum over both tasks, measured after clipping |
| **H** | Hard only |
| **U** | hard + easy puzzles, one shared AdamW state (the main study's +Unrelated) |
| **U-sep** | as U, but each task has its own Adam first and second moments and its own clip; the update is the sum of the two Adam steps. Both states step every optimizer step, zeros included |
| **H-yoked** | Hard only, with the learning rate of each round multiplied by the measured ratio (hard update norm in U) / (update norm in H) of the same seed and round |
| **U-β2** | as U, with β2 = 0.95 in place of 0.999 |
| **H-event** | Hard only; a step whose gradient is exactly zero is skipped and leaves the optimizer state unchanged |
| **Uh**, **Uh-sep** | hard + hard puzzles, shared and separate optimizer states |
| hard progress | primary: mean hard training success over rounds 1–48 (64 attempts per round). Secondary: gain in mean log-likelihood of the stored correct hard solutions (logged every round). Mechanism: norm of the hard part of the applied update, per step |

## 3. The account under test, and what would refute it

Adam divides each weight's update by the running average size of that weight's gradients. In a joint run this
average covers both tasks. The account makes these claims.

| # | Claim | Prediction | Refuted if |
|---|---|---|---|
| H1 | **Shared divisor.** The hard task's step in U equals its solo step times the square root of its squared-gradient share | In the finished main-study logs and in U here, (hard update norm in U) / (update norm in H) follows √(hard share), about 0.2–0.4 early | the ratio does not follow the share |
| H2 | **Sufficiency.** The slowdown is this step-size cut and nothing else | H-yoked reproduces the hard curve of U with no companion present | H-yoked learns clearly faster than U: the companion harms through another channel |
| H3 | **Fix.** Separate optimizer states remove the slowdown | U-sep recovers at least 80% of the gap between U and H on the primary metric, in both seeds; puzzle success at round 48 within 5 points of puzzles trained alone | U-sep stays near U |
| H4 | **Memory.** With β2 = 0.999 and under 200 steps, the divisor is close to a whole-run average, so early puzzle gradients tax the hard task after the puzzles are solved | U-β2 lags like U early and recovers faster once puzzle success passes about 90% | U-β2 tracks U throughout |
| H5 | **A companion that never saturates suppresses for the whole run**, and the task with the smaller gradients carries the cost | Uh: hard math stays suppressed through round 48 while the hard puzzles learn near their solo speed. Uh-sep: hard math matches H | hard math in Uh recovers as in U |
| H6 | **Alone, Adam boosts a starved task.** With arrival rate f, solo progress falls as √f, not f. Skipping zero-gradient steps removes the boost | H-event learns more slowly than H in the first 32 rounds | H-event matches or beats H |
| H7 | Clipping and step sharing are not the cause | 12-round checks: U without clipping, and U with one dataset per step at a halved learning rate, show the same hard update norm as U (within 20%) | either check restores the solo hard update norm |

Competing explanations to keep apart:
- **Behavioural coupling.** Puzzle training makes hard answers shorter (or changes format), which lowers hard
  success through behaviour, not step size. Check hard answer length and truncation in every arm. Phase 1 saw
  this with a brevity task.
- **Direct effect of the companion's update** on the hard objective. The projection of each task's update on the
  hard-solution direction is logged; report its sum per arm.
- **Seed variation.** The main study's two seeds reached 10% hard success at rounds 48 and 75 in +Unrelated.

Basis of the predictions: an arithmetic simulation of Adam on two tasks with perpendicular gradients
(`artifacts/sim/adam_share.py`, output in `artifacts/sim/output.txt`, FINDINGS F1). It is idealised: fixed arrival
rates, random dense directions, no language model. Hard progress relative to Hard only: shared Adam 0.25; no
clipping 0.17; one dataset per step at a matched step budget 0.26; separate states 1.00; companion that stays
hard 0.39; β2 = 0.95 recovers to 0.77 after the companion goes quiet, against 0.45.

## 4. Success criteria

The study is done when each item has an answer with its evidence, whatever the sign.
- H1 checked on the six finished main-study runs (no new compute) and on the U runs here.
- H2, H3 tested with two seeds each; H4–H7 with at least one seed each.
- A statement, with numbers, of whether the north star is met for easy puzzles and for hard puzzles.
- A ranked list of optimizer choices for GRPO, each marked tested / predicted only.
- Every claim labelled exploratory or confirmed, with the number of training seeds behind it.

A complete negative result is acceptable. A mechanism claim without the run that tests it is not.

## 5. Constraints

- **Budget: $250 of Modal credits in total** (`study.toml`; `mx submit` enforces it). Planned runs: $152. The
  remaining $98 covers porting, canaries, failed runs and one extension. Arnav's runs do not draw on these
  credits (amendment A1).
- **Deadline: 2026-11-28** (one week). Results by day 5; writing on days 6–7.
- **Seeds:** 0 and 1, with the main study's schedule so that every arm sees the same hard problems in the same
  rounds. A claim that rests on one seed is exploratory and says so.
- **Data rules:** the 32 held-out hard problems are evaluated once, at round 48, and only in H, U and U-sep.
  They never guide a choice. Choices use training-round metrics.
- **Horizon:** 48 rounds per run. Hard only passed 10% hard success near round 35 in the main study.
- **Out of scope (Arnav):** the search over eight companion datasets, and the memory-free fix (rescale each
  task's gradient to equal average size, shared Adam). His runs should log both tasks' squared gradient norms per
  step, so that his sweep also tests H1.

## 6. How a run executes

- **Code.** Port `previous-phases/qwen-interference-study-phase-2/ri/` and `scripts/train_grpo.py` into `src/`,
  with the CPU test (`scripts/test_grpo_cpu.py`, fake sampler). Add options for: separate optimizer states,
  β2, skip-on-zero-gradient, a per-round learning-rate multiplier read from a file, no clipping, one dataset per
  step, and a companion pool path.
- **Required unit test.** On the fake model and a fixed gradient stream, the hard part of the U-sep update equals
  the H update to within 1e-6. Without this test no U-sep run is submitted.
- **Image:** `grpo` (`envs/images.py`). **GPU:** L40S for H, U, U-β2, H-event; A100-80GB for the separate-state
  runs (two extra moment tensors of 6.8 GB each).
- **Data** on the `/data` Volume: the phase-2 files `data/final/*.json` (from Arnav, on Babel), with their
  SHA-256 in FINDINGS. The model `Qwen/Qwen3-1.7B` at the pinned revision of `ri/config.py`, cached on `/hf`.
- **Inputs needed from Arnav:** those dataset files, and `rounds.jsonl` and `run.json` of the six main-study
  runs for the H1 check.
- **Canary first:** `train_grpo.py --smoke` on Modal (3 rounds, weight-sync check, checkpoint, resume). Record
  seconds and dollars per round in `harness/modal/CARD.md` before any other run.
- **Checkpoints** every 8 rounds to `/data/<study>/runs/<run>/`, newest only, deleted when the run completes.
- **No evaluation during a run.** One evaluation at round 48 where section 5 allows it.

## 7. What a finished experiment must emit

To `$MX_RESULTS`, as in the main study: `run.json`, `rounds.jsonl` (per round: hard and companion success,
mixed-group counts, answer length and truncation, likelihood of stored correct solutions; per step: squared
gradient norm of each task before and after clipping, clip coefficient, norm of each task's part of the applied
update, its projection on the hard-solution direction), and `eval_r048.json` where evaluated.

## 8. Planned runs

Costs are estimates from Babel timings (3.3–8 minutes per round); the canary replaces them with measurements.

| Order | Run | Seeds | Tests | Est. cost |
|---|---|---|---|---|
| 0 | Analysis of the six finished runs (laptop) | – | H1, competing explanations | $0 |
| 1 | H | 0, 1 | reference | $18 |
| 1 | U | 0, 1 | reference, H1 | $26 |
| 1 | U-sep | 0, 1 | H3 | $28 |
| 2 | H-yoked (needs H and U of the same seed) | 0, 1 | H2 | $18 |
| 2 | Hard puzzles: screen the pool, then Uh and Uh-sep | 0 | H5 | $27 |
| 2 | Puzzles alone, easy and hard | 0 | companion references for H3, H5 | $5 |
| 3 | U-β2 | 0 | H4 | $13 |
| 3 | H-event | 0 | H6 | $9 |
| 3 | 12-round checks: no clipping; one dataset per step at half the learning rate | 0 | H7 | $8 |
| | | | **Total** | **$152** |

Decision rules:
- **U-sep matches H** (H3 holds): the shared divisor is the cause and separate states are the fix. Spend the
  extension on a second seed for Uh and Uh-sep.
- **U-sep still lags H:** a coupling outside the optimizer remains. Read the answer-length and update-projection
  logs first, then spend the extension on the arm that isolates it.
- **H-yoked learns faster than U** (H2 fails): the companion costs more than a step-size cut. Report the size of
  the remainder.
- Not planned, and why: "8 hard + 4 companions" changes signal and data together at 1.5 times the cost. It runs
  only if the owner asks.

## 9. Required deliverables

- `reports/report.md`: the account, each hypothesis with its verdict and evidence, the north-star result, the
  ranked optimizer choices, limits. Figures: hard success and likelihood per arm; hard update norm against the
  predicted √(share); puzzle success per arm.
- `reports/handover.md`: how to continue, including what a multi-domain study should test first.
- `artifacts/audits/<date>.md` before the report.

## Writing standard

The owner's full text is in `harness/agent.md`, "Writing standard". It applies to every record.
Put the main point first. Use familiar words, short direct sentences, the active voice, and one term for one
thing. Keep technical rigor and nuance. Remove jargon, repetition and vague claims.

## Amendments

## Amendment A1 (owner, 2026-11-22) — the budget is this study's alone
"No, arnav does not draw from the same 250 USD." The $250 budget covers only this study's runs.
