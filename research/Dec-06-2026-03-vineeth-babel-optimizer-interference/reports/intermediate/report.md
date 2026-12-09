---
title: "Do hard puzzles slow GRPO math learning? Intermediate Phase A report"
subtitle: "Qwen3-1.7B, thinking off, four optimizers. DRAFT 1, data of 9 December 2026, 20:28 UTC"
date: "Draft of 9 December 2026"
---

# 1. Summary

We train a small language model on hard math with GRPO, a reinforcement-learning method. We ask one question: when we add hard, unrelated puzzles to the same training, does math learning become slower? We test this for Adam, SOAP and Muon. SGD with momentum was also in the plan, but the owner removed it from scope on 9 December. We report its data as exploratory only.

This is an intermediate report. Training continues to 128 rounds for every run. Many runs are not yet at the common horizon of 96 rounds. All numbers here come from the data export of 9 December, 20:28 UTC. The final data cutoff for this intermediate report is 11 December, approximately 06:00 UTC. Numbers will change at that cutoff.

The main results so far:

- **Held-out math does not get worse when we add puzzles.** For all three optimizers, runs with puzzles reach the same or higher held-out math pass@1 as math-only runs at matched evaluation rounds. We have only one or two seeds per condition, so this is a direction, not a firm result.
- **Math success during training shows a small lag with puzzles for Adam and SOAP, and a gain for Muon.** The paired effect on per-round math success is between −0.7 and −3.5 points for Adam and SOAP, depending on seed and horizon. Most intervals include zero. For Muon the effect is +3.8 points (seed mean, rounds 1–64), with an interval above zero.
- **Puzzles are learned, and the skill transfers to new puzzles.** With puzzles in training, held-out puzzle pass@1 rises from 3.2% to between 24% and 52%. Math-only training does not teach puzzles.
- **With a shared optimizer state, puzzles make the math update smaller.** For Adam, the math part of the update is about 0.35–0.41 of its size in math-only training. This is close to the square root of the math share of Adam's second moment (0.32–0.37), as we predicted before training. Separate optimizer states restore the math update to about its math-only size. In spite of this, math learning slows only a little.
- **Adam and SOAP learn math; Muon does not.** At the latest evaluation, Adam and SOAP reach 8–15% held-out math pass@1 from a 4.1% start. Muon trained on math only falls to 1.3–1.6%. We chose each learning rate by a pre-registered rule, not by reward. Section 7 gives the limits of this comparison.
- **Answers become longer during training.** By round 128, about 21% of held-out math answers from Adam and SOAP reach the 8,192-token limit and score zero. We show the truncated share next to every pass@1 value.

# 2. Question and design

## 2.1 The question

The study has a pre-registered main hypothesis. For Adam, training on math together with puzzles learns math more slowly than training on math alone. Other hypotheses ask why. A slowdown can come from gradient conflict between the tasks, from gradient clipping, from a shared optimizer state, or from sparse reward. This report covers Phase A of four phases: Qwen3-1.7B with thinking off.

## 2.2 Conditions

Each run uses one of three conditions:

- **H (math only).** Each update uses only math answers.
- **HR (math and puzzles, shared state).** Each update adds the math gradient and the puzzle gradient. One optimizer state serves both tasks. One gradient clip applies to the sum.
- **HRsep (math and puzzles, separate states).** The two tasks share the network but have separate optimizer states. Each task gradient is clipped on its own. The two updates are then added. The owner added this condition on 7 December.

We compare the conditions in pairs with the same optimizer and seed:

- **interference** = HR minus H;
- **intervention** = HRsep minus HR;
- **residual interference** = HRsep minus H.

A negative interference means slower math with puzzles.

## 2.3 Model, data and training

- The model is Qwen3-1.7B with thinking off. All runs start from the same pinned weights.
- Math items come from Omni-MATH and AIME. Puzzles come from Reasoning Gym (word sorting, letter jumble, spelled-backward words, Caesar cipher and older hard puzzles).
- We selected only hard items. An item is eligible when the base model solves it in at most 5 of 64 draws. Each task has 64 training items and 64 held-out items.
- One round samples 8 math items with 16 answers each (128 math answers). In mixed conditions, it also samples 8 puzzle items with 16 answers each. Four updates follow.
- Every 8 rounds, each training item is seen once. A run has 128 rounds, which is 512 updates.
- Decoding uses temperature 1.0, top-p 1.0, and a limit of 8,192 new tokens. An answer that reaches the limit is "truncated" and scores zero.
- Precision follows a fixed policy. Weights, gradients, optimizer states and updates are fp32. The forward and backward passes use bf16 autocast.
- Within a phase and seed, the math items, their order and their sampling seeds are the same in every condition and for every optimizer. All runs use the same GPU type (L40S), because sampling depends on GPU kernels.

## 2.4 Optimizers and learning rates

All optimizers use weight decay 0, a constant learning rate, and a global gradient clip of 1.0 before the optimizer step.

| Optimizer | Settings | Learning rate |
|---|---|---|
| Adam | betas (0.9, 0.999), eps 1e-8 | 2e-6 (reference) |
| SOAP | betas (0.9, 0.999), shampoo beta 0.95, basis refresh every 10 steps | 4e-6 |
| Muon | momentum 0.95, Nesterov, 5 Newton–Schulz steps, RMS-matched scale; AdamW for embedding, output head and 1-D tensors | 1.2e-5 |
| SGD (exploratory) | momentum 0.9 | 2.5e-3 |

We did not choose the learning rates by reward. Before the main runs, we ran short pilots on training items only. For each optimizer we picked the stable rate whose policy drift is closest to the drift of Adam at 2e-6. Policy drift is the change of the model's log-probabilities on a fixed probe set. The goal was to compare the optimizers at a matched amount of policy movement, not at their best tuned reward.

Two limits apply:

- **SOAP runs below matched drift.** At 4e-6, SOAP moves the probe about 7 times less than the Adam reference. The next grid point, 1.2e-5, was unstable. The pre-registered grid did not allow a point between them. Thus the SOAP comparison across optimizers is not at matched movement. The within-SOAP contrast (H against HR) is the primary SOAP result.
- **Muon runs at the largest stable grid point.** At 1.2e-5, Muon matches the reference drift. The next point, 3.6e-5, was unstable: puzzle success fell to near zero and answers grew longer.

## 2.5 Evaluation

- **Training success.** For each round, this is the fraction of correct answers among the 128 math answers sampled at the start of the round, before that round's updates. It is the pre-registered primary outcome. The same measure exists for puzzles in mixed conditions.
- **Held-out pass@1.** After rounds 16, 32, 48, ..., 128, we sample 16 answers for each of 64 held-out math items and 64 held-out puzzle items. Math-only runs are also evaluated on puzzles, to measure transfer and retention. Before training, the base model scores 4.10% on held-out math (0.20% truncated) and 3.22% on held-out puzzles (0.20% truncated).
- **Common panel.** A fixed set of unscreened items: 64 math and 62 puzzle items, at baseline, round 64 and round 128. The base model scores 13.28% math and 3.73% puzzle on this panel.
- **Paired effect.** The mean over rounds 1..R of (condition minus reference) in per-round math training success, in percentage points. The 95% interval is a moving-block bootstrap over rounds within one run pair. It shows round-to-round noise only. It does not show seed-to-seed variation.

# 3. Data status and common horizon

This draft uses the export of 9 December, 20:28 UTC. The final intermediate cutoff is 11 December, approximately 06:00 UTC.

Some runs were stopped and later resumed from a full fp32 checkpoint, with weights and optimizer state. A resumed run repeats every round after its last checkpoint. We drop those logged rounds and use only rounds up to the checkpoint. The "valid rounds" column below applies this rule.

| Optimizer | Condition | Seed 0: valid rounds (last held-out eval) | Seed 1: valid rounds (last held-out eval) |
|---|---|---|---|
| Adam | H | 63 (48) | 36 (32) |
| Adam | HR | 67 (64) | **128 complete** |
| Adam | HRsep | 127 (112) | 7 (none) |
| SOAP | H | **128 complete** | 80 (80) |
| SOAP | HR | **128 complete** | 48 (48) |
| SOAP | HRsep | 63 (48) | 43 (32) |
| Muon | H | **128 complete** | **128 complete** |
| Muon | HR | 118 (112) | 64 (64) |
| Muon | HRsep | not started | not started |
| SGD (descoped) | H | 111, stopped | not run |
| SGD (descoped) | HR | **128 complete** | 80, stopped |
| SGD (descoped) | HRsep | not run | not run |

Source: build table "coverage". A same-seed replicate of Adam H seed 0 measures divergence from GPU nondeterminism alone. It has not started yet.

The owner set the job order on 9 December: Adam first, then SOAP, then Muon. Under this order, we expect every Adam and SOAP run to reach round 96 by the cutoff. We expect the two Muon HRsep runs to be below round 96 at the cutoff. The final intermediate report will flag every run below round 96.

At this export, the pre-registered paired windows (rounds 1–64 and 1–96) exist only for a few pairs. Where a window is not available, we report the effect over all rounds that both runs share ("common rounds"). We give R, the number of rounds used, every time.

# 4. Adam

## 4.1 Optimization

![Adam: math and puzzle success per training round. Thin lines: per round. Thick lines: 8-round trailing mean.](build/figures/curves_adam.png)

Math training success rises in all Adam runs. Over their common rounds, HR is slightly below H:

| Contrast | Seed 0 | Seed 1 | Seed mean |
|---|---|---|---|
| Interference (HR − H) | −1.66 [−3.55, 0.19], R = 63 | −2.80 [−5.19, 0.20], R = 36 | −1.49 [−2.55, 0.27], R = 36 |
| Intervention (HRsep − HR) | +1.36 [−0.08, 2.22], R = 67 | +1.23, R = 7 | +1.00, R = 7 |
| Residual (HRsep − H) | −0.52 [−1.86, 1.04], R = 63 | −0.11, R = 7 | +0.33, R = 7 |

Values are percentage points with 95% intervals. Source: build table "contrasts", "common max" section. Seed 1 of HRsep has only 7 rounds, so its numbers are not informative yet.

All intervals for interference include zero. The pre-registered stall rule flags no stall for any Adam pair (build table "stalls"). Puzzle training success rises quickly. The mixed runs reach the 20% puzzle threshold in block 3 (rounds 17–24).

TODO: a build table of 16-round block means of training success (math and puzzle) per run. The current tables do not give these levels, so the text does not quote them.

**Mechanism.** We predicted that a shared second moment makes Adam's math update smaller. The data support this.

- With a shared state, the math update is 0.35–0.41 of its math-only size after the first block, and 0.51–0.68 in the first block.
- The square root of the math share of the second moment is 0.32–0.37 in the same blocks. The two track each other closely.
- With separate states, the math update is 0.95–1.07 of its math-only size.

Source: build table "mechanism", math update size per block.

![Math update size in mixed training relative to the paired math-only run. The black crosses show the square root of Adam's math share.](build/figures/norm_ratio.png)

Gradient conflict is not the cause. The cosine between the math and puzzle gradients is near zero: 0.0037 raw and 0.0003 after Adam's pre-step transform. Clipping binds much more often with puzzles: on 79.0% of shared-state steps, against 5.1% in math-only runs.

The math update is two to three times smaller with puzzles, but math success is only 1.5–2.8 points lower. A smaller math step thus costs less than its size suggests. One reason is that clipping and normalisation also limit the math-only run. We have not yet tested this explanation.

## 4.2 Generalization

| Run | Round | Held-out math % (truncated %) | Held-out puzzle % (truncated %) |
|---|---|---|---|
| Baseline | 0 | 4.10 (0.20) | 3.22 (0.20) |
| H, seed 0 | 48 | 9.08 (6.35) | 3.32 (0.59) |
| H, seed 1 | 32 | 8.69 (2.93) | 5.86 (0.29) |
| HR, seed 0 | 48 | 11.13 (8.30) | 41.89 (1.76) |
| HR, seed 0 | 64 | 13.57 (11.04) | 38.38 (4.10) |
| HR, seed 1 | 64 | 8.20 (6.45) | 40.04 (6.93) |
| HR, seed 1 | 128 | 10.35 (21.29) | 51.76 (20.12) |
| HRsep, seed 0 | 64 | 7.52 (5.37) | 41.41 (7.23) |
| HRsep, seed 0 | 112 | 7.81 (15.82) | 41.70 (15.92) |

Source: build table "heldout".

At round 48, held-out math is 9.08% without puzzles (one seed) and 11.13% and 6.93% with puzzles. At round 32, it is 5.57% and 8.69% without puzzles, and 8.11% and 6.25% with puzzles. The seeds differ by up to 4 points, so the conditions overlap.

Puzzles transfer: held-out puzzle pass@1 rises to 38–52% with puzzles. Without puzzles it stays at 3–6%.

On the common panel at round 64, Adam HR scores 24.41% and 20.31% on math, and 24.60% and 20.97% on puzzles. HRsep seed 0 scores 19.43% math and 20.06% puzzle. The baseline is 13.28% math and 3.73% puzzle. At round 128, Adam HR seed 1 scores 23.93% math and 26.61% puzzle. Adam H has no panel result yet.

Held-out math truncation rises with training. For Adam HR seed 1 it goes from 0.49% at round 16 to 21.29% at round 128. From round 112 to round 128, its held-out math falls from 12.21% to 10.35%, while truncation rises from 16.89% to 21.29%. Longer answers can explain this drop. A loss of skill is not needed to explain it.

## 4.3 Cost

| Run | Valid rounds | Generated tokens per round | Seconds per round | Math tokens per answer | Puzzle tokens per answer | GPU-hours (valid) |
|---|---|---|---|---|---|---|
| H, seed 0 | 63 | 314,429 | 229 | 2,456 | — | 4.94 |
| H, seed 1 | 36 | 316,748 | 218 | 2,475 | — | 2.98 |
| HR, seed 0 | 67 | 525,618 | 429 | 3,054 | 1,052 | 11.40 |
| HR, seed 1 | 128 | 564,204 | 498 | 3,183 | 1,225 | 25.92 |
| HRsep, seed 0 | 127 | 579,237 | 488 | 3,218 | 1,307 | 23.01 |

Source: build table "cost". GPU-hours include rounds and held-out evaluation, but not start-up or checkpoint time.

A mixed round costs about twice as much as a math-only round, because it samples twice as many answers. Separate states do not change the time per round much. They need more memory and a larger checkpoint.

# 5. SOAP

## 5.1 Optimization

![SOAP: math and puzzle success per training round.](build/figures/curves_soap.png)

| Contrast | Seed 0 | Seed 1 | Seed mean |
|---|---|---|---|
| Interference (HR − H), rounds 1–64 | −1.76 [−3.27, −0.45] | n/a | n/a |
| Interference (HR − H), rounds 1–96 | −3.46 [−5.21, −1.63] | n/a | n/a |
| Interference (HR − H), common rounds | −3.25 [−5.04, −1.92], R = 128 | +0.05 [−2.02, 1.48], R = 48 | −0.72 [−2.11, 0.16], R = 48 |
| Intervention (HRsep − HR), common rounds | +4.87 [2.79, 6.97], R = 63 | −0.42 [−1.44, 0.38], R = 43 | +1.57 [0.34, 2.58], R = 43 |
| Residual (HRsep − H), common rounds | +3.06 [1.69, 4.92], R = 63 | −0.76 [−2.38, 0.11], R = 43 | +0.57 [−0.39, 1.13], R = 43 |

Source: build table "contrasts".

For SOAP seed 0, math training success is lower with puzzles: by 1.76 points over rounds 1–64 and 3.46 points over rounds 1–96. These intervals exclude zero. Seed 1 shows no effect over its 48 common rounds. The bootstrap intervals do not include seed variation, and the two seeds disagree. Thus we cannot yet say whether SOAP shows interference.

The stall rule flags one stall for SOAP seed 0: blocks 10 and 11 (rounds 73–88), depth 7.2 points, recovered by block 13. The two sensitivity thresholds do not flag it. Source: build table "stalls".

For seed 0, separate states raise math success above both the shared state (+4.87) and math only (+3.06). For seed 1 they do not. More rounds of both seeds are needed.

**Mechanism.** The SOAP math update with a shared state is 0.51–0.75 of its math-only size. With separate states it is 0.90–1.22. The cosine between the task gradients after SOAP's transform is about zero (−0.0001). Clipping binds on 72.7% of shared-state steps, against 9.9% in math-only runs. Source: build table "mechanism".

## 5.2 Generalization

| Run | Round | Held-out math % (truncated %) | Held-out puzzle % (truncated %) |
|---|---|---|---|
| Baseline | 0 | 4.10 (0.20) | 3.22 (0.20) |
| H, seed 0 | 48 | 5.08 (1.37) | 1.95 (0.10) |
| H, seed 0 | 64 | 6.74 (3.22) | 1.56 (0.49) |
| H, seed 0 | 96 | 6.74 (8.30) | 1.95 (2.54) |
| H, seed 0 | 128 | 8.40 (13.18) | 2.54 (2.54) |
| H, seed 1 | 48 | 5.96 (4.49) | 6.74 (0.29) |
| H, seed 1 | 80 | 6.54 (7.62) | 2.25 (4.30) |
| HR, seed 0 | 48 | 8.30 (1.76) | 29.00 (0.10) |
| HR, seed 0 | 64 | 9.28 (4.59) | 34.28 (0.20) |
| HR, seed 0 | 96 | 9.47 (12.11) | 44.14 (0.39) |
| HR, seed 0 | 128 | 15.43 (20.80) | 46.88 (4.79) |
| HR, seed 1 | 48 | 9.67 (11.62) | 30.08 (7.13) |
| HRsep, seed 0 | 48 | 10.06 (8.59) | 34.96 (1.86) |
| HRsep, seed 1 | 32 | 6.45 (7.71) | 19.14 (20.80) |

Source: build table "heldout".

On held-out math, SOAP with puzzles is ahead of SOAP without puzzles at every matched round. At round 48, H scores 5.08% and 5.96%, and HR scores 8.30% and 9.67%. At round 128, seed 0 H scores 8.40% and seed 0 HR scores 15.43%. This contrasts with training success, where seed 0 HR is lower. Thus puzzles may lower success on the training items a little but help on new math items. Section 7 discusses this.

Without puzzles, held-out puzzle success does not rise: 1.56–6.74%. With puzzles, it rises to 29–47%.

Panel at round 128: SOAP H seed 0 scores 21.09% math and 0.40% puzzle. SOAP HR seed 0 scores 23.14% math and 27.02% puzzle. At round 64: H scores 18.55% and 17.87% math; HR seed 0 scores 20.12%.

## 5.3 Cost

| Run | Valid rounds | Generated tokens per round | Seconds per round | Math tokens per answer | Puzzle tokens per answer | GPU-hours (valid) |
|---|---|---|---|---|---|---|
| H, seed 0 | 128 | 314,641 | 273 | 2,458 | — | 14.19 |
| H, seed 1 | 80 | 356,926 | 299 | 2,788 | — | 9.57 |
| HR, seed 0 | 128 | 507,410 | 503 | 3,225 | 739 | 24.37 |
| HR, seed 1 | 48 | 594,639 | 511 | 2,956 | 1,689 | 9.07 |
| HRsep, seed 0 | 63 | 473,771 | 485 | 2,954 | 747 | 9.77 |
| HRsep, seed 1 | 43 | 540,398 | 536 | 2,640 | 1,582 | 7.74 |

Source: build table "cost".

![SOAP: generated tokens per round (cost).](build/figures/cost_tokens_soap.png)

A full SOAP mixed run costs about 24 GPU-hours. A full math-only run costs about 14 GPU-hours. SOAP with separate states has the largest checkpoint of all conditions, because it keeps two full SOAP states.

# 6. Muon

## 6.1 Optimization

![Muon: math and puzzle success per training round.](build/figures/curves_muon.png)

| Contrast | Seed 0 | Seed 1 | Seed mean |
|---|---|---|---|
| Interference (HR − H), rounds 1–64 | +2.87 [0.24, 5.47] | +4.66 [2.97, 6.79] | +3.77 [2.18, 5.38] |
| Interference (HR − H), rounds 1–96 | +5.60 [2.58, 8.63] | n/a | n/a |
| Interference (HR − H), common rounds | +7.12 [4.38, 10.28], R = 118 | +4.66 [2.97, 6.79], R = 64 | +3.77 [2.18, 5.38], R = 64 |

Source: build table "contrasts". The Muon HRsep runs have not started.

For Muon, puzzles do not slow math. Math training success is higher with puzzles, by 3.8 points (seed mean) over rounds 1–64. Both seeds agree in sign.

Muon's math-only runs lose their learning signal over time. A GRPO group gives a gradient only when some of its 16 answers are correct and some are wrong ("mixed"). For Muon H seed 0, the share of updates with no math gradient rises from 31.2% in rounds 1–16 to 87.5% in rounds 97–112. The share of mixed math groups falls from 41.4% to 6.2%. For Muon H seed 1 the same trend is weaker (silent updates 31.2% to 57.8%). For Adam and SOAP, silent updates become rarer during training, not more frequent. Source: build table "signal".

![Math learning signal: updates with no math gradient (top) and math groups with mixed outcomes (bottom).](build/figures/signal.png)

Thus in Muon, puzzles keep the update busy when math gives no signal. This is a possible reason for the positive effect. We have not tested it.

**Mechanism.** In Muon, we can split the update into its math and puzzle parts only for the AdamW fallback tensors (18% of weights). Thus the math update ratio is not shown. The cosine between the task gradients is 0.0103 raw. Clipping binds on 55.9% of shared-state steps, against 5.3% in math-only runs. Source: build table "mechanism".

## 6.2 Generalization

| Run | Round | Held-out math % (truncated %) | Held-out puzzle % (truncated %) |
|---|---|---|---|
| Baseline | 0 | 4.10 (0.20) | 3.22 (0.20) |
| H, seed 0 | 16 | 8.01 (12.79) | 8.20 (0.98) |
| H, seed 0 | 64 | 2.54 (20.21) | 3.61 (14.16) |
| H, seed 0 | 112 | 0.39 (43.95) | 2.34 (17.87) |
| H, seed 0 | 128 | 1.56 (3.42) | 2.83 (3.32) |
| H, seed 1 | 16 | 7.62 (4.79) | 5.96 (0.49) |
| H, seed 1 | 64 | 4.00 (41.11) | 5.47 (5.27) |
| H, seed 1 | 128 | 1.27 (13.67) | 4.69 (6.45) |
| HR, seed 0 | 64 | 4.79 (27.34) | 23.14 (12.30) |
| HR, seed 0 | 112 | 2.34 (5.27) | 24.51 (21.68) |
| HR, seed 1 | 32 | 6.74 (13.67) | 38.48 (11.91) |
| HR, seed 1 | 64 | 4.00 (36.23) | 26.56 (36.43) |

Source: build table "heldout".

Muon improves held-out math early. Both math-only seeds peak at round 16 (8.01% and 7.62%). After that, held-out math falls below the 4.10% baseline. At round 128, the math-only runs score 1.56% and 1.27%.

Truncation in Muon does not rise steadily. It rises to 41–47% and then falls. For seed 0 it falls from 43.95% at round 112 to 3.42% at round 128. The answers became shorter late in training, but held-out math did not recover. Thus truncation alone does not explain Muon's low held-out math.

With puzzles, Muon's held-out math stays near the baseline (2.34–6.74%). Held-out puzzle pass@1 rises to 23–38%.

Panel: at round 128, Muon H scores 5.27% and 7.23% math, below the 13.28% baseline. At round 64, Muon HR scores 11.13% and 15.23% math, and 9.48% and 11.29% puzzle.

## 6.3 Cost

| Run | Valid rounds | Generated tokens per round | Seconds per round | Math tokens per answer | Puzzle tokens per answer | GPU-hours (valid) |
|---|---|---|---|---|---|---|
| H, seed 0 | 128 | 514,742 | 406 | 4,021 | — | 23.05 |
| H, seed 1 | 128 | 636,286 | 583 | 4,971 | — | 31.54 |
| HR, seed 0 | 118 | 688,424 | 552 | 3,093 | 2,286 | 25.93 |
| HR, seed 1 | 64 | 707,795 | 607 | 3,528 | 2,002 | 17.44 |

Source: build table "cost".

Muon runs are the most expensive per round. Their answers are longer. A Muon math-only run costs 23–32 GPU-hours, against 14 for SOAP.

# 7. Comparison across optimizers

![Held-out evaluation for all optimizers. Top: math pass@1. Middle: puzzle pass@1. Bottom: truncated math answers.](build/figures/heldout.png)

![Paired effects on math training success, all optimizers and contrasts.](build/figures/paired_effects.png)

**Does puzzle training slow math learning?**

- **On held-out math:** no, for any optimizer so far. At matched evaluation rounds, runs with puzzles score the same as or higher than math-only runs. The clearest case is SOAP at round 48: 8.30% and 9.67% with puzzles, against 5.08% and 5.96% without.
- **On math training success:** a small lag for Adam (−1.5 points, seed mean over 36 rounds) and SOAP seed 0 (−1.8 to −3.5 points). No lag for SOAP seed 1. A gain for Muon (+3.8 points, seed mean over 64 rounds).

These two measures can disagree. Training success uses the 64 training items. Held-out pass@1 uses 64 different items. Puzzle training may help general answer habits, such as format and length, and this can help on new items. The pre-registered primary outcome is training success, so we report both and do not choose between them.

**Optimizer levels.** Adam and SOAP improve held-out math (8–15% at their latest evaluations). Muon does not (1–5%). The gap is larger than the seed spread. Four facts limit what this comparison means:

- **Learning rates match policy drift, not reward.** Muon runs at the largest stable grid point. Under-stepping is thus not a likely reason. A different schedule or Muon variant could do better; we did not test this.
- **SOAP runs below matched drift.** SOAP still reaches the highest held-out math. A faster SOAP could do better or worse.
- **The length limit acts unequally.** A fixed limit of 8,192 tokens penalises an optimizer whose answers grow longer. By round 128 it removes about 21% of held-out math answers for Adam and SOAP. Their lead over Muon is thus, if anything, understated.
- **Few seeds.** We have one or two seeds per condition. Seeds of the same condition differ by up to 4 points in held-out math.

**Shared and separate states.** Separate states restore the math update to its math-only size for Adam and SOAP. Their effect on math success is mixed: +1.4 (Adam, 67 rounds), +4.9 (SOAP seed 0, 63 rounds), −0.4 (SOAP seed 1, 43 rounds). The final update will have both seeds at a longer horizon.

![Gradient geometry and clipping per 8-round block.](build/figures/mechanism.png)

# 8. SGD (descoped, exploratory)

The owner removed SGD from scope on 9 December, so that the compute could go to Adam, SOAP and Muon. We keep all SGD data and report it without conclusions.

- **SGD HR, seed 0** finished 128 rounds. Held-out math fell from 5.37% at round 16 to 0.98% at round 128 (26.07% truncated). Held-out puzzle rose to 32.91% (30.57% truncated).
- **SGD H, seed 0** stopped at round 111. Its held-out math truncation rose to 75.39% at round 96, with pass@1 1.37%. Its answers grew longer until most reached the limit.
- **SGD HR, seed 1** stopped at round 80. At round 80: held-out math 1.46% (51.27% truncated); held-out puzzle 15.14% (52.54% truncated).

For seed 0, the interference effect is −1.95 points [−2.64, −1.37] over rounds 1–64, and −1.81 [−2.48, −1.46] over rounds 1–96. This is one pair. Both runs lose math skill, and the math-only run collapses in length. Thus this effect does not answer the study question for SGD.

![SGD: math and puzzle success per training round (exploratory).](build/figures/curves_sgd.png)

# 9. Threats to validity and limitations

- **Incomplete data.** Many pairs do not yet reach the pre-registered windows. Effects over "common rounds" use different horizons for different pairs. They are not comparable with each other.
- **Two seeds.** The bootstrap intervals cover round-to-round noise only. They do not cover seed-to-seed variation. With two seeds we cannot estimate seed variation well.
- **Resumed runs.** Some runs were resumed from full fp32 checkpoints with optimizer state. We never resume from bf16 weights or reset an optimizer state. GPU kernels are not deterministic, so a resumed run follows the same distribution but not the exact same path. The planned same-seed replicate will measure this effect.
- **Length limit.** Truncated answers score zero. Truncation grows during training for every optimizer, at different rates. Pass@1 thus mixes skill and length.
- **SOAP learning rate.** SOAP runs below matched drift (Section 2.4).
- **One model, one phase.** These results are for Qwen3-1.7B with thinking off. Phases B–D (thinking on; a 4B model) may differ.
- **Held-out data never drove a decision.** Learning rates, decoding limits and puzzle levels came from development and training items only.

# 10. What the final update will add

Training continues to 128 rounds for every run. The final update will:

- report all pairs over the pre-registered window (rounds 1–64) and the primary window (rounds 1–128);
- add the Muon separate-state runs and the second seeds of Adam and SOAP;
- add the same-seed replicate, to measure GPU nondeterminism;
- complete the Adam square-root test over 128 rounds;
- add the panel at round 128 for every run;
- report the replay decomposition of clipping and state separation from the separate-state runs (not in this draft).

# 11. Reproducibility

All tables and figures in this report come from one build script. It reads the exported training logs and applies the validity rule in `build/validity.json`. From the study folder:

    ~/.venvs/qis-analysis/bin/python reports/intermediate/build/make_all.py \
        --export artifacts/results/boi-A-export3/export

The script writes the tables to `reports/intermediate/build/out/` and the figures to `reports/intermediate/build/figures/`. It makes no network calls. The analysis tests pass (11 of 11):

    ~/.venvs/qis-analysis/bin/python reports/intermediate/build/test_analysis.py

The PDF is built with pandoc (from the pypandoc-binary package in the same environment), in `reports/intermediate/`:

    pandoc report.md -o report.pdf --pdf-engine=xelatex \
        -V geometry:margin=1in -V mainfont="Helvetica Neue"
