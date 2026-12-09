---
title: "Do hard puzzles slow GRPO math learning?"
subtitle: "Intermediate report, Phase A (Qwen3-1.7B, thinking off). Draft 2: data up to 9 December 2026"
date: "9 December 2026"
---

# 1. Summary

We train a small language model on hard math problems with GRPO, a reinforcement-learning method. We ask one question: if we add hard, unrelated puzzles to the same training, does the model learn math more slowly? We test this with three optimizers: Adam, SOAP and Muon. For each optimizer and seed, we compare three runs:

- **math-only:** math in every update;
- **shared-state:** math and puzzles, with one optimizer state for both tasks;
- **separate-state:** math and puzzles, with one optimizer state for each task.

This report is intermediate. All runs continue to 128 rounds. Many runs have not reached the target horizon of 96 rounds yet. The numbers will change in the final update.

The results so far:

1. **On the training items, puzzles cause at most a small math lag, and the lag is not consistent.**
   - *Adam:* math training success is 1.7 and 2.8 points lower in the shared-state runs (two seeds, intervals include zero).
   - *SOAP:* seed 0 is 1.8 points lower over rounds 1–64 (interval excludes zero); seed 1 shows no difference.
   - *Muon:* math training success is 3.8 points **higher** with puzzles.
   - Puzzle training success rises from 6–11% in rounds 1–16 to 46–84% in the latest full 16-round block of the Adam and SOAP shared-state runs.
2. **On held-out math, we see no consistent difference.** Shared-state runs are sometimes higher and sometimes lower than math-only runs at the same round. Most differences are inside the uncertainty from the 64 held-out items (about ±3–5 points). The largest gap is for SOAP at round 48: 8.3% and 9.7% with puzzles, against 5.1% and 6.0% without.
3. **The puzzle skill transfers.** With puzzles in training, held-out puzzle pass@1 rises from 3.2% to 19–52%. Without puzzles, it stays at 2–6%. Math training does not teach puzzles.
4. **For Adam, a shared state makes the math update smaller, as we predicted.**
   - After the first 8 rounds, the math part of the shared-state update is 0.35–0.48 of its math-only size.
   - The prediction (the square root of the math share of Adam's second moment) is 0.32–0.37. The measured size is slightly above the prediction in every block.
   - With separate states, the math update is 0.95–1.07 of its math-only size.
   - In spite of a two- to three-fold smaller math update, math training success falls by less than 3 points. Clipping is a possible reason (Section 4.1).
5. **Adam and SOAP improve held-out math; Muon improves it first and then loses it.**
   - At their latest evaluation, Adam and SOAP runs score 6.4–15.4% held-out math pass@1, from 4.1% before training.
   - Muon math-only runs reach about 8% at round 16. Then they fall below the starting level, to 1.3–1.6% at round 128.
   - The learning rates match policy movement, not the best reward. Section 7 gives the limits of this comparison.
6. **Answers become longer.** An answer that reaches the 8,192-token limit scores zero. At round 128, this happens to 21% of held-out math answers in the two shared-state runs that are complete. We show the truncated share next to each pass@1 value.

# 2. Question and design

## 2.1 Question and hypotheses

The main hypothesis is pre-registered: for Adam, shared-state training on math and puzzles learns math more slowly than math-only training. We measure the effect as the mean paired difference in math training success. The pre-registered window is rounds 1–64. A later amendment made rounds 1–128 the primary window. For this intermediate report, we also use a target horizon of 96 rounds, because not all runs will reach round 128 by the data cutoff.

Other hypotheses ask why a slowdown can occur:

- conflict between the math and puzzle gradients;
- a shared gradient clip;
- a shared optimizer state;
- a lack of learning signal.

For Adam, we predicted that a shared second moment makes the math update smaller by the square root of the math share of that moment. This report covers Phase A of four phases.

## 2.2 Conditions and contrasts

- **Math-only.** Each update uses only math answers.
- **Shared-state.** Each update adds the math gradient and the puzzle gradient. One optimizer state serves both tasks. One global gradient clip (norm 1.0) applies to the sum.
- **Separate-state.** The two tasks share the network but have separate optimizer states. Each task gradient is clipped on its own. The two updates are added. The combined update is not clipped again.

We compare runs in pairs with the same optimizer and seed:

| Contrast | Definition | Question |
|---|---|---|
| interference | shared-state − math-only | Do puzzles slow math? |
| intervention | separate-state − shared-state | Do separate states remove the slowdown? |
| residual | separate-state − math-only | Is any slowdown left with separate states? |

A negative interference means slower math with puzzles.

## 2.3 Model, data and training

**Model.** Qwen3-1.7B with thinking off. All runs start from the same weights.

**Data.**

- Math items come from Omni-MATH and AIME. Puzzles come from Reasoning Gym: word sorting, letter jumble, spelled-backward words and Caesar cipher, at hard levels.
- We use only hard items. An item is eligible when the starting model solves it in at most 5 of 64 answers.
- Each task has 64 training items and 64 held-out items.

**Rounds and updates.**

- A round samples 16 answers for each of 8 math items, which is 128 math answers. The mixed conditions also sample 16 answers for each of 8 puzzle items.
- Four updates follow. Each update uses 2 items per task.
- One block of 8 rounds visits each training item once.
- A run has 128 rounds, which is 512 updates.

**GRPO objective.**

- The advantage of an answer is its reward minus the mean reward of its 16-answer group, divided by the group's standard deviation.
- A group in which all answers are right, or all are wrong, gives no gradient. We call a group with mixed outcomes **informative**.
- The loss uses the ratio of current to round-start probabilities, clipped to [0.8, 1.2]. There is no KL penalty.
- The math loss and the puzzle loss are added and are not averaged.

**Decoding.** Temperature 1.0, top-p 1.0, and a limit of 8,192 new tokens. An answer that reaches the limit is **truncated** and scores zero.

**Precision and pairing.**

- Weights, gradients, optimizer states and updates are fp32. The forward and backward passes use bf16 autocast.
- Within a seed, every condition and optimizer sees the same math items in the same order with the same sampling seeds.
- All runs use one GPU type (NVIDIA L40S).

## 2.4 Optimizers and learning rates

All optimizers use weight decay 0, a constant learning rate, and gradient clipping at norm 1.0.

| Optimizer | Settings | Learning rate |
|---|---|---|
| Adam | betas (0.9, 0.999), eps 1e-8 | 2e-6 (reference) |
| SOAP | betas (0.9, 0.999), shampoo beta 0.95, basis refresh every 10 updates | 4e-6 |
| Muon | momentum 0.95, Nesterov, 5 Newton–Schulz steps, RMS-matched scale\* | 1.2e-5 |

\*Muon uses AdamW for the embedding, the output head and all 1-D tensors.

We did not choose the learning rates by reward. Before the main runs, we ran short pilots on training items only. For each optimizer, we chose the stable rate whose **policy drift** is closest to the drift of Adam at 2e-6. Policy drift is the change of the model's log-probabilities on a fixed probe set. Thus the optimizers move the policy by similar amounts. They are not each at their best reward.

Two limits apply:

- **SOAP runs below matched drift.** At 4e-6, SOAP moves the probe about 7 times less than the Adam reference. The next grid point (1.2e-5) was unstable, and the pre-registered grid had no point between them.
- **Muon runs at the largest stable grid point.** At 1.2e-5, Muon matches the reference drift. The next point (3.6e-5) was unstable: puzzle success fell to near zero and answers grew longer.

## 2.5 Measures

- **Training success** (primary outcome). The fraction of correct answers among the 128 math answers that start a round, before that round's updates. The same measure exists for puzzles in the mixed conditions. We show it per round and as 16-round block means.
- **Paired effect.** The mean, over rounds 1 to R, of the per-round difference in math training success between two paired runs, in percentage points.
  - The 95% interval comes from a moving-block bootstrap over rounds within one run pair. It shows round-to-round noise only, not seed-to-seed variation.
  - A **seed mean** uses the same R for both seeds: the smaller of the two seeds' shared rounds.
  - We report no effect for fewer than 16 shared rounds.
- **Held-out pass@1.** We evaluate after rounds 16, 32, 48 and so on. Each evaluation samples 16 answers for each of the 64 held-out math items and the 64 held-out puzzle items. Math-only runs are also evaluated on puzzles.
  - The interval is a 95% bootstrap over the 64 items.
  - Before training, the model scores 4.10% on held-out math (interval 2.7–5.8%) and 3.22% on held-out puzzles.
- **Common panel.** A fixed set of items that we did not screen for difficulty: 64 math items and 62 puzzle items. Two planned puzzle items duplicated items of another role and were removed. The panel shows performance on a typical, easier mix. We evaluate it before training, at round 64 and at round 128. Before training, the model scores 13.28% on panel math and 3.73% on panel puzzles.
- **Stall.** Two adjacent 8-round blocks in which the shared-state run gains at most 2 points of math training success, while it is at least 5 points below the math-only run in both blocks. Two alternative thresholds (1 and 3 points; 3 and 7 points) test the sensitivity.
- **Relative math update size.**
  - For each update of a shared-state run, we find the part of the update that comes from the math gradient.
  - We divide its norm by the norm of the update in the paired math-only run at the same step, and average over 8-round blocks.
  - For Adam, the prediction is √s. Here s is the math share of the second moment: the sum of the math parts of v divided by the sum of v.

# 3. Data status

This draft uses training logs exported on 9 December at 20:28 UTC. The intermediate report will use a final cutoff on 11 December.

Some runs stopped and later resumed from a full fp32 checkpoint (weights and optimizer state). A resumed run repeats the rounds after its last checkpoint. We use only rounds up to the checkpoint.

| Optimizer | Condition | Seed 0: valid rounds (last eval) | Seed 1: valid rounds (last eval) |
|---|---|---|---|
| Adam | math-only | 63 (48) | 36 (32) |
| Adam | shared-state | 67 (64) | **128** |
| Adam | separate-state | 127 (112) | 7 (none) |
| SOAP | math-only | **128** | 80 (80) |
| SOAP | shared-state | **128** | 48 (48) |
| SOAP | separate-state | 63 (48) | 43 (32) |
| Muon | math-only | **128** | **128** |
| Muon | shared-state | 118 (112) | 64 (64) |
| Muon | separate-state | not started | not started |

Bold = complete. SGD runs are listed in Section 8.

We run the jobs in the order Adam, SOAP, Muon. Under this order, we expect every Adam and SOAP run to reach round 96 by the cutoff, and both Muon separate-state runs to stay below round 96. The final intermediate report will flag every run below round 96. A same-seed repeat of one Adam math-only run, planned to measure GPU nondeterminism, has not started.

Few pairs reach the fixed windows yet. Where a window is not available, we report the effect over all rounds that both runs share ("shared rounds") and give R each time. Effects at different R are not directly comparable.

# 4. Adam

## 4.1 Optimization

![Adam: math and puzzle training success per round. Look at the thick orange line (shared-state) against the thick blue line (math-only).](build/figures/curves_adam.png)

Math training success rises in all Adam runs. Puzzle training success rises fast: it is 11% and 10% in rounds 1–16 and 64% and 54% in rounds 49–64.

| Run | Rounds 1–16 | 17–32 | 33–48 | 49–64 | 113–128 |
|---|---|---|---|---|---|
| Math-only, seed 0 | 5.1 | 8.2 | 13.1 | 20.5\* | |
| Math-only, seed 1 | 5.5 | 11.1 | 17.8\* | | |
| Shared-state, seed 0 | 4.8 / 11.1 | 8.3 / 34.9 | 12.5 / 53.9 | 15.4 / 64.4 | |
| Shared-state, seed 1 | 4.9 / 9.8 | 7.3 / 25.8 | 9.2 / 41.6 | 12.9 / 54.1 | 29.7 / 78.8 |
| Separate-state, seed 0 | 5.6 / 13.4 | 7.1 / 34.9 | 15.2 / 50.5 | 16.8 / 56.5 | 24.8 / 64.7\* |

Training success, % (math / puzzle). \*Incomplete block.

| Contrast | Seed | Shared rounds R | Effect (points) | 95% interval |
|---|---|---|---|---|
| interference | 0 | 63 | −1.66 | [−3.55, 0.19] |
| interference | 1 | 36 | −2.80 | [−5.19, 0.20] |
| interference | mean | 36 | −1.49 (seed 0: −0.17; seed 1: −2.80) | [−2.55, 0.27] |
| intervention | 0 | 67 | +1.36 | [−0.08, 2.22] |
| residual | 0 | 63 | −0.52 | [−1.86, 1.04] |

All interference intervals include zero. Over the first 36 rounds, the lag comes almost entirely from seed 1. The stall rule flags no stall. Separate states give a small gain over the shared state (+1.36 points), and the interval just includes zero.

**Mechanism: a smaller math update.** The relative math update size (Figure 2) follows the predicted √s closely, but it lies above √s in every block, by 0.015 to 0.14:

- shared-state: 0.51–0.68 in rounds 1–8, then 0.35–0.48;
- √s in the same blocks: 0.32–0.37;
- separate-state: 0.95–1.07.

![Relative math update size per 8-round block (1 = the size in the paired math-only run). Black crosses: √s for Adam.](build/figures/norm_ratio.png)

Two other mechanisms are possible, and the data do not exclude them:

- **Clipping.** Clipping binds on 79.0% of Adam shared-state updates, against 5.1% in math-only runs. These rates pool runs that cover different rounds, and clipping is more frequent early in training (Figure 9). Clipping also scales the math part of the shared update. Thus part of the size reduction can come from clipping, not from the second moment. The separate-state runs change both the state and the clip, so they cannot separate the two causes. Shadow optimizer states that replay the same gradients will separate them in the final update.
- **Gradient conflict.** The cosine between the math and puzzle gradients is about 0.004 before Adam's transform and about 0.0003 after it. These values cover the updates where both tasks have a gradient. In a model with 1.7 billion weights, near-zero cosines are expected even for related tasks. They do not exclude interference through gradient magnitude. Thus conflict does not appear to be the cause, but this test is weak.

The math update is two to three times smaller with puzzles, but math training success is less than 3 points lower. A possible reason is that clipping and Adam's normalisation also limit the math-only run. We have not tested this.

## 4.2 Generalization

| Run | Round | Held-out math % (item interval) [truncated %] | Held-out puzzle % (item interval) |
|---|---|---|---|
| Before training | 0 | 4.1 (2.7–5.8) [0.2] | 3.2 |
| Math-only, seed 0 | 48 | 9.1 (5.7–13.4) [6] | 3.3 (2.2–4.5) |
| Math-only, seed 1 | 32 | 8.7 (5.4–12.7) [3] | 5.9 (3.9–8.1) |
| Shared-state, seed 0 | 48 | 11.1 (7.6–14.9) [8] | 41.9 (34.3–49.3) |
| Shared-state, seed 0 | 64 | 13.6 (9.4–17.9) [11] | 38.4 (29.8–47.1) |
| Shared-state, seed 1 | 48 | 6.9 (4.7–9.2) [4] | 31.3 (24.1–38.5) |
| Shared-state, seed 1 | 128 | 10.4 (6.5–14.5) [21] | 51.8 (42.6–60.7) |
| Separate-state, seed 0 | 64 | 7.5 (4.8–10.4) [5] | 41.4 (32.2–50.8) |
| Separate-state, seed 0 | 112 | 7.8 (4.8–11.5) [16] | 41.7 (32.0–51.2) |

Held-out math rises in all Adam runs. The conditions overlap:

- At round 48, the math-only run scores 9.1%. The two shared-state runs score 11.1% and 6.9%.
- At round 32, shared-state seed 1 is below math-only seed 1 (6.25% against 8.69%).

The puzzle skill transfers: with puzzles, held-out puzzle pass@1 reaches 31–52%. Without puzzles, it stays at 3–6%.

Truncation rises with training. For shared-state seed 1, it goes from 0.5% at round 16 to 21% at round 128. From round 112 to round 128, its held-out math falls from 12.2% to 10.4% while truncation rises from 17% to 21%. Longer answers can explain this drop without a loss of skill.

## 4.3 Cost

See the cost table in Section 7.3. An Adam shared-state round takes about 430–500 seconds, against about 220–230 seconds for a math-only round. The mixed round samples twice as many answers. Puzzle answers are short (1,050–1,310 tokens on average) compared with math answers (2,460–3,220 tokens).

# 5. SOAP

## 5.1 Optimization

![SOAP: math and puzzle training success per round.](build/figures/curves_soap.png)

| Run | Rounds 1–16 | 17–32 | 33–48 | 49–64 | 81–96 | 113–128 |
|---|---|---|---|---|---|---|
| Math-only, seed 0 | 4.3 | 9.7 | 16.4 | 22.2 | 37.1 | 42.2 |
| Math-only, seed 1 | 6.3 | 12.9 | 19.1 | 26.5 | | |
| Shared-state, seed 0 | 4.7 / 6.0 | 8.0 / 30.3 | 13.3 / 47.9 | 19.7 / 61.7 | 29.0 / 76.0 | 41.1 / 84.2 |
| Shared-state, seed 1 | 5.6 / 9.7 | 11.5 / 28.3 | 21.4 / 46.1 | | | |
| Separate-state, seed 0 | 5.5 / 10.0 | 11.5 / 38.8 | 20.6 / 59.3 | 27.2 / 66.8\* | | |
| Separate-state, seed 1 | 5.5 / 8.8 | 10.6 / 27.8 | 20.7 / 44.4\* | | | |

Training success, % (math / puzzle). \*Incomplete block.

| Contrast | Seed | R | Effect (points) | 95% interval |
|---|---|---|---|---|
| interference | 0 | 64 | −1.76 | [−3.27, −0.45] |
| interference | 0 | 96 | −3.46 | [−5.21, −1.63] |
| interference | 0 | 128 | −3.25 | [−5.04, −1.92] |
| interference | 1 | 48 | +0.05 | [−2.02, 1.48] |
| interference | mean | 48 | −0.72 (seed 0: −1.50; seed 1: +0.05) | [−2.11, 0.16] |
| intervention | 0 | 63 | +4.87 | [2.79, 6.97] |
| intervention | 1 | 43 | −0.42 | [−1.44, 0.38] |
| residual | 0 | 63 | +3.06 | [1.69, 4.92] |
| residual | 1 | 43 | −0.76 | [−2.38, 0.11] |

For seed 0, math training success is lower with puzzles over rounds 1–64, 1–96 and 1–128. These intervals exclude zero. The gap is largest in rounds 81–96 (29.0% against 37.1%). By rounds 113–128 the two runs are close (41.1% against 42.2%). The stall rule flags one stall for seed 0, in rounds 73–88 (depth 7.2 points). The run recovers by round 104. The alternative thresholds do not flag it.

Seed 1 shows no lag over its 48 shared rounds. The interval covers only round-to-round noise, and the two seeds disagree. Thus we cannot yet say whether SOAP shows interference.

For seed 0, separate states lift math training success above both the shared state (+4.87) and math-only (+3.06). For seed 1, they do not.

**Mechanism.**

- The relative math update size is 0.51–0.75 with a shared state and 0.90–1.22 with separate states (Figure 2).
- The cosine between the task gradients after SOAP's transform is about zero (−0.0001).
- Clipping binds on 72.7% of shared-state updates, against 9.9% in math-only runs.

## 5.2 Generalization

| Run | Round | Held-out math % (item interval) [truncated %] | Held-out puzzle % (item interval) |
|---|---|---|---|
| Math-only, seed 0 | 48 | 5.1 (3.2–6.9) [1] | 2.0 (1.1–3.0) |
| Math-only, seed 0 | 128 | 8.4 (5.8–11.4) [13] | 2.5 (1.0–4.5) |
| Math-only, seed 1 | 48 | 6.0 (3.1–10.1) [4] | 6.7 (4.7–9.1) |
| Math-only, seed 1 | 80 | 6.5 (3.7–10.4) [8] | 2.2 (1.4–3.2) |
| Shared-state, seed 0 | 48 | 8.3 (5.7–11.3) [2] | 29.0 (22.2–35.8) |
| Shared-state, seed 0 | 128 | 15.4 (10.6–20.8) [21] | 46.9 (38.5–55.4) |
| Shared-state, seed 1 | 48 | 9.7 (6.5–12.8) [12] | 30.1 (20.9–39.6) |
| Separate-state, seed 0 | 48 | 10.1 (7.1–13.2) [9] | 35.0 (26.9–43.0) |
| Separate-state, seed 1 | 32 | 6.4 (4.3–8.7) [8] | 19.1 (14.2–24.4) |

Held-out math is mostly higher with puzzles:

- At round 48, the math-only runs score 5.1% and 6.0%, and the shared-state runs score 8.3% and 9.7%.
- At round 128, seed 0 scores 8.4% without puzzles and 15.4% with puzzles.
- There are exceptions early in training. At round 16, seed 1 scores 6.2% with puzzles against 6.9% without.

The SOAP results thus disagree between measures. For seed 0, puzzles lower math training success but raise held-out math. Section 7 discusses this.

Without puzzles, held-out puzzle pass@1 does not rise (1.6–6.7%). With puzzles, it reaches 19–47%.

## 5.3 Cost

![SOAP: math training success against the total number of generated tokens. At equal tokens, the math-only run is ahead.](build/figures/cost_tokens_soap.png)

A full SOAP shared-state run takes about 24 GPU-hours, against 14 for math-only. At an equal number of generated tokens, SOAP math-only training reaches a higher math training success, because a mixed run spends part of its tokens on puzzles. We show this compute-matched view for SOAP only, because SOAP has the most complete pairs.

# 6. Muon

## 6.1 Optimization

![Muon: math and puzzle training success per round.](build/figures/curves_muon.png)

| Run | Rounds 1–16 | 17–32 | 33–48 | 49–64 | 81–96 | 113–128 |
|---|---|---|---|---|---|---|
| Math-only, seed 0 | 7.1 | 9.5 | 8.3 | 9.5 | 5.0 | 6.6 |
| Math-only, seed 1 | 6.7 | 11.7 | 12.8 | 10.4 | 9.5 | 9.3 |
| Shared-state, seed 0 | 6.1 / 11.7 | 10.1 / 34.7 | 15.0 / 44.5 | 14.7 / 43.0 | 16.2 / 38.1 | 14.7 / 36.5\* |
| Shared-state, seed 1 | 9.0 / 17.1 | 16.2 / 48.6 | 17.2 / 52.3 | 17.9 / 48.5 | | |

Training success, % (math / puzzle). \*Rounds 113–118 only.

| Contrast | Seed | R | Effect (points) | 95% interval |
|---|---|---|---|---|
| interference | 0 | 64 | +2.87 | [0.24, 5.47] |
| interference | 1 | 64 | +4.66 | [2.97, 6.79] |
| interference | mean | 64 | +3.77 | [2.18, 5.38] |
| interference | 0 | 96 | +5.60 | [2.58, 8.63] |
| interference | 0 | 118 | +7.12 | [4.38, 10.28] |

For Muon, puzzles do not slow math. Math training success is higher with puzzles in both seeds. The separate-state runs have not started.

Muon math-only training stops improving after 32–48 rounds. Two changes occur at the same time:

- **The math learning signal disappears.** For math-only seed 0, the share of updates with no math gradient rises from 31% in rounds 1–16 to 88% in rounds 97–112. The share of informative math groups falls from 41% to 6%. For seed 1, updates with no math gradient rise from 31% to 58%.
- **Answers get longer.** In math-only training, 2% of math training answers are truncated in rounds 1–16. The share reaches 59% in rounds 97–112 (seed 0) and 48% in rounds 81–96 (seed 1).

![Math learning signal per 16-round block. Top: updates with no math gradient. Bottom: informative math groups. Dash-dot line: the share expected from the starting model's success rates.](build/figures/signal.png)

In Adam and SOAP, the share of updates with no math gradient shows no lasting rise. In Muon shared-state runs, the puzzle gradient still moves the weights when the math gradient is zero. This can explain why puzzles help Muon. We have not tested this explanation.

**Mechanism.** For Muon, we can split the update into math and puzzle parts only for the AdamW tensors (18% of the weights). Thus we do not show a relative math update size. The cosine between the raw task gradients is about 0.01. Clipping binds on 55.9% of shared-state updates, against 5.3% in math-only runs.

## 6.2 Generalization

| Run | Round | Held-out math % (item interval) [truncated %] | Held-out puzzle % (item interval) |
|---|---|---|---|
| Math-only, seed 0 | 16 | 8.0 [13] | 8.2 |
| Math-only, seed 0 | 64 | 2.5 (1.3–4.0) [20] | 3.6 (2.1–5.2) |
| Math-only, seed 0 | 128 | 1.6 (0.4–3.2) [3] | 2.8 (1.8–4.1) |
| Math-only, seed 1 | 16 | 7.6 [5] | 6.0 |
| Math-only, seed 1 | 64 | 4.0 (2.1–6.2) [41] | 5.5 (3.8–7.2) |
| Math-only, seed 1 | 128 | 1.3 (0.6–2.1) [14] | 4.7 (2.8–6.7) |
| Shared-state, seed 0 | 64 | 4.8 (2.7–7.1) [27] | 23.1 (15.4–31.9) |
| Shared-state, seed 0 | 112 | 2.3 (1.2–3.9) [5] | 24.5 (15.9–33.8) |
| Shared-state, seed 1 | 64 | 4.0 (2.5–5.6) [36] | 26.6 (20.1–33.9) |

Muon improves held-out math only early:

- Both math-only seeds peak at round 16 (8.0% and 7.6%).
- Seed 0 falls below the 4.1% starting level from round 48, and seed 1 from round 64.
- At round 128, they score 1.6% and 1.3%.

With puzzles, held-out math stays near the starting level up to round 96 and falls after that. The shared-state runs are lower than the math-only runs at round 16 (5.0% and 5.1%, against 8.0% and 7.6%) and similar or higher later.

Truncation in Muon rises to 41–47% and then falls. For math-only seed 0, it falls from 44% at round 112 to 3% at round 128. The answers became shorter, but held-out math did not recover. Thus truncation alone does not explain the low held-out math.

With puzzles, held-out puzzle pass@1 reaches 23–38%.

## 6.3 Cost

Muon is the most expensive optimizer per round, because its math answers are the longest (3,090–4,970 tokens on average). A Muon math-only run takes 23–32 GPU-hours, against 14 for SOAP (Section 7.3).

# 7. Comparison across optimizers

## 7.1 Does puzzle training slow math learning?

| | Adam | SOAP | Muon |
|---|---|---|---|
| Interference in training success, rounds 1–64 (seed 0; seed 1) | −1.66 (R = 63); −2.80 (R = 36) | −1.76; +0.05 (R = 48) | +2.87; +4.66 |
| Held-out math at round 48, math-only | 9.1 (seed 0) | 5.1; 6.0 | 2.1; 6.9 |
| Held-out math at round 48, shared-state | 11.1; 6.9 | 8.3; 9.7 | 4.8; 4.9 |
| Held-out puzzle at round 48, math-only | 3.3 (seed 0) | 2.0; 6.7 | 4.5; 9.9 |
| Held-out puzzle at round 48, shared-state | 41.9; 31.3 | 29.0; 30.1 | 26.2; 31.8 |

Effects in points; pass@1 in %. R is given where a run has fewer than 64 shared rounds.

![Paired effects on math training success, with 95% round-bootstrap intervals. Points below zero mean slower math with puzzles. Grey shade: window (rounds 1–64, 1–96, all shared rounds).](build/figures/paired_effects.png)

![Held-out pass@1 for math (top) and puzzles (middle), and the share of truncated held-out math answers (bottom). Dotted line: before training.](build/figures/heldout.png)

| Run | Round | Panel math % | Panel puzzle % |
|---|---|---|---|
| Before training | 0 | 13.3 | 3.7 |
| Adam shared-state, seeds 0; 1 | 64 | 24.4; 20.3 | 24.6; 21.0 |
| Adam separate-state, seed 0 | 64 | 19.4 | 20.1 |
| SOAP math-only, seeds 0; 1 | 64 | 18.6; 17.9 | 1.6; 4.2 |
| SOAP shared-state, seed 0 | 64 | 20.1 | 19.6 |
| Muon math-only, seeds 0; 1 | 64 | 6.3; 10.5 | 5.0; 5.3 |
| Muon shared-state, seeds 0; 1 | 64 | 11.1; 15.2 | 9.5; 11.3 |
| Adam shared-state, seed 1 | 128 | 23.9 | 26.6 |
| SOAP math-only, seed 0 | 128 | 21.1 | 0.4 |
| SOAP shared-state, seed 0 | 128 | 23.1 | 27.0 |

The common panel tells the same story. With puzzles, panel math is equal or higher, and panel puzzle success is much higher.

The two measures of math learning do not always agree:

- **Training success** is measured on the 64 training items. Here, puzzles cause a small lag for Adam and for one SOAP seed, and a gain for Muon.
- **Held-out pass@1** is measured on 64 other items. Here, we see no consistent difference, and puzzles often help.

Puzzle training can change general answer habits, such as format and length, and this can help on new items. Training success is the pre-registered primary outcome. We report both measures and do not choose between them.

## 7.2 Optimizer levels

Adam and SOAP improve held-out math. Muon improves it early, then loses the gain. The gap between Muon and the others is larger than the seed spread, which is up to 5.4 points in held-out math at the same round. Four facts limit this comparison:

- **The learning rates match policy drift, not reward.** Muon runs at the largest stable grid point, so a learning rate that is too small probably does not explain the gap. A different schedule or Muon variant could do better. We did not test this.
- **SOAP runs below matched drift.** It still reaches the highest held-out math (15.4% at round 128). A faster SOAP could do better or worse.
- **The length limit acts unequally over time.**
  - At round 64, 20–41% of Muon held-out math answers are truncated, against 3–11% for Adam and SOAP.
  - At round 128, the order reverses: 21% for the two complete Adam and SOAP shared-state runs, against 3% and 14% for the Muon math-only runs.
  - Thus the limit penalises Muon more for most of training.
- **Few seeds.** We have one or two seeds per condition.

## 7.3 Cost

| Optimizer | Condition, seed | Valid rounds | Tokens per round | Seconds per round | Tokens per answer, math / puzzle | GPU-hours |
|---|---|---|---|---|---|---|
| Adam | math-only, 0 | 63 | 314,429 | 229 | 2,456 / — | 4.9 |
| Adam | math-only, 1 | 36 | 316,748 | 218 | 2,475 / — | 3.0 |
| Adam | shared-state, 0 | 67 | 525,618 | 429 | 3,054 / 1,052 | 11.4 |
| Adam | shared-state, 1 | 128 | 564,204 | 498 | 3,183 / 1,225 | 25.9 |
| Adam | separate-state, 0 | 127 | 579,237 | 488 | 3,218 / 1,307 | 23.0 |
| SOAP | math-only, 0 | 128 | 314,641 | 273 | 2,458 / — | 14.2 |
| SOAP | math-only, 1 | 80 | 356,926 | 299 | 2,788 / — | 9.6 |
| SOAP | shared-state, 0 | 128 | 507,410 | 503 | 3,225 / 739 | 24.4 |
| SOAP | shared-state, 1 | 48 | 594,639 | 511 | 2,956 / 1,689 | 9.1 |
| SOAP | separate-state, 0 | 63 | 473,771 | 485 | 2,954 / 747 | 9.8 |
| SOAP | separate-state, 1 | 43 | 540,398 | 536 | 2,640 / 1,582 | 7.7 |
| Muon | math-only, 0 | 128 | 514,742 | 406 | 4,021 / — | 23.1 |
| Muon | math-only, 1 | 128 | 636,286 | 583 | 4,971 / — | 31.5 |
| Muon | shared-state, 0 | 118 | 688,424 | 552 | 3,093 / 2,286 | 25.9 |
| Muon | shared-state, 1 | 64 | 707,795 | 607 | 3,528 / 2,002 | 17.4 |

GPU-hours cover training rounds and held-out evaluation over the valid rounds. They do not include start-up or checkpoint time.

A mixed round costs about twice a math-only round. Separate states add little time per round. The checkpoint holds two optimizer states. For Adam, it is 43 GB against 42 GB for the shared state.

![Gradient geometry and clipping per 8-round block. Top two rows: cosine between the math and puzzle gradients, before and after the optimizer's transform. Bottom row: the share of updates where clipping binds. Look at the clipping rate: shared-state (orange) against math-only (blue).](build/figures/mechanism.png)

# 8. SGD (exploratory)

SGD with momentum (learning rate 2.5e-3) was in the original plan. We removed it from scope to give its compute to Adam, SOAP and Muon. We keep its data, but we draw no conclusions from it.

- One shared-state run is complete. Its held-out math fell from 5.4% at round 16 to 1.0% at round 128. Its held-out puzzle success rose to 32.9%.
- The math-only run stopped at round 111. By round 96, 75% of its held-out math answers reached the length limit.
- A second shared-state run stopped at round 80.

![SGD: math and puzzle training success per round (exploratory).](build/figures/curves_sgd.png)

# 9. Limitations

- **Incomplete data.** Many pairs have not reached the fixed windows. Effects over shared rounds use different horizons.
- **Few seeds.** The round-bootstrap intervals do not include seed-to-seed variation. With two seeds, we cannot estimate it well. The item intervals on held-out pass@1 do not include it either.
- **Resumed runs.** Some runs resumed from full fp32 checkpoints with their optimizer state. We never resume from bf16 weights or reset an optimizer state. GPU kernels are not deterministic, so a resumed run follows the same distribution, not the same path. The planned same-seed repeat will measure this.
- **Length limit.** Truncated answers score zero. Truncation changes during training at different rates for each optimizer. Thus pass@1 mixes skill and answer length.
- **Learning rates.** SOAP runs below matched drift. Muon runs one grid point below an unstable rate.
- **Clipping and the shared state.** The separate-state condition changes both the state and the clip. The current data cannot separate their effects.
- **Scope.** All results are for Qwen3-1.7B with thinking off. Later phases use thinking mode and a larger model.
- **No tuning on held-out data.** Learning rates, decoding limits and puzzle difficulty came from training and development items only.

# 10. What the final update will add

- All pairs over rounds 1–64 and 1–128 (or the longest available horizon), with both seeds.
- The Muon separate-state runs.
- The same-seed repeat, to measure GPU nondeterminism.
- The Adam √s test over all blocks.
- The panel at round 128 for every run.
- Shadow optimizer states that replay each run's gradients under the other state and clip choices. These separate the effect of the shared state from the effect of the shared clip.

# 11. Reproducibility

All numbers, tables and figures come from one build script. The script reads the exported training logs, applies the rule that drops rounds after a run's last checkpoint, and writes every table and figure. It makes no network calls. From the study folder:

    python reports/intermediate/build/make_all.py \
        --export <exported training logs>
    python reports/intermediate/build/test_analysis.py   # 11 tests

The PDF is built with pandoc and XeLaTeX in `reports/intermediate/`:

    pandoc report.md -o report.pdf --pdf-engine=xelatex \
        -V geometry:margin=1in -V mainfont="Helvetica Neue"

The exact environment and export path are in `reports/intermediate/build/README.md`.
