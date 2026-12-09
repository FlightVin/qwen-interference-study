---
title: "Do hard puzzles slow GRPO math learning?"
subtitle: "Intermediate report, Phase A (Qwen3-1.7B, thinking off). Draft 3: data up to 9 December 2026"
date: "9 December 2026"
---

# 1. Summary

We train a small language model on hard math problems with GRPO, a reinforcement-learning method. We ask one question: if we add hard, unrelated puzzles to the same training, does the model learn math more slowly? We test this with three optimizers: Adam, SOAP and Muon. For each optimizer and seed, we compare three runs:

- **math-only:** math in every update;
- **shared-state:** math and puzzles, with one optimizer state for both tasks;
- **separate-state:** math and puzzles, with one optimizer state for each task.

This report is intermediate. All runs continue to 128 rounds, and many runs have not reached round 96 yet. The numbers will change in the final update. We have one or two seeds per condition. Thus every result below is a direction, not a firm conclusion.

1. **On the training items (the primary measure), puzzles slow math for SOAP seed 0 and possibly for Adam, and speed it up for Muon.**
   - *SOAP:* over rounds 1–128, seed 0 is 3.25 points lower with puzzles (interval −5.04 to −1.92). Seed 1 shows no difference over its 48 shared rounds.
   - *Adam:* 1.66 points lower (seed 0, 63 rounds) and 2.80 points lower (seed 1, 36 rounds). Both intervals include zero.
   - *Muon:* 3.77 points higher over rounds 1–64 (mean of two seeds; interval 2.18 to 5.38).
   - In the same shared-state runs, puzzle training success rises from 6–11% in rounds 1–16 to 46–84% in the latest full 16-round block.
2. **On held-out math items, puzzles cause no consistent loss.** We compare each shared-state run with its math-only pair on the same 64 held-out items.
   - *SOAP seed 0:* higher with puzzles from round 48 on, up to 7.0 points at round 128 (interval 3.5 to 10.5). This is the opposite of its lag on the training items.
   - *Muon seed 0:* 2.0 to 3.5 points higher from round 48 on. Both Muon seeds are lower at round 16.
   - *Adam:* the differences lie between −2.4 and +3.9 points. After round 16, all their intervals include zero.
3. **The models learn the puzzle tasks.** On new items of the same four puzzle tasks, shared-state and separate-state runs reach 19–52% pass@1 at their latest evaluation, from 3.2% before training. Math-only runs score 2–6% at their latest evaluation (1–10% at any round).
4. **For Adam, a shared state makes the math update smaller, close to our prediction.**
   - After round 8, the math part of the shared-state update is 0.35–0.48 of its size in the paired math-only run.
   - The pre-registered prediction is the square root of the math share of Adam's second moment, which is 0.32–0.37. The measured size is 0.02–0.14 above it.
   - With separate states, the math update keeps its math-only size (0.95–1.07).
   - The math update is two to three times smaller, but math training success falls by less than 3 points.
5. **Adam and SOAP improve held-out math. Muon improves it early and then loses it.**
   - At their latest evaluation, Adam and SOAP runs score 6.4–15.4% held-out math pass@1, from 4.1% before training.
   - Muon math-only runs peak at about 8% at round 16 and fall to 1.3–1.6% at round 128. As this happens, their math learning signal disappears and their answers grow longer.
   - Each optimizer uses one learning rate. We chose it to match the policy movement of Adam, not for the best reward.
6. **Answers become longer.** An answer that reaches the 8,192-token limit scores zero. At round 128, this happens to 21% of held-out math answers in the two complete shared-state runs. We report the truncated share with the results.

# 2. Design

## 2.1 Question and hypotheses

The pre-registered main hypothesis is that, for Adam, shared-state training on math and puzzles learns math more slowly than math-only training. We measure the effect as the mean paired difference in math training success.

- The pre-registered window is rounds 1–64. A later amendment made rounds 1–128 the primary window.
- This intermediate report also uses a target horizon of 96 rounds, because some runs will not reach round 128 by the data cutoff.

A slowdown can have several causes: conflict between the math and puzzle gradients, a shared gradient clip, a shared optimizer state, or a lack of learning signal. For Adam, we predicted that a shared second moment makes the math update smaller by the factor √s, defined in Section 2.5.

This report covers Phase A of the study: the 1.7-billion-parameter model with thinking off. Later phases use thinking mode and a larger model.

## 2.2 Conditions and contrasts

- **Math-only.** Each update uses only math answers.
- **Shared-state.** Each update adds the math gradient and the puzzle gradient. One optimizer state serves both tasks. One global gradient clip at norm 1.0 applies to the sum.
- **Separate-state.** The tasks share the network but have separate optimizer states. Each task gradient is clipped on its own. The two task updates are added.

| Contrast | Definition | Question |
|---|---|---|
| interference | shared-state − math-only | Do puzzles slow math? |
| intervention | separate-state − shared-state | Do separate states remove the slowdown? |
| residual | separate-state − math-only | Is a slowdown left with separate states? |

We always compare runs with the same optimizer and seed. A negative interference means slower math with puzzles.

## 2.3 Model, data and training

**Model.** Qwen3-1.7B with thinking off. All runs start from the same weights.

**Data.**

- Math items come from Omni-MATH and AIME.
- Puzzle items come from four Reasoning Gym tasks at hard levels: word sorting, letter jumble, spelled-backward words and Caesar cipher.
- We use only hard items: the starting model solves each one in at most 5 of 64 answers.
- Each task has 64 training items and 64 held-out items.

**Rounds and updates.**

- A round samples 16 answers for each of 8 math items. The mixed conditions also sample 16 answers for each of 8 puzzle items.
- Four updates follow. Each update uses 2 items per task.
- A block of 8 rounds visits each training item once.
- A run has 128 rounds, which is 512 updates.

**GRPO objective.**

- The advantage of an answer is its reward minus the mean reward of its 16-answer group, divided by the group's standard deviation.
- A group in which all answers are right, or all are wrong, gives no gradient. We call a group with mixed outcomes **informative**.
- The loss uses the probability ratio against the round-start weights, clipped to [0.8, 1.2]. There is no KL penalty.
- The math and puzzle losses are added, not averaged.

**Decoding.** Temperature 1.0, top-p 1.0, and a limit of 8,192 new tokens. An answer that reaches the limit is **truncated** and scores zero.

**Precision.** Weights, gradients, optimizer states and updates are fp32. The forward and backward passes use bf16 autocast.

**Pairing.** Within a seed, every condition and optimizer sees the same math items in the same order with the same sampling seeds. All runs use one GPU type (NVIDIA L40S).

## 2.4 Optimizers and learning rates

All optimizers use weight decay 0, a constant learning rate, and gradient clipping at norm 1.0.

| Optimizer | Settings | Learning rate |
|---|---|---|
| Adam | betas (0.9, 0.999), eps 1e-8 | 2e-6 (reference) |
| SOAP | betas (0.9, 0.999), shampoo beta 0.95, basis refresh every 10 updates | 4e-6 |
| Muon | momentum 0.95, Nesterov, 5 Newton–Schulz steps\* | 1.2e-5 |

\*Muon scales each matrix update to the root-mean-square size of an AdamW update. It uses AdamW for the embedding, the output head and all 1-D tensors.

We did not choose the learning rates by reward. Short pilots on training items measured each optimizer's **policy drift**: the change of the model's log-probabilities on a fixed probe set. For each optimizer, we chose the stable rate whose drift is closest to that of Adam at 2e-6.

- **SOAP runs below matched drift.** At 4e-6, it moves the probe about 7 times less than the Adam reference. The next grid point (1.2e-5) was unstable.
- **Muon runs at the largest stable grid point.** The next point (3.6e-5) was unstable: puzzle success fell to near zero and answers grew longer.

## 2.5 Measures

**Training success** (primary outcome).

- This is the fraction of correct answers among the 128 math answers that start a round, before that round's updates.
- The same measure exists for puzzles in the mixed conditions.
- We show it per round in figures and as 16-round block means in tables.

**Paired effect on training success.**

- This is the mean, over rounds 1 to R, of the per-round difference between two paired runs, in percentage points.
- The 95% interval comes from a moving-block bootstrap over rounds (blocks of 8 rounds, 2,000 resamples) within one run pair. It shows round-to-round noise only, not seed-to-seed variation.
- A **seed mean** uses the same R for both seeds: the smaller of their shared rounds. Its interval comes from the average of the two seeds' bootstrap draws.
- We report no effect for fewer than 16 shared rounds.

**Held-out pass@1.**

- After rounds 16, 32, 48 and so on, we sample 16 answers for each of 64 held-out math items and 64 held-out puzzle items. Math-only runs are also evaluated on puzzles.
- We compare two runs **paired by item**: the mean, over the same 64 items, of the difference in per-item success rate.
- Its 95% interval is a bootstrap over items. It does not include seed-to-seed variation.
- Before training, the model scores 4.10% on held-out math (interval 2.7–5.8%) and 3.22% on held-out puzzles.

**Stall.** A stall is two adjacent 8-round blocks that meet two conditions:

- the shared-state run gains at most 2 points of math training success;
- it is at least 5 points below the math-only run in both blocks.

Two other threshold pairs (1 and 3 points; 3 and 7 points) test the sensitivity.

**Math part of the update.** In a shared-state run, each task has its own first-moment buffer, fed by that task's clipped gradient. Both buffers divide by the same shared denominator. Thus the math part and the puzzle part add up exactly to the update. This holds for Adam and SOAP. For Muon, the split is exact only on the AdamW tensors (18% of the weights).

**Relative math update size.** The norm of the math part of the shared-state update, divided by the norm of the update in the paired math-only run at the same step, averaged over 8-round blocks.

**Math share s (Adam).** We keep a separate running mean of the squared math gradient and of the squared puzzle gradient. s is the math sum divided by the total. The prediction for the relative math update size is √s.

**Clipping binds** when the gradient norm before clipping is above 1.0.

# 3. Data status

This draft uses training logs exported on 9 December at 20:28 UTC. The intermediate report will use a final cutoff on 11 December.

Some runs stopped and later resumed from a full fp32 checkpoint with the optimizer state. A resumed run repeats the rounds after its last checkpoint. We therefore use only the rounds up to that checkpoint. These are the **valid rounds**.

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

Bold = complete. Appendix C lists the SGD runs.

The jobs run in the order Adam, SOAP, Muon. We expect every Adam and SOAP run to reach round 96 by the cutoff, and both Muon separate-state runs to stay below round 96. The final intermediate report will mark every run below round 96. A same-seed repeat of one Adam math-only run, planned to measure GPU nondeterminism, has not started.

Few pairs reach the fixed windows yet. Where a window is not available, we report the effect over all rounds that both runs share ("shared rounds") and give R. Effects at different R are not directly comparable.

# 4. Adam

## 4.1 Optimization

![Adam: math and puzzle training success per round. Thin lines: per round; thick lines: 8-round trailing mean. Compare the orange (shared-state) and blue (math-only) lines.](build/figures/curves_adam.png){width=62%}

| Run | Rounds 1–16 | 17–32 | 33–48 | 49–64 | 113–128 |
|---|---|---|---|---|---|
| Math-only, seed 0 | 5.1 | 8.2 | 13.1 | 20.5\* | |
| Math-only, seed 1 | 5.5 | 11.1 | 17.8\* | | |
| Shared-state, seed 0 | 4.8 / 11.1 | 8.3 / 34.9 | 12.5 / 53.9 | 15.4 / 64.4 | |
| Shared-state, seed 1 | 4.9 / 9.8 | 7.3 / 25.8 | 9.2 / 41.6 | 12.9 / 54.1 | 29.7 / 78.8 |
| Separate-state, seed 0 | 5.6 / 13.4 | 7.1 / 34.9 | 15.2 / 50.5 | 16.8 / 56.5 | 24.8 / 64.7\* |

Table 1. Adam training success, % (math / puzzle). \*Incomplete block.

| Contrast | Seed | Shared rounds R | Effect (points) | 95% interval |
|---|---|---|---|---|
| interference | 0 | 63 | −1.66 | −3.55 to 0.19 |
| interference | 1 | 36 | −2.80 | −5.19 to 0.20 |
| interference | mean | 36 | −1.49 | −2.55 to 0.27 |
| intervention | 0 | 67 | +1.36 | −0.08 to 2.22 |
| residual | 0 | 63 | −0.52 | −1.86 to 1.04 |

Table 2. Adam paired effects on math training success. Over the 36 shared rounds of the seed mean, seed 0 is −0.17 and seed 1 is −2.80.

Math training success rises in all Adam runs. With puzzles, it is a little lower, but every interval includes zero. Over the first 36 rounds, almost all of the lag comes from seed 1. The stall rule flags no stall. Separate states give a small gain over the shared state (+1.36 points), and the interval just includes zero.

**Mechanism: a smaller math update.** Figure 2 shows the relative math update size.

- With a shared state, the math update is 0.51–0.68 of its math-only size in rounds 1–8, and 0.35–0.48 after round 8.
- The prediction √s is 0.32–0.37. After round 8, the measured size is 0.02–0.14 above the prediction.
- With separate states, the math update is 0.95–1.07 of its math-only size.

![Relative math update size per 8-round block (1 = the size in the paired math-only run). Black crosses: the prediction √s for Adam. The Adam curves stop at round 56, where the paired math-only runs end.](build/figures/norm_ratio.png){width=80%}

Two other causes were possible:

- **Shared clip.** Clipping binds on 79.0% of Adam shared-state updates, against 5.1% in math-only runs. These rates pool runs that cover different rounds. Adam divides by the root of the second moment, so a constant scale on the gradient cancels. The clip can change the update size only through its change from step to step. As pre-registered, we expect this effect to be smaller than the √s effect. The separate-state runs change both the state and the clip, so they cannot separate the two causes.
- **Gradient conflict.** The cosine between the math and puzzle gradients is about 0.004 before Adam's transform and about 0.0003 after it. These values cover the updates in which both tasks have a gradient. With 1.7 billion weights, near-zero cosines are expected even for related tasks. Thus this test is weak, and gradient conflict does not appear to be the cause.

![Gradient geometry and clipping per 8-round block, all optimizers. Top two rows: cosine between the math and puzzle gradients, before and after the optimizer's transform. Bottom row: share of updates in which clipping binds.](build/figures/mechanism.png){width=80%}

The math update is two to three times smaller with puzzles, but math training success falls by less than 3 points. We have not yet tested why a smaller update costs so little.

## 4.2 Generalization

| Seed | Contrast | Round | Held-out math (points) | Held-out puzzle (points) |
|---|---|---|---|---|
| 0 | shared − math-only | 16 | +3.9 (1.6 to 6.2) | +16.0 |
| 0 | shared − math-only | 32 | +2.5 (−0.5 to 5.4) | +27.7 |
| 0 | shared − math-only | 48 | +2.1 (−2.2 to 5.7) | +38.6 |
| 0 | separate − math-only | 48 | −1.9 (−5.6 to 1.5) | +37.4 |
| 1 | shared − math-only | 16 | −0.8 (−3.3 to 1.6) | +8.5 |
| 1 | shared − math-only | 32 | −2.4 (−6.1 to 0.7) | +16.4 |

Table 3. Adam held-out pass@1, paired by item (95% item interval). All puzzle intervals exclude zero.

On held-out math, the Adam conditions do not differ clearly. Seed 0 is higher with puzzles, and seed 1 is a little lower. After round 16, all intervals include zero. The math-only runs have evaluations only up to round 48 (seed 0) and round 32 (seed 1).

The models learn the puzzle tasks. With puzzles, held-out puzzle pass@1 reaches 31–52%. Without puzzles, it stays at 3–6%.

In the complete shared-state run (seed 1), held-out math rises from 4.1% to 12.2% at round 112 and is 10.4% at round 128. Over the same rounds, truncated answers rise from 17% to 21%. Longer answers can explain the last drop, but we have not tested this.

## 4.3 Cost

An Adam shared-state round takes 430–500 seconds, about twice the 220–230 seconds of a math-only round. A mixed round samples twice as many answers. Puzzle answers are shorter than math answers (about 1,050–1,310 tokens against 2,460–3,220). Appendix A gives the full cost table.

# 5. SOAP

## 5.1 Optimization

![SOAP: math and puzzle training success per round.](build/figures/curves_soap.png){width=62%}

| Run | Rounds 1–16 | 17–32 | 33–48 | 49–64 | 81–96 | 113–128 |
|---|---|---|---|---|---|---|
| Math-only, seed 0 | 4.3 | 9.7 | 16.4 | 22.2 | 37.1 | 42.2 |
| Math-only, seed 1 | 6.3 | 12.9 | 19.1 | 26.5 | | |
| Shared-state, seed 0 | 4.7 / 6.0 | 8.0 / 30.3 | 13.3 / 47.9 | 19.7 / 61.7 | 29.0 / 76.0 | 41.1 / 84.2 |
| Shared-state, seed 1 | 5.6 / 9.7 | 11.5 / 28.3 | 21.4 / 46.1 | | | |
| Separate-state, seed 0 | 5.5 / 10.0 | 11.5 / 38.8 | 20.6 / 59.3 | 27.2 / 66.8\* | | |
| Separate-state, seed 1 | 5.5 / 8.8 | 10.6 / 27.8 | 20.7 / 44.4\* | | | |

Table 4. SOAP training success, % (math / puzzle). \*Incomplete block.

| Contrast | Seed | R | Effect (points) | 95% interval |
|---|---|---|---|---|
| interference | 0 | 64 | −1.76 | −3.27 to −0.45 |
| interference | 0 | 96 | −3.46 | −5.21 to −1.63 |
| interference | 0 | 128 | −3.25 | −5.04 to −1.92 |
| interference | 1 | 48 | +0.05 | −2.02 to 1.48 |
| interference | mean | 48 | −0.72 | −2.11 to 0.16 |
| intervention | 0 | 63 | +4.87 | 2.79 to 6.97 |
| intervention | 1 | 43 | −0.42 | −1.44 to 0.38 |
| residual | 0 | 63 | +3.06 | 1.69 to 4.92 |
| residual | 1 | 43 | −0.76 | −2.38 to 0.11 |

Table 5. SOAP paired effects on math training success. Over the 48 shared rounds of the seed mean, seed 0 is −1.50 and seed 1 is +0.05.

For seed 0, math training success is lower with puzzles in every window, and every interval excludes zero.

- The gap is largest in rounds 81–96: 29.0% against 37.1%.
- By rounds 113–128, the two runs are close: 41.1% against 42.2%.
- The stall rule flags one stall in rounds 73–88. There, the shared-state run is 7.2 points below the math-only run at the deepest point. It recovers by round 104. The other thresholds do not flag it.

Seed 1 shows no lag over its 48 shared rounds. The two seeds disagree, and the intervals do not include seed variation.

For seed 0, separate states lift math training success above both the shared state (+4.87) and math-only (+3.06). For seed 1, they do not.

**Mechanism.**

- With a shared state, the relative math update size is 0.51–0.75. With separate states, it is 0.90–1.22 (Figure 2).
- The cosine between the task gradients after SOAP's transform is about zero (−0.0001).
- Clipping binds on 72.7% of shared-state updates, against 9.9% in math-only runs.

## 5.2 Generalization

| Seed | Contrast | Round | Held-out math (points) | Held-out puzzle (points) |
|---|---|---|---|---|
| 0 | shared − math-only | 16 | +1.2 (−1.2 to 3.0) | +10.2 |
| 0 | shared − math-only | 48 | +3.2 (0.9 to 5.8) | +27.1 |
| 0 | shared − math-only | 64 | +2.5 (0.0 to 5.4) | +32.7 |
| 0 | shared − math-only | 96 | +2.7 (0.5 to 5.0) | +42.2 |
| 0 | shared − math-only | 112 | +5.6 (2.4 to 8.7) | +44.8 |
| 0 | shared − math-only | 128 | +7.0 (3.5 to 10.5) | +44.3 |
| 0 | separate − math-only | 48 | +5.0 (2.8 to 7.4) | +33.0 |
| 1 | shared − math-only | 16 | −0.8 (−3.8 to 1.9) | +5.7 |
| 1 | shared − math-only | 48 | +3.7 (−0.7 to 7.5) | +23.3 |
| 1 | separate − math-only | 32 | −0.8 (−3.1 to 1.4) | +13.5 |

Table 6. SOAP held-out pass@1, paired by item (95% item interval). All puzzle intervals exclude zero.

On held-out math, SOAP with puzzles is ahead of SOAP without puzzles from round 48 on. For seed 0, the gap grows to 7.0 points at round 128: 15.4% with puzzles against 8.4% without. Early in training, there is no clear difference.

**The two measures disagree for SOAP seed 0.** With puzzles, math is learned more slowly on the training items, but held-out math is better. Section 7.1 discusses this.

Without puzzles, held-out puzzle pass@1 stays between 1.2% and 6.7%. With puzzles, it reaches 19–47%.

## 5.3 Cost

![SOAP: math training success against the total number of generated tokens (all tasks). At an equal number of tokens, the math-only runs are ahead.](build/figures/cost_tokens_soap.png){width=65%}

A full SOAP shared-state run takes about 24 GPU-hours, against 14 for math-only. At an equal number of generated tokens, math-only training reaches a higher math training success, because a mixed run spends part of its tokens on puzzles. Separate-state seed 0 comes close to math-only training. This view matches tokens, not GPU time. Per round, a SOAP mixed run costs 1.8 times the time of a math-only run but only 1.6 times the tokens. Thus the token view understates the cost of mixed training.

# 6. Muon

## 6.1 Optimization

![Muon: math and puzzle training success per round.](build/figures/curves_muon.png){width=62%}

| Run | Rounds 1–16 | 17–32 | 33–48 | 49–64 | 81–96 | 113–128 |
|---|---|---|---|---|---|---|
| Math-only, seed 0 | 7.1 | 9.5 | 8.3 | 9.5 | 5.0 | 6.6 |
| Math-only, seed 1 | 6.7 | 11.7 | 12.8 | 10.4 | 9.5 | 9.3 |
| Shared-state, seed 0 | 6.1 / 11.7 | 10.1 / 34.7 | 15.0 / 44.5 | 14.7 / 43.0 | 16.2 / 38.1 | 14.7 / 36.5\* |
| Shared-state, seed 1 | 9.0 / 17.1 | 16.2 / 48.6 | 17.2 / 52.3 | 17.9 / 48.5 | | |

Table 7. Muon training success, % (math / puzzle). \*Rounds 113–118 only.

| Contrast | Seed | R | Effect (points) | 95% interval |
|---|---|---|---|---|
| interference | 0 | 64 | +2.87 | 0.24 to 5.47 |
| interference | 1 | 64 | +4.66 | 2.97 to 6.79 |
| interference | mean | 64 | +3.77 | 2.18 to 5.38 |
| interference | 0 | 96 | +5.60 | 2.58 to 8.63 |
| interference | 0 | 118 | +7.12 | 4.38 to 10.28 |

Table 8. Muon paired effects on math training success. The separate-state runs have not started.

For Muon, math training success is higher with puzzles in both seeds. This result needs care, because Muon math-only training stops improving after 32–48 rounds. Two changes occur at the same time:

- **The math learning signal disappears.** For math-only seed 0, the share of updates with no math gradient rises from 31% in rounds 1–16 to 88% in rounds 97–112. Over the same rounds, the share of informative math groups falls from 41% to 6%. For seed 1, updates with no math gradient rise from 31% to 58%.
- **Answers get longer.** In math-only training, 2% of math training answers are truncated in rounds 1–16. The share reaches 59% in rounds 97–112 (seed 0) and 48% in rounds 81–96 (seed 1).

![Math learning signal per 16-round block. Top: share of updates with no math gradient. Bottom: share of informative math groups; the dash-dot line is the share expected from the starting model.](build/figures/signal.png){width=80%}

In Adam and SOAP, the share of updates with no math gradient shows no lasting rise. In a Muon shared-state run, the puzzle gradient still moves the weights when the math gradient is zero. This can explain why puzzles help Muon. Another explanation: the math-only reference is degraded, so any change helps. We have not tested either explanation.

**Mechanism.** For Muon, the cosine between the raw task gradients is about 0.01. Clipping binds on 55.9% of shared-state updates, against 5.3% in math-only runs. We do not show a relative math update size, because the split is exact only on 18% of the weights.

## 6.2 Generalization

| Seed | Contrast | Round | Held-out math (points) | Held-out puzzle (points) |
|---|---|---|---|---|
| 0 | shared − math-only | 16 | −3.0 (−6.2 to 0.4) | +10.0 |
| 0 | shared − math-only | 48 | +2.7 (0.5 to 5.0) | +21.7 |
| 0 | shared − math-only | 64 | +2.2 (0.1 to 4.7) | +19.5 |
| 0 | shared − math-only | 96 | +3.5 (1.1 to 6.4) | +21.4 |
| 0 | shared − math-only | 112 | +2.0 (0.8 to 3.3) | +22.2 |
| 1 | shared − math-only | 16 | −2.5 (−5.1 to −0.1) | +23.8 |
| 1 | shared − math-only | 48 | −2.1 (−4.5 to 0.3) | +22.0 |
| 1 | shared − math-only | 64 | 0.0 (−2.4 to 2.3) | +21.1 |

Table 9. Muon held-out pass@1, paired by item (95% item interval). All puzzle intervals exclude zero.

Muon improves held-out math only early.

- Both math-only seeds peak at round 16: 8.0% (interval 5.7–10.6%) and 7.6% (interval 5.0–10.6%).
- Seed 0 falls below the 4.1% starting level from round 48, and seed 1 from round 64. At round 128, they score 1.6% and 1.3%.
- At round 16, the shared-state runs are lower than the math-only runs. Later, seed 0 is higher with puzzles, while seed 1 is lower at round 48 and equal at round 64.

Truncation of held-out math answers rises and then falls. It peaks at 41–47% in the math-only runs and at 27–36% in the shared-state runs. For math-only seed 0, it falls from 44% at round 112 to 3% at round 128. The answers became shorter, but held-out math did not recover. Thus truncation alone does not explain Muon's low held-out math.

With puzzles, Muon reaches a held-out puzzle pass@1 of 26–38% at its best evaluation.

## 6.3 Cost

Muon rounds are the slowest:

- its math answers average 3,090–4,970 tokens;
- its puzzle answers average 2,000–2,290 tokens, about twice as long as Adam's.

A Muon math-only run takes 23–32 GPU-hours, against 14 for SOAP. A mixed round costs 1.0–1.5 times a math-only round, because the math-only answers are already long (Appendix A).

# 7. Comparison across optimizers

## 7.1 Does puzzle training slow math learning?

| | Adam | SOAP | Muon |
|---|---|---|---|
| Training success, interference (seed 0; seed 1) | −1.66 (R 63); −2.80 (R 36) | −3.25 (R 128); +0.05 (R 48) | +7.12 (R 118); +4.66 (R 64) |
| Held-out math at round 48, shared − math-only (seed 0; seed 1) | +2.1; n/a | +3.2; +3.7 | +2.7; −2.1 |
| Held-out puzzle at round 48, shared − math-only (seed 0; seed 1) | +38.6; n/a | +27.1; +23.3 | +21.7; +22.0 |

Table 10. Summary of the paired effects, in points. R is the number of shared rounds.

![Paired effects on math training success, with 95% round-bootstrap intervals. Points below zero mean slower math with puzzles. Shade marks the window: rounds 1–64 (light), 1–96 (mid), all shared rounds (dark).](build/figures/paired_effects.png){width=95%}

![Held-out pass@1 for math (top) and puzzles (middle), and the share of truncated held-out math answers (bottom), per run. Dotted line: before training.](build/figures/heldout.png){width=80%}

The two measures of math learning do not always agree:

- **Training success** is measured on the 64 training items. Here, puzzles cause a lag for SOAP seed 0, a small and uncertain lag for Adam, and a gain for Muon.
- **Held-out pass@1** is measured on 64 other items. Here, puzzles cause no consistent loss, and for SOAP seed 0 and Muon seed 0 they help.

One possible reason is that puzzle training changes general answer habits, such as format or length, which can help on new items. Another is that math-only training fits the training items more closely. Training success is the pre-registered primary outcome. We report both measures and do not choose between them.

## 7.2 Optimizer levels

Adam and SOAP improve held-out math. Muon improves it early and then loses the gain. At round 16, Muon math-only is higher than Adam and SOAP. From round 112 on, the gap to Adam and SOAP exceeds the largest difference between two seeds of one condition (5.4 points). Four facts limit this comparison:

- **The learning rates match policy drift, not reward.** Muon runs at the largest stable grid point, so a rate that is too small probably does not explain the gap. A different schedule or Muon variant could do better. We did not test this.
- **SOAP runs below matched drift.** It still reaches the highest held-out math (15.4% at round 128).
- **The length limit acts unequally over time.**
  - At round 64, 20–41% of Muon held-out math answers are truncated, against 3–11% for Adam and SOAP.
  - At round 128, the order reverses: 21% for the two complete Adam and SOAP shared-state runs, against 3% and 14% for the Muon math-only runs.
- **Few seeds and one learning rate per optimizer.**

# 8. Limitations

- **Incomplete data.** Many pairs have not reached the fixed windows. Effects over shared rounds use different horizons.
- **Few seeds.** Neither the round-bootstrap intervals nor the item intervals include seed-to-seed variation. With two seeds, we cannot estimate that variation well.
- **Resumed runs.** Some runs resumed from full fp32 checkpoints with their optimizer state. We never resume from bf16 weights or reset an optimizer state. GPU kernels are not deterministic, so a resumed run follows the same distribution, not the same path. The planned same-seed repeat will measure this.
- **Length limit.** Truncated answers score zero. Truncation changes during training at different rates for each optimizer. Thus pass@1 mixes skill and answer length.
- **Learning rates.** SOAP runs below matched drift. Muon runs one grid point below an unstable rate.
- **State and clip.** The separate-state condition changes both the optimizer state and the clip. The current data cannot separate their effects.
- **Scope.** All results are for Qwen3-1.7B with thinking off.
- **No tuning on held-out data.** Learning rates, decoding limits and puzzle difficulty came from training and development items only.

# 9. What the final update will add

- All pairs over rounds 1–64 and 1–128, or the longest available horizon, with both seeds.
- The Muon separate-state runs.
- The same-seed repeat, to measure GPU nondeterminism.
- The Adam √s test over all blocks.
- The common panel at round 128 for every run.
- Shadow optimizer states that replay each run's gradients under the other state and clip choices. They separate the effect of the shared state from the effect of the shared clip.

# Appendix A. Cost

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

Checkpoints hold fp32 weights, the optimizer state and diagnostic buffers. For Adam, a math-only checkpoint is 20.6 GB and a shared-state checkpoint is 41.9 GB, because it adds the per-task diagnostic buffers. A separate-state checkpoint is 42.9 GB.

# Appendix B. Common panel

The common panel is a fixed set of items that we did not screen for difficulty: 64 math items and 62 puzzle items. We evaluate it before training, at round 64 and at round 128.

- The panel shows performance on a typical, easier mix of items.
- Two planned Caesar-cipher items were removed as duplicates (same task and same normalised answer). One repeated an item of another item set, and one repeated another panel item.
- Before training, the model scores 13.3% on panel math (item interval 8.1–18.9%) and 3.7% on panel puzzles.

| Run | Round | Panel math % | Panel puzzle % |
|---|---|---|---|
| Adam shared-state, seeds 0; 1 | 64 | 24.4; 20.3 | 24.6; 21.0 |
| Adam separate-state, seed 0 | 64 | 19.4 | 20.1 |
| Adam shared-state, seed 1 | 128 | 23.9 | 26.6 |
| SOAP math-only, seeds 0; 1 | 64 | 18.6; 17.9 | 1.6; 4.2 |
| SOAP shared-state, seed 0 | 64 | 20.1 | 19.6 |
| SOAP math-only, seed 0 | 128 | 21.1 | 0.4 |
| SOAP shared-state, seed 0 | 128 | 23.1 | 27.0 |
| Muon math-only, seeds 0; 1 | 64 | 6.3; 10.5 | 5.0; 5.3 |
| Muon shared-state, seeds 0; 1 | 64 | 11.1; 15.2 | 9.5; 11.3 |
| Muon math-only, seeds 0; 1 | 128 | 5.3; 7.2 | 4.1; 3.5 |

Only four math-only/shared-state pairs have panel results yet: SOAP seed 0 at rounds 64 and 128, and Muon at round 64. Adam has no math-only panel result yet. The panel math differences for SOAP (1.5–2.0 points) are inside the panel's item noise. The Muon differences are larger (4.7–4.9 points). With puzzles, panel puzzle success rises to 10–27%.

# Appendix C. SGD (exploratory)

SGD with momentum (learning rate 2.5e-3) was in the original plan. We removed it from scope to give its compute to Adam, SOAP and Muon. We keep its data but draw no conclusions from it.

- One shared-state run is complete. Its held-out math fell from 5.4% at round 16 to 1.0% at round 128. Its held-out puzzle pass@1 rose to 32.9%.
- The math-only run stopped at round 111. By round 96, 75% of its held-out math answers reached the length limit.
- A second shared-state run stopped at round 80.

![SGD: math and puzzle training success per round (exploratory).](build/figures/curves_sgd.png){width=55%}

# Appendix D. Reproducibility

One build script makes all numbers, tables and figures. It reads the exported training logs and drops the rounds after each run's last checkpoint. Then it writes the tables and figures. It makes no network calls. From the study folder:

    python reports/intermediate/build/make_all.py --export <exported training logs>
    python reports/intermediate/build/test_analysis.py   # 11 tests

The PDF is built in `reports/intermediate/` with pandoc and XeLaTeX:

    pandoc report.md -o report.pdf --pdf-engine=xelatex \
        -H build/pdf-header.tex -V geometry:margin=1in -V mainfont="Helvetica Neue"

The exact environment and export path are in `reports/intermediate/build/README.md`. Per-run held-out pass@1 values with item intervals are in the build table `heldout.md`. The paired-by-item differences are in `heldout_paired.md`.
