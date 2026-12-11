# Do hard puzzles slow GRPO math learning?

**Intermediate report, Phase A: Qwen3-1.7B with thinking off.** Data cutoff: 11 December 2026, 06:47 UTC.

## 1. Summary

We train a small language model on hard math problems with GRPO, a reinforcement-learning method. We ask one question: if we add hard, unrelated puzzles to the same training, does the model learn math more slowly? We test three optimizers: Adam, SOAP and Muon. For each optimizer and seed, we compare three runs:

- **math-only:** math in every update;
- **shared-state:** math and puzzles, with one optimizer state for both tasks;
- **separate-state:** math and puzzles, with one optimizer state for each task.

In this report, "with puzzles" means the shared-state run, and "mixed runs" means both shared-state and separate-state runs. "Points" means percentage points.

This report is intermediate. All runs continue to 128 rounds, and a final update will follow. The headline numbers use rounds 1–96, the common horizon of this report. Four runs have not reached round 96 (Section 3). We have two seeds per condition.

**How we judge noise.** We trained one math-only Adam run twice with the same seed, data and code. We call the second run "the repeat". It differs from the original only by GPU nondeterminism. Over rounds 1–96, the repeat is 4.62 points above the original on math training success. On held-out math, the two differ by up to 4.3 points. We call a single-seed effect "beyond noise" only if it is larger than this gap for the same measure and horizon (Section 2.5).

1. **For Adam, puzzles go with slower math learning on the training items. The direction is the same on both seeds, but the size is not resolved.**
   - Over rounds 1–96, the shared-state runs are 2.39 points (seed 0) and 6.01 points (seed 1) below math-only.
   - Seed 0 is within the noise (4.62). Seed 1 is a little larger than the noise.
   - The pre-registered window (rounds 1–64) and the full run (rounds 1–128) give the same picture.
2. **For SOAP, the seeds disagree.** Over rounds 1–96, seed 0 is 3.46 points lower with puzzles. Over its 80 available rounds, seed 1 is 1.44 points higher. Both effects are within the noise.
3. **For Muon, puzzles go with faster math learning (+5.60 and +6.81 points).** Both effects are a little larger than the noise. But the Muon math-only runs stop improving after 32–48 rounds, and they lose much of their math learning signal. Thus they are a weak reference, and this result does not show that puzzles help.
4. **On held-out math, puzzles go with no loss at rounds 96 and 128.** At round 128, held-out math with puzzles is equal to or higher than math-only in the three complete Adam and SOAP pairs.

   | Pair | With puzzles | Math-only | Difference (item interval, Section 2.5) | Against noise (4.3) |
   |---|---|---|---|---|
   | Adam, seed 0 | 16.0% | 7.3% | +8.7 (4.5 to 13.2) | about twice the noise |
   | Adam, seed 1 | 10.4% | 10.2% | +0.2 (−3.3 to 4.0) | within |
   | SOAP, seed 0 | 15.4% | 8.4% | +7.0 (3.5 to 10.5) | a little larger |

   Earlier in training, some pairs were lower with puzzles: Adam seed 1 at round 48 (−4.7 points, a little larger than the noise) and round 64 (−3.3), and both Muon seeds at round 16 (−3.0 and −2.5, within noise).
5. **The models learn the puzzles.** At round 128, held-out puzzle pass@1 is 46.9–52.0% in the Adam and SOAP shared-state runs, and 2.3–4.4% in the Adam and SOAP math-only runs (1.5% in the repeat). Before training, it is 3.2%. Muon learns the puzzles less well: 15.0% (seed 0, round 128) and 30.5% (seed 1, round 112). On the training puzzles, the three Adam and SOAP shared-state runs that reached round 128 rise from 6–11% in rounds 1–16 to 78–84% in rounds 113–128.
6. **For Adam, the math part of the shared-state update is smaller than the math-only update, close to the prediction early in training.** In rounds 9–64, it is 0.35–0.48 of the math-only size, two to three times smaller. The pre-registered prediction, √s (s = the math share of Adam's second moment, Section 2.5), is 0.32–0.36. Later, the measured size rises to 0.48–0.70 and moves further above the prediction. Math training success is only a few points lower, although the math update is much smaller.
7. **Separate optimizer states give no consistent result.** They are above shared-state by a little more than the noise for Adam seed 1 (+6.97, rounds 1–80) and SOAP seed 0 (+5.59, rounds 1–96). They are not above shared-state for Adam seed 0 or SOAP seed 1. With separate states, puzzle training success is lower in five of six pairs (not SOAP seed 1). This condition is exploratory.

## 2. Design

### 2.1 Question and hypotheses

The pre-registered main hypothesis is about Adam. It states that shared-state training on math and puzzles learns math more slowly than math-only training. We measure the effect as the mean paired difference in math training success.

- The pre-registered window is rounds 1–64.
- A later amendment extended all runs to 128 rounds and made rounds 1–128 the primary window.
- A further amendment asked for this intermediate report with a common horizon of 96 rounds, because some runs could not reach round 128 by the data cutoff.

A slowdown can have several causes: conflict between the math and puzzle gradients, a shared gradient clip, a shared optimizer state, or a lack of learning signal. For Adam, we predicted that a shared second moment makes the math update smaller by the factor √s (Section 2.5).

This report covers Phase A of the study: the 1.7-billion-parameter model with thinking off. "Thinking off" means that the model answers without a separate reasoning trace. Later phases use thinking mode and a larger model.

### 2.2 Conditions and contrasts

- **Math-only.** Each update uses only math answers.
- **Shared-state.** Each update adds the math gradient and the puzzle gradient. One optimizer state serves both tasks. One global gradient clip at norm 1.0 applies to the sum.
- **Separate-state.** The tasks share the network but have separate optimizer states. Each task gradient is clipped on its own. The two task updates are added.

| Contrast | Definition | Question |
|---|---|---|
| interference | shared-state − math-only | Do puzzles slow math? |
| intervention | separate-state − shared-state | Do separate states remove the slowdown? |
| residual | separate-state − math-only | Is a slowdown left with separate states? |

We always compare runs with the same optimizer and seed. A negative interference means slower math with puzzles. We have no puzzle-only runs, so we cannot say whether math slows puzzle learning.

### 2.3 Model, data and training

**Model.** Qwen3-1.7B with thinking off. All runs start from the same weights.

**Data.**

- Math items come from Omni-MATH and AIME.
- Puzzle items come from four Reasoning Gym tasks at hard levels: word sorting, letter jumble, spelled-backward words and Caesar cipher.
- We use only hard items: the starting model solves each one in at most 5 of 64 answers.
- Each task has 64 training items and 64 held-out items. We chose all settings on training items and on separate development items, never on held-out items.

**Rounds and updates.**

- A round samples 16 answers for each of 8 math items. The mixed runs also sample 16 answers for each of 8 puzzle items.
- Four updates follow. Each update uses 2 items per task.
- An 8-round block visits each training item once.
- A run has 128 rounds, which is 512 updates.

**GRPO objective.**

- The advantage of an answer is its reward minus the mean reward of its 16-answer group, divided by the group's standard deviation.
- A group in which all answers are right, or all are wrong, gives no gradient. We call a group with mixed outcomes **informative**.
- The loss uses the probability ratio against the round-start weights, clipped to [0.8, 1.2]. There is no KL penalty.
- The math and puzzle losses are added, not averaged.

**Decoding.** Temperature 1.0, top-p 1.0, and a limit of 8,192 new tokens. An answer that reaches this limit is **truncated** and scores zero.

**Precision.** Weights, gradients, optimizer states and updates are fp32. The forward and backward passes use bf16 autocast.

**Pairing.** Within a seed, every condition and optimizer sees the same math items in the same order with the same sampling seeds. All runs use one GPU type (NVIDIA L40S).

### 2.4 Optimizers and learning rates

All optimizers use weight decay 0, a constant learning rate, and gradient clipping at norm 1.0.

| Optimizer | Settings | Learning rate |
|---|---|---|
| Adam | betas (0.9, 0.999), eps 1e-8 | 2e-6 (reference) |
| SOAP | betas (0.9, 0.999), shampoo beta 0.95, basis refresh every 10 updates | 4e-6 |
| Muon | momentum 0.95, Nesterov, 5 Newton–Schulz steps\* | 1.2e-5 |

\*Muon scales each matrix update to the root-mean-square size of an AdamW update. It uses AdamW for the embedding, the output head and all 1-D tensors.

We did not choose the learning rates by reward. We ran short pilots on training items. Each pilot measured the optimizer's **policy drift**: the change of the model's log-probabilities on a fixed probe set. For each optimizer, we chose the stable rate whose drift is closest to that of Adam at 2e-6. The facts below come from these pilots, not from the runs in this report.

- **SOAP runs below matched drift.** At 4e-6, it moves the probe about 7 times less than the Adam reference. The next grid point (1.2e-5) was unstable.
- **Muon runs at the largest stable grid point.** At the next point (3.6e-5), puzzle success fell to near zero and answers grew longer.

### 2.5 Measures

**Training success** (primary outcome). Each round starts with 128 math answers, sampled before the round's updates. Training success is the fraction of these answers that are correct. The same measure exists for puzzles in the mixed runs. Tables show 16-round block means.

**Paired effect on training success.** For each round, we take the difference in training success between two paired runs. The paired effect is the mean of this difference over rounds 1 to R.

**Round interval.** This is a 95% moving-block bootstrap over rounds (8-round blocks, 2,000 resamples) within one run pair. It shows round-to-round noise only. It does not include GPU nondeterminism or seed-to-seed variation. The repeat (below) differs from its original by 4.62 points over rounds 1–96, and their round interval (3.09 to 5.97) excludes zero. Thus a round interval that excludes zero does not show an effect. We show these intervals, but we do not use them to judge effects.

**Noise reference and noise rule.** One math-only Adam run was repeated with the same seed, items, code and GPU type. Only GPU nondeterminism differs. We call the second copy "the repeat". It is above the original in every 16-round block. Its gaps are:

| Measure | Gap of the repeat over the original |
|---|---|
| Training success, rounds 1–64 / 1–96 / 1–128 | +3.98 / +4.62 / +4.85 points |
| Training success, single 16-round blocks | +1.2 to +7.7 points |
| Held-out math, any evaluation round | −1.8 to +4.3 points |
| Common panel math (Appendix B), round 128 | +6.4 points |

We use one rule. A single-seed effect is **beyond noise** only if its size is larger than the repeat's gap for the same measure and horizon. For a horizon shorter than a listed window, we use the gap of the next longer window (rounds 1–47: 3.98; rounds 1–80: 4.62). For held-out math, we use the largest gap at any round (4.3). For one 16-round block, we use 7.7. Stall depths are 8-round gaps; we compare them with 7.7. We have no gap for puzzles. The repeat changes held-out puzzle pass@1 by at most 2.8 points, so we treat puzzle effects above 10 points as far beyond noise. We say "a little larger" when the effect is less than twice the gap. The repeat is one pair of Adam math-only runs. We apply it to SOAP, Muon and the mixed runs as an assumption.

**Held-out pass@1.**

- After rounds 16, 32, 48 and so on, we sample 16 answers for each of 64 held-out math items and 64 held-out puzzle items. Pass@1 is the mean success over these answers. Math-only runs are also evaluated on puzzles.
- We compare two runs **paired by item**: the mean, over the same 64 items, of the difference in per-item success rate.
- **Item interval.** This is a 95% bootstrap over items. It does not include GPU nondeterminism or seed-to-seed variation.
- Before training, the model scores 4.10% on held-out math and 3.22% on held-out puzzles.

**Stall.** A stall is two adjacent 8-round blocks that meet two conditions:

- the shared-state run gains at most 2 points of math training success;
- it is at least 5 points below the math-only run in both blocks.

The **depth** is the largest gap in any stall. **Recovery** is the first 8-round block after the first stall with a gap below 5 points. Two other threshold pairs (1 and 3 points; 3 and 7 points) test the sensitivity.

**Math part of the update.** In a shared-state run, we keep one diagnostic first-moment buffer for each task, fed by that task's part of the clipped gradient. Both buffers divide by the same shared denominator, so the math part and the puzzle part add up exactly to the update. These buffers do not change training. The split is exact for Adam and SOAP. For Muon, it is exact only on the AdamW tensors (18% of the weights).

**Relative math update size.** We divide the norm of the math part of the shared-state update by the norm of the paired math-only update at the same update. We average this ratio over 8-round blocks.

**Math share s (Adam).** We keep a separate running mean of the squared math gradient and of the squared puzzle gradient, summed over all weights. s is the math sum divided by the total. Adam divides each weight's update by the root of its second moment. If puzzles add to the second moment, the math part becomes smaller by about √s. Here, s is about 0.10–0.28.

**Clipping binds** when the gradient norm before clipping is above 1.0.

## 3. Data status

| Optimizer | Condition | Seed 0: rounds (last held-out evaluation) | Seed 1: rounds (last held-out evaluation) |
|---|---|---|---|
| Adam | math-only | **128** | **128** |
| Adam | shared-state | **128** | **128** |
| Adam | separate-state | **128** | 80 (80)† |
| SOAP | math-only | **128** | **128** |
| SOAP | shared-state | **128** | 80 (80)† |
| SOAP | separate-state | **128** | 96 (96)† |
| Muon | math-only | **128** | **128** |
| Muon | shared-state | **128** | 127 (112) |
| Muon | separate-state | 47 (32) | 47 (32) |

Bold = complete. The Adam repeat is complete (128 rounds). Appendix C lists the SGD runs.

**Runs below the round-96 horizon.** Adam separate-state seed 1 and SOAP shared-state seed 1 end at round 80. Both Muon separate-state runs end at round 47. For these pairs, we report effects over the rounds that both runs have, and we give R.

**† Three runs come from an archived attempt.** A storage failure on the cluster stopped these runs during a checkpoint write, after their data for the last round were saved. The run then went on from an earlier checkpoint. Its new attempt could not reach the same round before the cutoff. In this case, a rule fixed before we saw any later results tells us to use the archived attempt. The new attempts continue, and the final update will use them.

| Run | Rounds used | What stopped the attempt | How the run went on |
|---|---|---|---|
| SOAP separate-state, seed 1 | 1–96 | its first checkpoint write, at round 96 (earlier writes were skipped for lack of disk space) | restarted from round 1 |
| SOAP shared-state, seed 1 | 1–80 | the round-80 checkpoint write | resumed from round 48 |
| Adam separate-state, seed 1 | 1–80 | the round-80 checkpoint write | resumed from round 64 |

These details come from the run records, not from the build tables.

**Resumed runs.** Some runs resumed from full fp32 checkpoints with their optimizer state. We never resume from bf16 weights, and we never reset an optimizer state. A resumed run runs again the rounds after its last checkpoint. We use only the second run of these rounds. Because of GPU nondeterminism, the second run follows the same distribution as the first, not the same path.

## 4. Adam

### 4.1 Optimization

![Figure 1. Adam: math and puzzle training success per round. Thin lines: per round; thick lines: 8-round trailing mean.](build/figures/curves_adam.png)

| Run | 1–16 | 17–32 | 33–48 | 49–64 | 65–80 | 81–96 | 97–112 | 113–128 |
|---|---|---|---|---|---|---|---|---|
| Math-only, seed 0 | 5.1 | 8.2 | 13.1 | 20.6 | 25.2 | 27.6 | 30.6 | 36.2 |
| Math-only, seed 0 (repeat) | 6.3 | 12.1 | 19.8 | 24.7 | 29.4 | 35.3 | 37.5 | 40.3 |
| Math-only, seed 1 | 5.5 | 11.1 | 17.7 | 23.8 | 26.8 | 26.9 | 29.9 | 30.6 |
| Shared-state, seed 0 | 4.8 / 11.1 | 8.3 / 34.9 | 12.5 / 53.9 | 15.4 / 64.4 | 19.2 / 70.5 | 25.3 / 72.2 | 27.1 / 72.9 | 29.7 / 77.9 |
| Shared-state, seed 1 | 4.9 / 9.8 | 7.3 / 25.8 | 9.2 / 41.6 | 12.9 / 54.1 | 18.9 / 63.5 | 22.4 / 71.8 | 26.3 / 77.6 | 29.7 / 78.8 |
| Separate-state, seed 0 | 5.6 / 13.4 | 7.1 / 34.9 | 15.2 / 50.5 | 16.8 / 56.5 | 22.6 / 61.9 | 21.7 / 60.5 | 20.2 / 66.2 | 24.2 / 64.7 |
| Separate-state, seed 1† | 5.8 / 10.4 | 12.7 / 29.2 | 18.0 / 50.0 | 24.7 / 59.1 | 27.1 / 56.1 | — | — | — |

Table 1. Adam training success per 16-round block, % (math / puzzle). † Archived attempt. — = no data yet.

| Contrast | Seed | R | Effect (points) | Round interval | Noise gap | Against noise |
|---|---|---|---|---|---|---|
| interference | 0 | 64 | −1.51 | −3.46 to 0.16 | 3.98 | within |
| interference | 1 | 64 | −5.92 | −8.69 to −2.87 | 3.98 | a little larger |
| interference | 0 | 96 | −2.39 | −4.26 to −0.79 | 4.62 | within |
| interference | 1 | 96 | −6.01 | −8.47 to −4.04 | 4.62 | a little larger |
| interference | 0 | 128 | −3.03 | −4.68 to −1.37 | 4.85 | within |
| interference | 1 | 128 | −5.08 | −7.30 to −3.41 | 4.85 | a little larger |
| intervention | 0 | 128 | −1.11 | −2.84 to 0.91 | 4.85 | within |
| intervention | 1† | 80 | +6.97 | 4.60 to 9.39 | 4.62 | a little larger |
| residual | 0 | 128 | −4.14 | −6.20 to −1.71 | 4.85 | within |
| residual | 1† | 80 | +0.66 | −0.89 to 1.50 | 4.62 | within |

Table 2. Adam paired effects on math training success. † Archived attempt.

**Puzzles go with slower math on both seeds, but only seed 1 is beyond noise.** On every horizon, both seeds are below math-only. Seed 0 is always within the noise. Seed 1 is a little larger than the noise on every horizon. Thus the direction agrees across seeds, but the size is not resolved.

**The gap does not close in the same way on both seeds.** In rounds 81–96, 97–112 and 113–128, shared-state trails math-only by 2.3, 3.5 and 6.5 points on seed 0, and by 4.5, 3.6 and 0.9 points on seed 1. Single 16-round blocks of the repeat and its original differ by up to 7.7 points, so these block gaps are within noise.

**Stalls.** The stall rule flags stalls on both seeds.

- Seed 0: stalls start at rounds 49, 65 and 113. The depth is 7.0 points. The first recovery is in rounds 81–88, but a new stall starts at round 113.
- Seed 1: stalls start at rounds 25, 41 and 73. The depth is 10.2 points. The first recovery is in rounds 89–96.
- Sensitivity: the 1/3 rule also flags both seeds. The 3/7 rule flags seed 1 only.
- Only the seed-1 depth (10.2) is larger than the largest 16-round block gap of the repeat (7.7).

**Separate states give no consistent difference.** For seed 1, separate states are 6.97 points above shared-state over rounds 1–80, and equal to math-only. For seed 0, they are 1.11 points below shared-state and 4.14 points below math-only over rounds 1–128. Both seed-0 effects are within noise. The seeds disagree.

**Puzzles.** Puzzle training success rises fastest in the shared-state runs: from 10–11% in rounds 1–16 to 78–79% in rounds 113–128. With separate states, it is lower: 64.7% for seed 0 in rounds 113–128.

**Update size: the math part is smaller.** Figure 2 shows the relative math update size.

- With a shared state, the math update is 0.51–0.68 of its math-only size in rounds 1–8.
- In rounds 9–64, it is 0.35–0.48, two to three times smaller. The prediction √s is 0.32–0.36. The measured size is 0.01–0.14 above it.
- In rounds 65–128, it rises to 0.48–0.70, 1.4–2 times smaller. √s rises to 0.35–0.53. The measured size is now 0.09–0.25 above the prediction.
- With separate states, the math update is 0.90–1.22 of its math-only size.

![Figure 2. Relative math update size per 8-round block (1 = the size in the paired math-only run). Black crosses: the prediction √s for Adam.](build/figures/norm_ratio.png)

Two other causes were possible:

- **Shared clip.** Clipping binds on 78.4% of Adam shared-state updates, against 8.2% in math-only runs. Adam divides by the root of the second moment, so a constant scale on the gradient cancels. Thus the clip changes the update size only when its scale changes from one update to the next. The separate-state runs change both the state and the clip. Thus they cannot separate the two causes.
- **Gradient conflict (Figure 3).** The cosine between the math and puzzle gradients is about 0.005 before Adam's transform and about 0.0004 after it. These values cover the updates in which both tasks have a gradient. With 1.7 billion weights, near-zero cosines are expected even for related tasks. Thus this test is weak. It gives no sign of gradient conflict.

![Figure 3. Gradient geometry and clipping per 8-round block, all optimizers. Top two rows: cosine between the math and puzzle gradients, before and after the optimizer's transform. Bottom row: share of updates in which clipping binds.](build/figures/mechanism.png)

The math update is much smaller with puzzles, but math training success is only a few points lower. We have not yet tested why math training success changes so little.

### 4.2 Generalization

| Seed | Contrast | Round 16 | Round 64 | Round 96 | Round 128 |
|---|---|---|---|---|---|
| 0 | shared-state − math-only | +3.9 (1.6 to 6.2) / +16.0 | +4.8 (0.1 to 9.2) / +35.1 | +8.9 (4.4 to 13.6) / +47.2 | +8.7 (4.5 to 13.2) / +48.7 |
| 0 | separate-state − math-only | +0.5 (−1.3 to 2.2) / +16.2 | −1.3 (−4.8 to 2.1) / +38.1 | −0.7 (−2.7 to 1.2) / +39.3 | +1.8 (−0.8 to 4.3) / +40.1 |
| 1 | shared-state − math-only | −0.8 (−3.3 to 1.6) / +8.5 | −3.3 (−6.7 to 0.1) / +34.8 | +1.1 (−1.7 to 4.0) / +43.8 | +0.2 (−3.3 to 4.0) / +47.4 |
| 1 | separate-state − math-only† | −0.3 (−2.3 to 1.9) / +6.8 | −0.7 (−4.1 to 3.0) / +33.7 | — | — |

Table 3. Adam held-out pass@1, paired by item: math difference in points (item interval) / puzzle difference in points. All puzzle item intervals exclude zero. † Archived attempt; at round 80: −0.5 (−4.3 to 3.4) / +29.9.

**Held-out math is not lower with puzzles at the end of training.** For seed 0, the shared-state run is ahead by 8.7 points at round 128 (16.0% against 7.3%). This is about twice the held-out noise (4.3). For seed 1, the two runs are equal at round 128 (10.4% against 10.2%). At round 64, seed 0 is +4.8, a little larger than the noise. Seed 1 was lower with puzzles in the middle of training: −4.7 points at round 48 (a little larger than the noise) and −3.3 points at round 64 (within noise). Separate states give no held-out difference beyond noise on either seed.

**Puzzles.** At round 128, held-out puzzle pass@1 is 52.0% (seed 0) and 51.8% (seed 1) with a shared state, and 43.4% (seed 0) with separate states. Math-only runs score 3.2% and 4.4%.

**Truncation.** Answer length depends strongly on the training path, even within one seed. At round 128, 21–23% of held-out math answers are truncated in the shared-state runs and 22–28% in the math-only runs. The repeat truncates only 5%, against 22% for its original.

### 4.3 Cost

| Condition | Seconds per round | Tokens per round | Math / puzzle tokens per answer | GPU-hours |
|---|---|---|---|---|
| Math-only (incl. repeat) | 265–403 | 337,638–484,273 | 2,638–3,783 / — | 13.7–23.3 (128 rounds) |
| Shared-state | 498–558 | 564,204–645,656 | 3,183–3,651 / 1,225–1,393 | 25.9–29.1 (128 rounds) |
| Separate-state, seed 0 | 491 | 580,661 | 3,232 / 1,304 | 25.8 (128 rounds) |

Table 4. Adam cost. GPU-hours count training rounds and held-out evaluation, not start-up or checkpoint time.

A mixed round samples twice as many answers. A shared-state round takes 1.2–1.7 times the time of a math-only round, because puzzle answers are shorter than math answers.

![Figure 4. Adam: math training success against the total number of generated tokens (all tasks).](build/figures/cost_tokens_adam.png)

At an equal number of generated tokens, the math-only runs reach a higher math training success, because a mixed run spends part of its tokens on puzzles.

## 5. SOAP

### 5.1 Optimization

![Figure 5. SOAP: math and puzzle training success per round.](build/figures/curves_soap.png)

| Run | 1–16 | 17–32 | 33–48 | 49–64 | 65–80 | 81–96 | 97–112 | 113–128 |
|---|---|---|---|---|---|---|---|---|
| Math-only, seed 0 | 4.3 | 9.7 | 16.4 | 22.2 | 30.5 | 37.1 | 39.7 | 42.2 |
| Math-only, seed 1 | 6.3 | 12.9 | 19.1 | 26.5 | 31.2 | 35.5 | 39.4 | 42.6 |
| Shared-state, seed 0 | 4.7 / 6.0 | 8.0 / 30.3 | 13.3 / 47.9 | 19.7 / 61.7 | 24.9 / 68.7 | 29.0 / 76.0 | 35.6 / 79.9 | 41.1 / 84.2 |
| Shared-state, seed 1† | 5.6 / 9.7 | 11.5 / 28.3 | 21.4 / 46.1 | 29.8 / 52.1 | 34.9 / 55.1 | — | — | — |
| Separate-state, seed 0 | 5.5 / 10.0 | 11.5 / 38.8 | 20.6 / 59.3 | 27.4 / 67.0 | 31.8 / 70.0 | 36.2 / 72.4 | 40.5 / 74.3 | 41.2 / 74.1 |
| Separate-state, seed 1† | 5.5 / 8.8 | 10.6 / 27.8 | 20.3 / 45.7 | 30.5 / 58.9 | 33.1 / 63.4 | 36.5 / 70.1 | — | — |

Table 5. SOAP training success per 16-round block, % (math / puzzle). † Archived attempt. — = no data yet.

| Contrast | Seed | R | Effect (points) | Round interval | Noise gap | Against noise |
|---|---|---|---|---|---|---|
| interference | 0 | 64 | −1.76 | −3.27 to −0.45 | 3.98 | within |
| interference | 1† | 64 | +0.87 | −1.09 to 1.95 | 3.98 | within |
| interference | 0 | 96 | −3.46 | −5.21 to −1.63 | 4.62 | within |
| interference | 1† | 80 | +1.44 | −0.13 to 3.55 | 4.62 | within |
| interference | 0 | 128 | −3.25 | −5.04 to −1.92 | 4.85 | within |
| intervention | 0 | 96 | +5.59 | 4.07 to 7.45 | 4.62 | a little larger |
| intervention | 0 | 128 | +4.83 | 3.19 to 6.71 | 4.85 | within |
| intervention | 1† | 80 | −0.63 | −1.58 to 0.21 | 4.62 | within |
| residual | 0 | 128 | +1.57 | −0.27 to 3.30 | 4.85 | within |
| residual | 1† | 96 | +0.83 | −0.60 to 2.10 | 4.62 | within |

Table 6. SOAP paired effects on math training success. † Archived attempt.

**The seeds disagree, and both effects are within noise.** For seed 0, math training success is lower with puzzles on every horizon (−3.46 points over rounds 1–96). For seed 1, it is higher over its 80 available rounds (+1.44 points). Shared-state seed 1 is ahead of math-only in rounds 49–64 (+3.3) and 65–80 (+3.7). We have no SOAP repeat, so the noise rule uses the Adam repeat.

**For seed 0, the gap opens and then closes.** Shared-state trails math-only by 8.1 points in rounds 81–96, by 4.1 points in rounds 97–112 and by 1.1 points in rounds 113–128. The 8.1-point block gap is a little larger than the largest block gap between the repeat and its original (7.7). The stall rule flags one stall in rounds 73–88, 7.2 points deep, with recovery in rounds 97–104. The other thresholds do not flag it. No stall is flagged for seed 1.

**Separate states are a little above shared-state for seed 0, but only to round 96.** For seed 0, separate states are 5.59 points above shared-state over rounds 1–96, a little larger than the noise. Over rounds 1–128, the gain (+4.83) is within noise. Separate-state seed 0 is close to math-only (+1.57 over rounds 1–128). For seed 1, separate states make no difference.

**Puzzles.** Shared-state seed 0 reaches the highest puzzle training success in the study: 84.2% in rounds 113–128. With separate states, seed 0 is lower: 74.1%.

**Mechanism.**

- With a shared state, the relative math update size is 0.51–0.75. With separate states, it is 0.83–1.22 (Figure 2).
- The cosine between the task gradients after SOAP's transform is about zero (below 0.0001 in size).
- Clipping binds on 66.8% of shared-state updates, against 11.9% in math-only runs.

### 5.2 Generalization

| Seed | Contrast | Round 16 | Round 64 | Round 96 | Round 128 |
|---|---|---|---|---|---|
| 0 | shared-state − math-only | +1.2 (−1.2 to 3.0) / +10.2 | +2.5 (0.0 to 5.4) / +32.7 | +2.7 (0.5 to 5.0) / +42.2 | +7.0 (3.5 to 10.5) / +44.3 |
| 0 | separate-state − math-only | +0.8 (−1.9 to 3.2) / +9.8 | +3.4 (0.8 to 6.2) / +39.6 | +6.1 (2.3 to 10.0) / +41.2 | +4.0 (0.9 to 7.4) / +42.9 |
| 1 | shared-state − math-only† | −0.8 (−3.8 to 1.9) / +5.7 | +3.5 (−0.8 to 7.6) / +29.0 | — | — |
| 1 | separate-state − math-only† | −2.1 (−4.4 to 0.2) / +4.8 | +0.5 (−2.1 to 3.2) / +27.9 | +1.0 (−1.7 to 3.7) / +38.1 | — |

Table 7. SOAP held-out pass@1, paired by item: math difference in points (item interval) / puzzle difference in points. All puzzle item intervals exclude zero. † Archived attempt. Shared-state seed 1 at round 80: +5.1 (0.5 to 9.3) / +30.2.

**Held-out math is equal or higher with puzzles.** For seed 0, the shared-state run reaches 15.4% at round 128, against 8.4% for math-only (+7.0 points, a little larger than the noise). Separate states reach 12.4% (+4.0, within noise). For seed 1, the shared-state run is 5.1 points ahead at round 80 (a little larger than the noise).

**The two measures disagree for SOAP seed 0.** With puzzles, math is learned more slowly on the training items, but held-out math is better. Section 7.1 discusses this.

**Puzzles.** At round 128, held-out puzzle pass@1 for seed 0 is 46.9% with a shared state and 45.4% with separate states. Math-only runs stay between 1.2% and 6.7% at every evaluation.

### 5.3 Cost

| Condition | Seconds per round | Tokens per round | Math / puzzle tokens per answer | GPU-hours (128 rounds) |
|---|---|---|---|---|
| Math-only | 273–309 | 314,641–357,182 | 2,458–2,790 / — | 14.2–16.3 |
| Shared-state, seed 0 | 503 | 507,410 | 3,225 / 739 | 24.4 |
| Separate-state, seed 0 | 623 | 610,554 | 3,795 / 975 | 31.0 |

Table 8. SOAP cost, complete runs. GPU-hours count training rounds and held-out evaluation.

A SOAP mixed round takes 1.8–2.3 times the time of a math-only round. This ratio is larger than for Adam. We have not analysed where the extra time goes. SOAP math-only runs generate the fewest tokens per round in the study. The puzzle answers of the shared-state seed-1 run are much longer than those of seed 0 (2,062 against 739 tokens; Appendix A).

## 6. Muon

### 6.1 Optimization

![Figure 6. Muon: math and puzzle training success per round.](build/figures/curves_muon.png)

| Run | 1–16 | 17–32 | 33–48 | 49–64 | 65–80 | 81–96 | 97–112 | 113–128 |
|---|---|---|---|---|---|---|---|---|
| Math-only, seed 0 | 7.1 | 9.5 | 8.3 | 9.5 | 5.9 | 5.0 | 3.1 | 6.6 |
| Math-only, seed 1 | 6.7 | 11.7 | 12.8 | 10.4 | 8.6 | 9.5 | 8.0 | 9.3 |
| Shared-state, seed 0 | 6.1 / 11.7 | 10.1 / 34.7 | 15.0 / 44.5 | 14.7 / 43.0 | 16.7 / 41.8 | 16.2 / 38.1 | 18.4 / 41.1 | 14.1 / 34.2 |
| Shared-state, seed 1 | 9.0 / 17.1 | 16.2 / 48.6 | 17.2 / 52.3 | 17.9 / 48.5 | 20.7 / 58.3 | 19.6 / 59.1 | 17.5 / 56.2 | 13.3 / 50.4\* |
| Separate-state, seed 0 | 5.1 / 14.9 | 10.8 / 25.1 | 11.1 / 29.2\* | — | — | — | — | — |
| Separate-state, seed 1 | 7.2 / 13.3 | 14.4 / 31.2 | 16.4 / 37.6\* | — | — | — | — | — |

Table 9. Muon training success per 16-round block, % (math / puzzle). \*Incomplete block (rounds 113–127, or 33–47). — = no data yet.

| Contrast | Seed | R | Effect (points) | Round interval | Noise gap | Against noise |
|---|---|---|---|---|---|---|
| interference | 0 | 64 | +2.87 | 0.24 to 5.47 | 3.98 | within |
| interference | 1 | 64 | +4.66 | 2.97 to 6.79 | 3.98 | a little larger |
| interference | 0 | 96 | +5.60 | 2.58 to 8.63 | 4.62 | a little larger |
| interference | 1 | 96 | +6.81 | 4.83 to 9.25 | 4.62 | a little larger |
| interference | 0 | 128 | +7.04 | 4.48 to 10.10 | 4.85 | a little larger |
| interference | 1 | 127 | +6.88 | 5.18 to 8.98 | 4.85 | a little larger |
| intervention | 0 | 47 | −1.11 | −1.91 to 0.32 | 3.98 | within |
| intervention | 1 | 47 | −1.61 | −3.09 to −0.81 | 3.98 | within |
| residual | 0 | 47 | +0.81 | −1.30 to 3.31 | 3.98 | within |
| residual | 1 | 47 | +2.11 | 0.60 to 4.22 | 3.98 | within |

Table 10. Muon paired effects on math training success. For R = 47, we use the 1–64 noise gap.

**With puzzles, Muon math training success is higher on both seeds, a little beyond noise.** This result needs care, because Muon math-only training stops improving after 32–48 rounds. Two changes occur at the same time:

- **The math learning signal fades.** For math-only seed 0, the share of updates with no math gradient rises from 31% in rounds 1–16 to 88% in rounds 97–112. Over the same rounds, the share of informative math groups falls from 41% to 6%. For seed 1, updates with no math gradient rise from 31% to 55%, and informative groups fall from 45% to 26%.
- **Answers get longer.** In math-only training, 2% of math training answers are truncated in rounds 1–16. The share reaches 59% in rounds 97–112 (seed 0) and 48% in rounds 81–96 (seed 1).

![Figure 7. Math learning signal per 16-round block. Top: share of updates with no math gradient. Bottom: share of informative math groups; the dash-dot line is the share expected from the starting model.](build/figures/signal.png)

**Two explanations are possible, and we have not tested either.** First, in a Muon shared-state run, the puzzle gradient still moves the weights when the math gradient is zero. Second, the math-only reference is degraded, so almost any change helps. As a comparison, in the Adam and SOAP math-only runs, the share of updates with no math gradient falls during training, to 12–20% in rounds 113–128 (including the repeat).

**Muon shared-state runs also decline late.** In rounds 113–128, their math training success drops to 13–14% and their puzzle training success to 34–50%. The separate-state runs are too short to judge (47 rounds).

**Puzzles.** Muon learns the training puzzles less well than Adam and SOAP. Its shared-state puzzle training success peaks at 44.5% (seed 0) and 59.1% (seed 1).

**Mechanism.** For Muon, the cosine between the raw task gradients is about 0.01. Clipping binds on 50.8% of shared-state updates, against 5.3% in math-only runs. We do not show a relative math update size for the shared state, because the split is exact only on 18% of the weights.

### 6.2 Generalization

| Seed | Contrast | Round 16 | Round 64 | Round 96 | Round 128 |
|---|---|---|---|---|---|
| 0 | shared-state − math-only | −3.0 (−6.2 to 0.4) / +10.0 | +2.2 (0.1 to 4.7) / +19.5 | +3.5 (1.1 to 6.4) / +21.4 | +2.2 (0.5 to 4.4) / +12.2 |
| 0 | separate-state − math-only | −4.4 (−7.0 to −2.1) / +8.1 | — | — | — |
| 1 | shared-state − math-only | −2.5 (−5.1 to −0.1) / +23.8 | +0.0 (−2.4 to 2.3) / +21.1 | +1.0 (−1.0 to 2.9) / +21.9 | — |
| 1 | separate-state − math-only | +0.5 (−2.7 to 3.8) / +16.3 | — | — | — |

Table 11. Muon held-out pass@1, paired by item: math difference in points (item interval) / puzzle difference in points. All puzzle item intervals exclude zero. Shared-state seed 1 at round 112: −0.2 (−1.8 to 1.2) / +24.5.

**Muon improves held-out math only early.**

- Both math-only seeds peak at round 16: 8.0% and 7.6%.
- Both fall below the 4.1% level before training, from round 48 (seed 0) and round 64 (seed 1). At round 128, they score 1.6% and 1.3%.
- The shared-state runs also fall: to 3.8% (seed 0, round 128) and 1.7% (seed 1, round 112).
- At round 16, the mixed runs are mostly lower than the math-only runs. From round 48 on, shared-state seed 0 is 2–3.5 points higher, and seed 1 is within about 2 points. All these differences are within noise, except separate-state seed 0 at round 16 (−4.4), which is a little larger than the noise.

**Truncation alone does not explain Muon's low held-out math.** Truncation of held-out math answers peaks at 44–47% in the math-only runs. For math-only seed 0, it falls from 44% at round 112 to 3% at round 128, but held-out math does not recover.

**Puzzles.** With puzzles, Muon reaches a held-out puzzle pass@1 of 26.2% (seed 0) and 38.5% (seed 1) at its best evaluation. Seed 0 falls to 15.0% at round 128.

### 6.3 Cost

| Condition | Seconds per round | Tokens per round | Math / puzzle tokens per answer | GPU-hours |
|---|---|---|---|---|
| Math-only | 406–583 | 514,742–636,286 | 4,021–4,971 / — | 23.1–31.5 (128 rounds) |
| Shared-state | 564–688 | 703,801–817,010 | 3,063–4,166 / 2,217–2,436 | 30.5 and 35.0 (128 and 127 rounds) |

Table 12. Muon cost.

Muon math-only rounds are the slowest math-only rounds, because their math answers are the longest (4,000–5,000 tokens). Muon shared-state puzzle answers average about 2,200–2,400 tokens, 1.6–2 times as long as Adam's. A shared-state round costs 1.2–1.4 times a math-only round, because the math-only answers are already long.

## 7. Comparison across optimizers

### 7.1 Does puzzle training slow math learning?

| Measure | Adam | SOAP | Muon |
|---|---|---|---|
| Training success, interference, rounds 1–96 (seed 0; seed 1) | −2.39; −6.01 | −3.46; +1.44 (R 80†) | +5.60; +6.81 |
| Held-out math at round 96, shared-state − math-only (seed 0; seed 1) | +8.9; +1.1 | +2.7; +5.1 (round 80†) | +3.5; +1.0 |
| Held-out puzzles at round 96, shared-state − math-only (seed 0; seed 1) | +47.2; +43.8 | +42.2; +30.2 (round 80†) | +21.4; +21.9 |

Table 13. Summary of the paired effects, in points. Noise gaps: 4.62 (training success, rounds 1–96) and 4.3 (held-out math). † Archived attempt.

![Figure 8. Paired effects on math training success, with 95% round intervals. Points below zero mean slower math with puzzles.](build/figures/paired_effects.png)

![Figure 9. Held-out pass@1 for math (top) and puzzles (middle), and the share of truncated held-out math answers (bottom), per run. Dotted line: before training.](build/figures/heldout.png)

**The two measures of math learning do not agree.**

- **Training success** is measured on the 64 training items. Here, puzzles go with slower math for Adam (both seeds) and SOAP seed 0, and with faster math for Muon.
- **Held-out pass@1** is measured on 64 other items. Here, puzzles go with no loss at rounds 96 and 128. Held-out math is higher with puzzles by more than the noise for Adam seed 0 (rounds 96 and 128), SOAP seed 0 (round 128) and SOAP seed 1 (round 80). The other held-out differences at these rounds are within noise.

One possible reason is that puzzle training changes general answer habits, such as format or length, which help on new items. Another is that math-only training fits the training items more closely. Training success is the pre-registered primary outcome. We report both measures and do not choose between them.

**How large are the effects against noise?**

- *Math training success, interference:* over rounds 1–96, only Adam seed 1 (−6.01) and the two Muon seeds (+5.60, +6.81) are beyond noise, and only a little. Over rounds 1–64 and 1–128, the same runs are beyond noise, except Muon seed 0 over rounds 1–64.
- *Math training success, separate states:* Adam seed 1 (+6.97 over shared-state, rounds 1–80) and SOAP seed 0 (+5.59, rounds 1–96) are a little beyond noise.
- *Held-out math:* Adam seed 0 with puzzles is about twice the noise at rounds 96 and 128, and a little larger at round 64 (+4.8). SOAP seed 0 (round 128), SOAP seed 1 (round 80) and SOAP separate-state seed 0 (round 96, +6.1) are a little larger than the noise. Two negative effects are also a little larger than the noise: Adam seed 1 at round 48 (−4.7) and Muon separate-state seed 0 at round 16 (−4.4).
- *Single blocks and panel:* SOAP seed 0 trails by 8.1 points in rounds 81–96, a little more than the largest block gap (7.7). Adam seed 0 panel math at round 128 (+8.8) is a little larger than the panel gap (6.4).
- *Puzzles:* every puzzle effect at round 64 and later is more than 10 points, far beyond noise.

All other single-seed math effects in the tables of this report are within noise.

### 7.2 Optimizer levels

Adam and SOAP improve held-out math, to 6.2–16.0% at round 128 from 4.1% before training. Muon improves it early and then loses the gain. Four facts limit this comparison:

- **The learning rates match policy drift, not reward.** Muon runs one grid point below a rate that was unstable. Its math-only collapse (longer answers, fading signal) looks like that instability. Thus the Muon rate may be near the edge of stability. We did not test other rates, schedules or Muon variants.
- **SOAP runs below matched drift.** It still reaches a held-out math level as high as Adam's (up to 15.4% at round 128).
- **The length limit acts unequally over time.** At round 64, 20–41% of Muon held-out math answers are truncated, against 2–21% for Adam and SOAP. At round 128, 5–28% of Adam and SOAP answers are truncated, against 3% and 14% for the Muon math-only runs.
- **Few seeds and one learning rate per optimizer.**

## 8. Limitations

- **Incomplete data.** Four runs have not reached round 96. Their pairs use shorter horizons (80 or 47 rounds). Effects at different horizons are not directly comparable.
- **Few seeds.** We have two seeds per condition. Neither the round intervals nor the item intervals include seed-to-seed variation or GPU nondeterminism.
- **GPU noise.** The repeat and its original differ by about 4–5 points on math training success, by up to 7.7 points in a single 16-round block, by up to 4.3 points on held-out math, and by 6.4 points on panel math. They also differ in answer length: at rounds 112 and 128, the repeat truncates 5% of held-out math answers, against 20–22% for its original. Most single-seed math effects in this report are within this noise. The noise reference is one Adam math-only pair. We do not know whether the noise is the same for other optimizers or for the mixed runs. The mean of two seeds has less noise than one seed, but one repeat cannot measure how much less.
- **Archived attempts and resumed runs.** Storage failures stopped several runs. Three runs come from archived attempts (Section 3). Resumed runs always restarted from full fp32 checkpoints with their optimizer state.
- **Length limit.** Truncated answers score zero. Truncation changes during training at different rates for each optimizer. Thus pass@1 mixes skill and answer length.
- **Learning rates.** SOAP runs below matched drift. Muon runs one grid point below an unstable rate.
- **State and clip.** The separate-state condition changes both the optimizer state and the clip. The current data cannot separate their effects.
- **No puzzle-only runs.** We cannot say whether math slows puzzle learning.
- **Scope.** All results are for Qwen3-1.7B with thinking off.
- **No tuning on held-out data.** Learning rates, decoding limits and puzzle difficulty came from training and development items only.

## 9. What the final update will add

- Complete 128-round pairs for all conditions, including the new attempts of the three archived runs and the Muon separate-state runs.
- More noise references from the storage failures. A failed attempt and its resumed or restarted run cover some of the same rounds from the same state. Together with the Adam repeat, they give a better estimate of GPU noise.
- The common panel at round 128 for every run (Appendix B).
- Shadow optimizer states. These are extra optimizer states that replay each run's gradients under the other state and clip choices, without changing training. They separate the effect of the shared state from the effect of the shared clip.

## Appendix A. Cost

| Optimizer | Condition, seed | Rounds | Tokens per round | Seconds per round | Tokens per answer, math / puzzle | GPU-hours |
|---|---|---|---|---|---|---|
| Adam | math-only, 0 | 128 | 414,664 | 338 | 3,240 / — | 18.6 |
| Adam | math-only, 0 (repeat) | 128 | 337,638 | 265 | 2,638 / — | 13.7 |
| Adam | math-only, 1 | 128 | 484,273 | 403 | 3,783 / — | 23.3 |
| Adam | shared-state, 0 | 128 | 645,656 | 558 | 3,651 / 1,393 | 29.1 |
| Adam | shared-state, 1 | 128 | 564,204 | 498 | 3,183 / 1,225 | 25.9 |
| Adam | separate-state, 0 | 128 | 580,661 | 491 | 3,232 / 1,304 | 25.8 |
| Adam | separate-state, 1† | 80 | 648,152 | 558 | 3,781 / 1,282 | 18.4 |
| SOAP | math-only, 0 | 128 | 314,641 | 273 | 2,458 / — | 14.2 |
| SOAP | math-only, 1 | 128 | 357,182 | 309 | 2,790 / — | 16.3 |
| SOAP | shared-state, 0 | 128 | 507,410 | 503 | 3,225 / 739 | 24.4 |
| SOAP | shared-state, 1† | 80 | 696,502 | 611 | 3,379 / 2,062 | 19.9 |
| SOAP | separate-state, 0 | 128 | 610,554 | 623 | 3,795 / 975 | 31.0 |
| SOAP | separate-state, 1† | 96 | 648,677 | 646 | 3,281 / 1,787 | 24.0 |
| Muon | math-only, 0 | 128 | 514,742 | 406 | 4,021 / — | 23.1 |
| Muon | math-only, 1 | 128 | 636,286 | 583 | 4,971 / — | 31.5 |
| Muon | shared-state, 0 | 128 | 703,801 | 564 | 3,063 / 2,436 | 30.5 |
| Muon | shared-state, 1 | 127 | 817,010 | 688 | 4,166 / 2,217 | 35.0 |
| Muon | separate-state, 0 | 47 | 518,221 | 416 | 3,037 / 1,011 | 6.3 |
| Muon | separate-state, 1 | 47 | 577,556 | 481 | 3,072 / 1,440 | 7.7 |

Table A1. Cost per run. † Archived attempt. GPU-hours cover training rounds and held-out evaluation over the rounds used in this report. They do not include start-up, checkpoint time, or rounds that were run again after a resume. Phase A has used 474.6 such GPU-hours so far, including the SGD runs.

Checkpoints hold fp32 weights, the optimizer state and diagnostic buffers. From the run records, they take about 20–126 GB per run. The SOAP separate-state checkpoint is the largest (about 126 GB), because it keeps two full SOAP states.

## Appendix B. Common panel

The common panel is a fixed set of items that we did not screen for difficulty: 64 math items and 62 puzzle items. We evaluate it before training, at round 64 and at round 128. It shows performance on a typical, easier mix of items. Before training, the model scores 13.3% on panel math and 3.7% on panel puzzles.

| Optimizer, seed | Math-only, round 64 | Shared-state, round 64 | Math-only, round 128 | Shared-state, round 128 |
|---|---|---|---|---|
| Adam, 0 | 19.0 / 3.7 | 24.4 / 24.6 | 14.5 / 5.3 | 23.2 / 26.0 |
| Adam, 1 | 20.8 / 4.5 | 20.3 / 21.0 | 19.8 / 3.6 | 23.9 / 26.6 |
| SOAP, 0 | 18.6 / 1.6 | 20.1 / 19.6 | 21.1 / 0.4 | 23.1 / 27.0 |
| SOAP, 1 | 17.9 / 4.2 | 23.7 / 21.2† | 15.5 / 3.5 | — |
| Muon, 0 | 6.3 / 5.0 | 11.1 / 9.5 | 5.3 / 4.1 | 3.5 / 3.0 |
| Muon, 1 | 10.5 / 5.3 | 15.2 / 11.3 | 7.2 / 3.5 | — |

Table B1. Panel pass@1, % (math / puzzle). † Archived attempt. — = no data yet. The Adam repeat scores 18.9 / 4.2 at round 64 and 20.9 / 1.7 at round 128.

**Panel math differences are mostly within noise.** The Adam repeat differs from its original by 6.4 points of panel math at round 128. At round 128, panel math with puzzles is 2.1–8.8 points higher for Adam and SOAP. Only Adam seed 0 (+8.8) is a little larger than this noise. Differences are computed from unrounded values. With puzzles, panel puzzle success rises to 20–27% for Adam and SOAP. The Muon seed-0 shared-state run falls to 3.5% panel math and 3.0% panel puzzles at round 128.

## Appendix C. SGD (exploratory)

SGD with momentum (learning rate 2.5e-3) was in the original plan. We removed it from scope to give its compute to Adam, SOAP and Muon. We keep its data but draw no conclusions from it.

- One shared-state run is complete. Its held-out math fell from 5.4% at round 16 to 1.0% at round 128. Its held-out puzzle pass@1 rose to 32.9%.
- The math-only run stopped at round 111. By round 96, 75% of its held-out math answers were truncated.
- A second shared-state run has 80 usable rounds (86 logged; the last 6 are not covered by a checkpoint).

![Figure 10. SGD: math and puzzle training success per round (exploratory).](build/figures/curves_sgd.png)

## Appendix D. Reproducibility

One build script makes all numbers, tables and figures in this report. It reads the exported training logs, drops rounds that a resumed run ran again, uses the archived attempts listed in `build/validity.json`, and writes the tables and figures. It makes no network calls. From the study folder:

```bash
PYTHONPATH=code ~/.venvs/qis-analysis/bin/python reports/intermediate/build/make_all.py --export artifacts/results/boi-A-export6/export
PYTHONPATH=code ~/.venvs/qis-analysis/bin/python reports/intermediate/build/test_analysis.py   # 11 tests
```

The archived attempts are read from `export_archive/`, next to the export. `reports/intermediate/build/README.md` describes the environment and the export. The build tables are in `reports/intermediate/build/out/`.
