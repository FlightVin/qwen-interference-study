# Do hard puzzles slow GRPO math learning?

**Intermediate report, Phase A (Qwen3-1.7B, thinking off).** Data cutoff: 11 December 2026, 06:47 UTC. Report date: 11 December 2026.

# 1. Summary

We train a small language model on hard math problems with GRPO, a reinforcement-learning method. We ask one question: if we add hard, unrelated puzzles to the same training, does the model learn math more slowly? We test three optimizers: Adam, SOAP and Muon. For each optimizer and seed, we compare three runs:

- **math-only:** math in every update;
- **shared-state:** math and puzzles, with one optimizer state for both tasks;
- **separate-state:** math and puzzles, with one optimizer state for each task.

This report is intermediate. All runs continue to 128 rounds, and a final update will follow. The common horizon of this report is round 96. Four runs have not reached round 96 (Section 3). We have two seeds per condition. We also ran one math-only Adam run twice with the same seed. The two copies differ only by GPU nondeterminism. Their gap tells us how large a difference noise alone can make.

1. **Puzzles slow math on the training items for Adam, but the size of the effect is not resolved.**
   - Over rounds 1–96, the shared-state runs are 2.39 points (seed 0) and 6.01 points (seed 1) below math-only. Over rounds 1–128, they are 3.03 and 5.08 points below.
   - The same-seed repeat differs from its original by 4.62 points over rounds 1–96 (4.85 over rounds 1–128). This difference comes from GPU nondeterminism alone.
   - Thus the direction is the same on both seeds, but neither seed's gap is clearly larger than the noise of one repeat.
   - The gap does not close in the same way on both seeds. In rounds 113–128, seed 0 trails by 6.5 points and seed 1 by 0.9 points.
2. **For SOAP, the seeds disagree.** Seed 0 is 3.46 points lower with puzzles over rounds 1–96. Seed 1 is 1.44 points higher over its 80 available rounds. In seed 0, the gap is largest in rounds 81–96 (8.1 points) and almost closes by rounds 113–128 (1.1 points).
3. **For Muon, puzzles go with faster math learning (+5.60 and +6.81 points over rounds 1–96).** This does not show that puzzles help. The Muon math-only runs stop learning after about 32 rounds and lose most of their math learning signal, so they are a weak reference.
4. **On held-out math, puzzles cause no loss.** At round 128, held-out math with puzzles is equal to or higher than math-only in all three complete Adam and SOAP pairs:
   - Adam seed 0: 16.0% with puzzles against 7.3% without (+8.7 points, item interval 4.5 to 13.2);
   - Adam seed 1: 10.4% against 10.2% (+0.2, interval −3.3 to 4.0);
   - SOAP seed 0: 15.4% against 8.4% (+7.0, interval 3.5 to 10.5).
   - The same-seed Adam repeat scores 11.6% at round 128, which is 4.3 points above its original. Thus held-out differences of about 4 points can come from noise alone.
5. **The models learn the puzzles.** At round 128, held-out puzzle pass@1 is 46.9–52.0% with puzzles and 2.3–4.4% without (3.2% before training). On the training puzzles, shared-state success rises from 6–11% in rounds 1–16 to 78–84% in rounds 113–128 for Adam and SOAP.
6. **For Adam, a shared state makes the math update smaller, as predicted.** In rounds 9–64, the math part of the shared-state update is 0.35–0.48 of its size in the math-only run. The pre-registered prediction, √s, is 0.32–0.36. Later, the measured size rises to 0.48–0.70 and moves 0.09–0.25 above the prediction. A math update two to three times smaller costs at most a few points of math training success.
7. **Separate optimizer states give mixed results.** They help SOAP seed 0 (+4.83 points against shared-state over rounds 1–128) and Adam seed 1 (+6.97 over rounds 1–80). They do not help SOAP seed 1 or Adam seed 0. This result is exploratory.

# 2. Design

## 2.1 Question and hypotheses

The pre-registered main hypothesis is that, for Adam, shared-state training on math and puzzles learns math more slowly than math-only training. We measure the effect as the mean paired difference in math training success.

- The pre-registered window is rounds 1–64. A later amendment made rounds 1–128 the primary window.
- This intermediate report also uses a common horizon of 96 rounds, because some runs did not reach round 128 by the data cutoff.

A slowdown can have several causes: conflict between the math and puzzle gradients, a shared gradient clip, a shared optimizer state, or a lack of learning signal. For Adam, we predicted that a shared second moment makes the math update smaller by the factor √s (Section 2.5).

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
- The 95% interval comes from a moving-block bootstrap over rounds (blocks of 8 rounds, 2,000 resamples) within one run pair. It shows round-to-round noise only. It does not show seed-to-seed variation or GPU nondeterminism.
- A **seed mean** uses the same R for both seeds: the smaller of their available rounds.

**Noise reference.** One Adam math-only run was repeated with the same seed, items, code and GPU type. Only GPU nondeterminism differs. The paired effect of the repeat against its original is the size of a difference that noise alone can make. It is +3.98 points over rounds 1–64, +4.62 over rounds 1–96 and +4.85 over rounds 1–128. The repeat stays above the original from round 17 on, so the noise acts as a lasting offset, not as round-to-round scatter.

**Held-out pass@1.**

- After rounds 16, 32, 48 and so on, we sample 16 answers for each of 64 held-out math items and 64 held-out puzzle items. Math-only runs are also evaluated on puzzles.
- We compare two runs **paired by item**: the mean, over the same 64 items, of the difference in per-item success rate.
- Its 95% interval is a bootstrap over items. It does not include seed-to-seed variation.
- Before training, the model scores 4.10% on held-out math and 3.22% on held-out puzzles.

**Stall.** A stall is two adjacent 8-round blocks that meet two conditions:

- the shared-state run gains at most 2 points of math training success;
- it is at least 5 points below the math-only run in both blocks.

Two other threshold pairs (1 and 3 points; 3 and 7 points) test the sensitivity.

**Math part of the update.** In a shared-state run, each task has its own first-moment buffer, fed by that task's clipped gradient. Both buffers divide by the same shared denominator. Thus the math part and the puzzle part add up exactly to the update. This holds for Adam and SOAP. For Muon, the split is exact only on the AdamW tensors (18% of the weights).

**Relative math update size.** The norm of the math part of the shared-state update, divided by the norm of the update in the paired math-only run at the same step, averaged over 8-round blocks.

**Math share s (Adam).** We keep a separate running mean of the squared math gradient and of the squared puzzle gradient. s is the math sum divided by the total. The prediction for the relative math update size is √s.

**Clipping binds** when the gradient norm before clipping is above 1.0.

# 3. Data status

The data cutoff was 11 December 2026 at 06:47 UTC.

| Optimizer | Condition | Seed 0: rounds (last eval) | Seed 1: rounds (last eval) |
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

Bold = complete. The same-seed Adam repeat is complete (128 rounds). Appendix C lists the SGD runs.

**Runs below the round-96 horizon.** Adam separate-state seed 1 and SOAP shared-state seed 1 end at round 80. Both Muon separate-state runs end at round 47. For these pairs, we report effects over the rounds that both runs have, and we give R.

**†Runs taken from an earlier attempt.** The storage system failed during several checkpoint writes on 10–11 December. Each failure stopped the run. For three runs, we use an earlier attempt that we archived before the run went on:

- *SOAP separate-state, seed 1 (rounds 1–96).* The run failed while writing its first checkpoint. It restarted from round 1.
- *SOAP shared-state, seed 1 (rounds 1–80).* The run failed while writing its round-80 checkpoint. It resumed from round 48.
- *Adam separate-state, seed 1 (rounds 1–80).* The run failed while writing its round-80 checkpoint. It resumed from round 64.

Each archived attempt is one uninterrupted trajectory, or a trajectory that resumed exactly from a full fp32 checkpoint with its optimizer state. We fixed the choice of each attempt by a rule when we archived it, before we saw its later results. The newer attempts continue and will be used in the final update.

Some runs resumed from full fp32 checkpoints with their optimizer state. We never resume from bf16 weights, and we never reset an optimizer state. A resumed run repeats the rounds after its last checkpoint, and we use only the repeated rounds.

# 4. Adam

## 4.1 Optimization

![Adam: math and puzzle training success per round. Thin lines: per round; thick lines: 8-round trailing mean.](build/figures/curves_adam.png)

| Run | 1–16 | 17–32 | 33–48 | 49–64 | 65–80 | 81–96 | 97–112 | 113–128 |
|---|---|---|---|---|---|---|---|---|
| Math-only, seed 0 | 5.1 | 8.2 | 13.1 | 20.6 | 25.2 | 27.6 | 30.6 | 36.2 |
| Math-only, seed 0 (repeat) | 6.3 | 12.1 | 19.8 | 24.7 | 29.4 | 35.3 | 37.5 | 40.3 |
| Math-only, seed 1 | 5.5 | 11.1 | 17.7 | 23.8 | 26.8 | 26.9 | 29.9 | 30.6 |
| Shared-state, seed 0 | 4.8 / 11.1 | 8.3 / 34.9 | 12.5 / 53.9 | 15.4 / 64.4 | 19.2 / 70.5 | 25.3 / 72.2 | 27.1 / 72.9 | 29.7 / 77.9 |
| Shared-state, seed 1 | 4.9 / 9.8 | 7.3 / 25.8 | 9.2 / 41.6 | 12.9 / 54.1 | 18.9 / 63.5 | 22.4 / 71.8 | 26.3 / 77.6 | 29.7 / 78.8 |
| Separate-state, seed 0 | 5.6 / 13.4 | 7.1 / 34.9 | 15.2 / 50.5 | 16.8 / 56.5 | 22.6 / 61.9 | 21.7 / 60.5 | 20.2 / 66.2 | 24.2 / 64.7 |
| Separate-state, seed 1 | 5.8 / 10.4 | 12.7 / 29.2 | 18.0 / 50.0 | 24.7 / 59.1 | 27.1 / 56.1 | | | |

Table 1. Adam training success per 16-round block, % (math / puzzle).

| Contrast | Seed | R | Effect (points) | 95% interval |
|---|---|---|---|---|
| interference | 0 | 96 | −2.39 | −4.26 to −0.79 |
| interference | 1 | 96 | −6.01 | −8.47 to −4.04 |
| interference | mean | 96 | −4.20 | −5.75 to −2.94 |
| interference | 0 | 128 | −3.03 | −4.68 to −1.37 |
| interference | 1 | 128 | −5.08 | −7.30 to −3.41 |
| intervention | 0 | 128 | −1.11 | −2.84 to 0.91 |
| intervention | 1 | 80 | +6.97 | 4.60 to 9.39 |
| residual | 0 | 128 | −4.14 | −6.20 to −1.71 |
| residual | 1 | 80 | +0.66 | −0.89 to 1.50 |
| *same-seed repeat (noise)* | 0 | 96 | +4.62 | 3.09 to 5.97 |
| *same-seed repeat (noise)* | 0 | 128 | +4.85 | 3.74 to 6.24 |

Table 2. Adam paired effects on math training success. The intervals show round-to-round noise only.

**Puzzles go with slower math on both seeds.** Every interference interval in Table 2 excludes zero. But the same-seed repeat of math-only seed 0 is 4.62 points above its original over rounds 1–96, with no change of condition. The seed-0 effect (−2.39) is smaller than this noise. The seed-1 effect (−6.01) is a little larger. Thus the direction agrees across seeds, but the size is not resolved.

**The gap does not close in the same way on both seeds.** In rounds 81–96, 97–112 and 113–128, shared-state trails math-only by 2.3, 3.5 and 6.5 points on seed 0, and by 4.5, 3.6 and 0.9 points on seed 1. The stall rule flags a stall on both seeds. On seed 0, it starts at round 49 and is 7.0 points deep. On seed 1, it starts at round 25 and is 10.2 points deep. Both recover by round 96.

**Separate states give no consistent gain.** For seed 1, separate states are 6.97 points above shared-state over rounds 1–80, and equal to math-only. For seed 0, they are 1.11 points below shared-state over rounds 1–128 (the interval includes zero), and 4.14 points below math-only. The seeds disagree. This condition is exploratory.

**Mechanism: a smaller math update.** Figure 2 shows the relative math update size.

- With a shared state, the math update is 0.51–0.68 of its math-only size in rounds 1–8, and 0.35–0.48 in rounds 9–64. The prediction √s is 0.32–0.36 in these rounds. The measured size is 0.02–0.14 above it.
- In rounds 65–128, the measured size rises to 0.48–0.70, and √s rises to 0.35–0.53. The measured size is now 0.09–0.25 above the prediction.
- With separate states, the math update is 0.90–1.22 of its math-only size.

![Relative math update size per 8-round block (1 = the size in the paired math-only run). Black crosses: the prediction √s for Adam.](build/figures/norm_ratio.png)

Two other causes were possible:

- **Shared clip.** Clipping binds on 78.4% of Adam shared-state updates, against 8.2% in math-only runs. Adam divides by the root of the second moment, so a constant scale on the gradient cancels. The clip can change the update size only through its change from step to step. The separate-state runs change both the state and the clip, so they cannot separate the two causes.
- **Gradient conflict.** The cosine between the math and puzzle gradients is about 0.005 before Adam's transform and about 0.0004 after it. These values cover the updates in which both tasks have a gradient. With 1.7 billion weights, near-zero cosines are expected even for related tasks. Thus this test is weak. It gives no sign of gradient conflict.

![Gradient geometry and clipping per 8-round block, all optimizers. Top two rows: cosine between the math and puzzle gradients, before and after the optimizer's transform. Bottom row: share of updates in which clipping binds.](build/figures/mechanism.png)

The math update is two to three times smaller with puzzles, but math training success falls by only a few points. We have not yet tested why a smaller update costs so little.

## 4.2 Generalization

| Seed | Contrast | Round 64 | Round 96 | Round 128 |
|---|---|---|---|---|
| 0 | shared − math-only | +4.8 (0.1 to 9.2) / +35.1 | +8.9 (4.4 to 13.6) / +47.2 | +8.7 (4.5 to 13.2) / +48.7 |
| 0 | separate − math-only | −1.3 (−4.8 to 2.1) / +38.1 | −0.7 (−2.7 to 1.2) / +39.3 | +1.8 (−0.8 to 4.3) / +40.1 |
| 1 | shared − math-only | −3.3 (−6.7 to 0.1) / +34.8 | +1.1 (−1.7 to 4.0) / +43.8 | +0.2 (−3.3 to 4.0) / +47.4 |
| 1 | separate − math-only | −0.7 (−4.1 to 3.0) / +33.7 | n/a (run ends at round 80) | n/a |

Table 3. Adam held-out pass@1, paired by item: math difference in points (95% item interval) / puzzle difference in points. All puzzle intervals exclude zero. Separate-state seed 1 at round 80: −0.5 (−4.3 to 3.4) / +29.9.

**Held-out math does not suffer from puzzles.** For seed 0, the shared-state run is ahead by 8.7 points at round 128 (16.0% against 7.3%). For seed 1, the two runs are equal (10.4% against 10.2%). The seed-0 gap needs care. The same-seed repeat of math-only seed 0 scores 11.6% at round 128, 4.3 points above its original. Against the repeat, the shared-state run is still ahead, but by about 4 points, not 9. Separate states give no clear held-out difference on either seed.

**The models learn the puzzles.** At round 128, held-out puzzle pass@1 is 52.0% (seed 0) and 51.8% (seed 1) with a shared state, and 43.4% (seed 0) with separate states. Math-only runs score 3.2% and 4.4%.

**Truncation.** At round 128, 21–23% of held-out math answers are truncated in the shared-state runs and 22–28% in the math-only runs. The same-seed repeat truncates only 5%. Answer length thus depends strongly on the training path, even within one seed.

## 4.3 Cost

| Condition | Seconds per round | Tokens per round | Math / puzzle tokens per answer | GPU-hours (128 rounds) |
|---|---|---|---|---|
| Math-only | 265–403 | 337,638–484,273 | 2,638–3,783 / — | 13.7–23.3 |
| Shared-state | 498–558 | 564,204–645,656 | 3,183–3,651 / 1,225–1,393 | 25.9–29.1 |
| Separate-state | 491 (seed 0) | 580,661 | 3,232 / 1,304 | 25.8 |

Table 4. Adam cost. The math-only range includes the same-seed repeat. GPU-hours count training rounds and held-out evaluation, not start-up or checkpoint time.

A mixed round samples twice as many answers. It takes about 1.2–1.7 times the time of a math-only round, because puzzle answers are shorter than math answers.

![Adam: math training success against the total number of generated tokens (all tasks).](build/figures/cost_tokens_adam.png)

At an equal number of generated tokens, the math-only runs reach a higher math training success, because a mixed run spends part of its tokens on puzzles.

# 5. SOAP

## 5.1 Optimization

![SOAP: math and puzzle training success per round.](build/figures/curves_soap.png)

| Run | 1–16 | 17–32 | 33–48 | 49–64 | 65–80 | 81–96 | 97–112 | 113–128 |
|---|---|---|---|---|---|---|---|---|
| Math-only, seed 0 | 4.3 | 9.7 | 16.4 | 22.2 | 30.5 | 37.1 | 39.7 | 42.2 |
| Math-only, seed 1 | 6.3 | 12.9 | 19.1 | 26.5 | 31.2 | 35.5 | 39.4 | 42.6 |
| Shared-state, seed 0 | 4.7 / 6.0 | 8.0 / 30.3 | 13.3 / 47.9 | 19.7 / 61.7 | 24.9 / 68.7 | 29.0 / 76.0 | 35.6 / 79.9 | 41.1 / 84.2 |
| Shared-state, seed 1 | 5.6 / 9.7 | 11.5 / 28.3 | 21.4 / 46.1 | 29.8 / 52.1 | 34.9 / 55.1 | | | |
| Separate-state, seed 0 | 5.5 / 10.0 | 11.5 / 38.8 | 20.6 / 59.3 | 27.4 / 67.0 | 31.8 / 70.0 | 36.2 / 72.4 | 40.5 / 74.3 | 41.2 / 74.1 |
| Separate-state, seed 1 | 5.5 / 8.8 | 10.6 / 27.8 | 20.3 / 45.7 | 30.5 / 58.9 | 33.1 / 63.4 | 36.5 / 70.1 | | |

Table 5. SOAP training success per 16-round block, % (math / puzzle).

| Contrast | Seed | R | Effect (points) | 95% interval |
|---|---|---|---|---|
| interference | 0 | 96 | −3.46 | −5.21 to −1.63 |
| interference | 0 | 128 | −3.25 | −5.04 to −1.92 |
| interference | 1 | 80 | +1.44 | −0.13 to 3.55 |
| interference | mean | 80 | −0.55 | −1.48 to 0.83 |
| intervention | 0 | 128 | +4.83 | 3.19 to 6.71 |
| intervention | 1 | 80 | −0.63 | −1.58 to 0.21 |
| residual | 0 | 128 | +1.57 | −0.27 to 3.30 |
| residual | 1 | 96 | +0.83 | −0.60 to 2.10 |

Table 6. SOAP paired effects on math training success. The intervals show round-to-round noise only.

**The seeds disagree.** For seed 0, math training success is lower with puzzles over rounds 1–96 (−3.46 points) and 1–128 (−3.25 points). For seed 1, it is higher over its 80 available rounds (+1.44 points; the interval just includes zero). Neither effect is larger than the noise of the same-seed Adam repeat (4.62 points over rounds 1–96). We have no SOAP repeat.

**For seed 0, the gap opens and then closes.** Shared-state trails math-only by 8.1 points in rounds 81–96, by 4.1 points in rounds 97–112 and by 1.1 points in rounds 113–128. The stall rule flags one stall in rounds 73–88, 7.2 points deep, with recovery by round 104. The other thresholds do not flag it. For seed 1, shared-state is ahead in rounds 49–64 (+3.3) and 65–80 (+3.7).

**Separate states help seed 0 only.** For seed 0, they lift math training success above shared-state (+4.83 points) and close to math-only (+1.57, the interval includes zero). For seed 1, they make no difference.

**Mechanism.**

- With a shared state, the relative math update size is 0.51–0.75. With separate states, it is 0.83–1.22 (Figure 2).
- The cosine between the task gradients after SOAP's transform is about zero (below 0.0001 in size).
- Clipping binds on 66.8% of shared-state updates, against 11.9% in math-only runs.

## 5.2 Generalization

| Seed | Contrast | Round 64 | Round 80 | Round 96 | Round 128 |
|---|---|---|---|---|---|
| 0 | shared − math-only | +2.5 (0.0 to 5.4) / +32.7 | +1.1 (−1.1 to 3.2) / +32.7 | +2.7 (0.5 to 5.0) / +42.2 | +7.0 (3.5 to 10.5) / +44.3 |
| 0 | separate − math-only | +3.4 (0.8 to 6.2) / +39.6 | +4.8 (1.7 to 8.2) / +40.3 | +6.1 (2.3 to 10.0) / +41.2 | +4.0 (0.9 to 7.4) / +42.9 |
| 1 | shared − math-only | +3.5 (−0.8 to 7.6) / +29.0 | +5.1 (0.5 to 9.3) / +30.2 | | |
| 1 | separate − math-only | +0.5 (−2.1 to 3.2) / +27.9 | +2.2 (0.0 to 4.7) / +29.1 | +1.0 (−1.7 to 3.7) / +38.1 | |

Table 7. SOAP held-out pass@1, paired by item: math difference in points (95% item interval) / puzzle difference in points. All puzzle intervals exclude zero.

**Held-out math is equal or higher with puzzles.** For seed 0, the shared-state run reaches 15.4% at round 128, against 8.4% for math-only (+7.0 points). Separate states reach 12.4% (+4.0). For seed 1, the shared-state run is 5.1 points ahead at round 80. Before round 96, most differences are within about 4 points, the size that noise alone can make in the Adam repeat.

**The two measures disagree for SOAP seed 0.** With puzzles, math is learned more slowly on the training items, but held-out math is better. Section 7.1 discusses this.

**The models learn the puzzles.** Without puzzles, held-out puzzle pass@1 stays between 1.2% and 6.7%. With puzzles, it reaches 46.9% (shared-state) and 45.4% (separate-state) for seed 0 at round 128.

## 5.3 Cost

| Condition | Seconds per round | Tokens per round | Math / puzzle tokens per answer | GPU-hours |
|---|---|---|---|---|
| Math-only | 273–309 | 314,641–357,182 | 2,458–2,790 / — | 14.2–16.3 (128 rounds) |
| Shared-state | 503 (seed 0) | 507,410 | 3,225 / 739 | 24.4 (128 rounds) |
| Separate-state | 623 (seed 0) | 610,554 | 3,795 / 975 | 31.0 (128 rounds) |

Table 8. SOAP cost, complete runs. GPU-hours count training rounds and held-out evaluation.

A SOAP mixed round takes 1.8–2.3 times the time of a math-only round. SOAP math-only runs are the cheapest in the study. A SOAP separate-state run also needs the largest checkpoint (about 126 GB), because it keeps two full SOAP states.

# 6. Muon

## 6.1 Optimization

![Muon: math and puzzle training success per round.](build/figures/curves_muon.png)

| Run | 1–16 | 17–32 | 33–48 | 49–64 | 65–80 | 81–96 | 97–112 | 113–128 |
|---|---|---|---|---|---|---|---|---|
| Math-only, seed 0 | 7.1 | 9.5 | 8.3 | 9.5 | 5.9 | 5.0 | 3.1 | 6.6 |
| Math-only, seed 1 | 6.7 | 11.7 | 12.8 | 10.4 | 8.6 | 9.5 | 8.0 | 9.3 |
| Shared-state, seed 0 | 6.1 / 11.7 | 10.1 / 34.7 | 15.0 / 44.5 | 14.7 / 43.0 | 16.7 / 41.8 | 16.2 / 38.1 | 18.4 / 41.1 | 14.1 / 34.2 |
| Shared-state, seed 1 | 9.0 / 17.1 | 16.2 / 48.6 | 17.2 / 52.3 | 17.9 / 48.5 | 20.7 / 58.3 | 19.6 / 59.1 | 17.5 / 56.2 | 13.3 / 50.4\* |
| Separate-state, seed 0 | 5.1 / 14.9 | 10.8 / 25.1 | 11.1 / 29.2\* | | | | | |
| Separate-state, seed 1 | 7.2 / 13.3 | 14.4 / 31.2 | 16.4 / 37.6\* | | | | | |

Table 9. Muon training success per 16-round block, % (math / puzzle). \*Incomplete block (rounds 113–127, or 33–47).

| Contrast | Seed | R | Effect (points) | 95% interval |
|---|---|---|---|---|
| interference | 0 | 96 | +5.60 | 2.58 to 8.63 |
| interference | 1 | 96 | +6.81 | 4.83 to 9.25 |
| interference | 0 | 128 | +7.04 | 4.48 to 10.10 |
| interference | 1 | 127 | +6.88 | 5.18 to 8.98 |
| intervention | mean | 47 | −1.36 | −2.16 to −0.58 |
| residual | mean | 47 | +1.46 | 0.18 to 3.08 |

Table 10. Muon paired effects on math training success. The separate-state runs have 47 rounds.

**With puzzles, Muon math training success is higher on both seeds.** This result needs care, because Muon math-only training stops improving after 32–48 rounds. Two changes occur at the same time:

- **The math learning signal disappears.** For math-only seed 0, the share of updates with no math gradient rises from 31% in rounds 1–16 to 88% in rounds 97–112. Over the same rounds, the share of informative math groups falls from 41% to 6%. For seed 1, updates with no math gradient rise from 31% to 55%.
- **Answers get longer.** In math-only training, 2% of math training answers are truncated in rounds 1–16. The share reaches 59% in rounds 97–112 (seed 0) and 48% in rounds 81–96 (seed 1).

![Math learning signal per 16-round block. Top: share of updates with no math gradient. Bottom: share of informative math groups; the dash-dot line is the share expected from the starting model.](build/figures/signal.png)

In Adam and SOAP, the share of updates with no math gradient falls during training (to 12–19% in rounds 113–128). In a Muon shared-state run, the puzzle gradient still moves the weights when the math gradient is zero. This can explain why Muon learns more math with puzzles. Another explanation is that the math-only reference is degraded, so almost any change helps. We have not tested either explanation.

The late shared-state blocks also fall: in rounds 113–128, math training success drops to 13–14% and puzzle success to 34–50%. The separate-state runs are too short to judge (47 rounds).

**Mechanism.** For Muon, the cosine between the raw task gradients is about 0.01. Clipping binds on 50.8% of shared-state updates, against 5.3% in math-only runs. We do not show a relative math update size for the shared state, because the split is exact only on 18% of the weights.

## 6.2 Generalization

| Seed | Contrast | Round 16 | Round 48 | Round 96 | Round 112 | Round 128 |
|---|---|---|---|---|---|---|
| 0 | shared − math-only | −3.0 (−6.2 to 0.4) / +10.0 | +2.7 (0.5 to 5.0) / +21.7 | +3.5 (1.1 to 6.4) / +21.4 | +2.0 (0.8 to 3.3) / +22.2 | +2.2 (0.5 to 4.4) / +12.2 |
| 1 | shared − math-only | −2.5 (−5.1 to −0.1) / +23.8 | −2.1 (−4.5 to 0.3) / +22.0 | +1.0 (−1.0 to 2.9) / +21.9 | −0.2 (−1.8 to 1.2) / +24.5 | |

Table 11. Muon held-out pass@1, paired by item: math difference in points (95% item interval) / puzzle difference in points. All puzzle intervals exclude zero.

**Muon improves held-out math only early.**

- Both math-only seeds peak at round 16: 8.0% and 7.6%.
- Both fall below the 4.1% starting level, from round 48 (seed 0) and round 64 (seed 1). At round 128, they score 1.6% and 1.3%.
- The shared-state runs also fall: to 3.8% (seed 0, round 128) and 1.7% (seed 1, round 112).
- At round 16, the shared-state runs are lower than the math-only runs. From round 48 on, seed 0 is 2–3.5 points higher with puzzles, and seed 1 is within about 2 points.

Truncation of held-out math answers rises and then falls. It peaks at 44–47% in the math-only runs. For math-only seed 0, it falls from 44% at round 112 to 3% at round 128, but held-out math does not recover. Thus truncation alone does not explain Muon's low held-out math.

**Puzzles.** With puzzles, Muon reaches a held-out puzzle pass@1 of 26.2% (seed 0) and 38.5% (seed 1) at its best evaluation. Seed 0 falls to 15.0% at round 128.

## 6.3 Cost

| Condition | Seconds per round | Tokens per round | Math / puzzle tokens per answer | GPU-hours |
|---|---|---|---|---|
| Math-only | 406–583 | 514,742–636,286 | 4,021–4,971 / — | 23.1–31.5 (128 rounds) |
| Shared-state | 564–688 | 703,801–817,010 | 3,063–4,166 / 2,217–2,436 | 30.5 (128 rounds) – 35.0 (127 rounds) |

Table 12. Muon cost.

Muon rounds are the slowest, because its answers are the longest: math answers average 3,000–5,000 tokens, and puzzle answers about 2,200–2,400 tokens, nearly twice as long as Adam's. A mixed round costs 1.2–1.4 times a math-only round, because the math-only answers are already long.

# 7. Comparison across optimizers

## 7.1 Does puzzle training slow math learning?

| | Adam | SOAP | Muon |
|---|---|---|---|
| Training success, interference, rounds 1–96 (seed 0; seed 1) | −2.39; −6.01 | −3.46; +1.44 (R 80) | +5.60; +6.81 |
| Held-out math at round 96, shared − math-only (seed 0; seed 1) | +8.9; +1.1 | +2.7; +5.1 (round 80) | +3.5; +1.0 |
| Held-out puzzles at round 96, shared − math-only (seed 0; seed 1) | +47.2; +43.8 | +42.2; +30.2 (round 80) | +21.4; +21.9 |

Table 13. Summary of the paired effects, in points. Noise reference (same-seed Adam repeat): +4.62 points on training success over rounds 1–96, and +4.0 points on held-out math at round 96.

![Paired effects on math training success, with 95% round-bootstrap intervals. Points below zero mean slower math with puzzles.](build/figures/paired_effects.png)

![Held-out pass@1 for math (top) and puzzles (middle), and the share of truncated held-out math answers (bottom), per run. Dotted line: before training.](build/figures/heldout.png)

The two measures of math learning do not agree:

- **Training success** is measured on the 64 training items. Here, puzzles go with slower math for Adam (both seeds) and SOAP seed 0, and with faster math for Muon.
- **Held-out pass@1** is measured on 64 other items. Here, puzzles cause no loss. For Adam seed 0, SOAP seed 0 and Muon seed 0, held-out math is higher with puzzles.

One possible reason is that puzzle training changes general answer habits, such as format or length, which help on new items. Another is that math-only training fits the training items more closely. Training success is the pre-registered primary outcome. We report both measures and do not choose between them.

**How large are the effects against noise?** The same-seed Adam repeat differs from its original by about 4–5 points on training success and about 4 points on held-out math. Only a few single-seed effects are clearly larger than this: Adam seed 1 on training success (−6.01), the Muon training effects (+5.60 to +7.04), and the held-out math gains of Adam seed 0 (+8.7) and SOAP seed 0 (+7.0) at round 128. All other single-seed effects are inside the noise of one repeat.

## 7.2 Optimizer levels

Adam and SOAP improve held-out math, to 7.3–16.0% at round 128 from 4.1% before training. Muon improves it early and then loses the gain. Four facts limit this comparison:

- **The learning rates match policy drift, not reward.** Muon runs at the largest stable grid point, so a rate that is too small probably does not explain the gap. A different schedule or Muon variant could do better. We did not test this.
- **SOAP runs below matched drift.** It still reaches a held-out math level as high as Adam's (up to 15.4% at round 128).
- **The length limit acts unequally over time.** At round 64, 20–41% of Muon held-out math answers are truncated, against 3–21% for Adam and SOAP. At round 128, 10–28% of Adam and SOAP answers are truncated, against 3% and 14% for the Muon math-only runs.
- **Few seeds and one learning rate per optimizer.**

# 8. Limitations

- **Incomplete data.** Four runs have not reached round 96. Their pairs use shorter horizons (80 or 47 rounds). Effects at different horizons are not directly comparable.
- **Few seeds.** We have two seeds per condition. Neither the round-bootstrap intervals nor the item intervals include seed-to-seed variation.
- **Noise from the GPU.** The same-seed repeat shows that GPU nondeterminism alone can shift math training success by about 4–5 points and held-out math by about 4 points over a full run. It also changed answer length: the repeat truncates 5–6% of math answers late in training, against 18–22% for its original. Most single-seed effects in this report are inside this range.
- **Restarted and resumed runs.** Storage failures stopped several runs. Three pairs use earlier attempts (Section 3). Resumed runs always restarted from full fp32 checkpoints with their optimizer state. A resumed run follows the same distribution, not the same path.
- **Length limit.** Truncated answers score zero. Truncation changes during training at different rates for each optimizer. Thus pass@1 mixes skill and answer length.
- **Learning rates.** SOAP runs below matched drift. Muon runs one grid point below an unstable rate.
- **State and clip.** The separate-state condition changes both the optimizer state and the clip. The current data cannot separate their effects.
- **Scope.** All results are for Qwen3-1.7B with thinking off.
- **No tuning on held-out data.** Learning rates, decoding limits and puzzle difficulty came from training and development items only.

# 9. What the final update will add

- Complete 128-round pairs for all conditions, including the newer attempts of the three runs taken from archives and the Muon separate-state runs.
- Same-state repeats from the storage failures: the rounds that a failed attempt and its resumed or restarted run both cover start from the same state. With the same-seed Adam repeat, they give a better estimate of GPU noise.
- The common panel at round 128 for every run.
- Shadow optimizer states that replay each run's gradients under the other state and clip choices. They separate the effect of the shared state from the effect of the shared clip.

# Appendix A. Cost

| Optimizer | Condition, seed | Rounds | Tokens per round | Seconds per round | Tokens per answer, math / puzzle | GPU-hours |
|---|---|---|---|---|---|---|
| Adam | math-only, 0 | 128 | 414,664 | 338 | 3,240 / — | 18.6 |
| Adam | math-only, 0 (repeat) | 128 | 337,638 | 265 | 2,638 / — | 13.7 |
| Adam | math-only, 1 | 128 | 484,273 | 403 | 3,783 / — | 23.3 |
| Adam | shared-state, 0 | 128 | 645,656 | 558 | 3,651 / 1,393 | 29.1 |
| Adam | shared-state, 1 | 128 | 564,204 | 498 | 3,183 / 1,225 | 25.9 |
| Adam | separate-state, 0 | 128 | 580,661 | 491 | 3,232 / 1,304 | 25.8 |
| Adam | separate-state, 1 | 80 | 648,152 | 558 | 3,781 / 1,282 | 18.4 |
| SOAP | math-only, 0 | 128 | 314,641 | 273 | 2,458 / — | 14.2 |
| SOAP | math-only, 1 | 128 | 357,182 | 309 | 2,790 / — | 16.3 |
| SOAP | shared-state, 0 | 128 | 507,410 | 503 | 3,225 / 739 | 24.4 |
| SOAP | shared-state, 1 | 80 | 696,502 | 611 | 3,379 / 2,062 | 19.9 |
| SOAP | separate-state, 0 | 128 | 610,554 | 623 | 3,795 / 975 | 31.0 |
| SOAP | separate-state, 1 | 96 | 648,677 | 646 | 3,281 / 1,787 | 24.0 |
| Muon | math-only, 0 | 128 | 514,742 | 406 | 4,021 / — | 23.1 |
| Muon | math-only, 1 | 128 | 636,286 | 583 | 4,971 / — | 31.5 |
| Muon | shared-state, 0 | 128 | 703,801 | 564 | 3,063 / 2,436 | 30.5 |
| Muon | shared-state, 1 | 127 | 817,010 | 688 | 4,166 / 2,217 | 35.0 |
| Muon | separate-state, 0 | 47 | 518,221 | 416 | 3,037 / 1,011 | 6.3 |
| Muon | separate-state, 1 | 47 | 577,556 | 481 | 3,072 / 1,440 | 7.7 |

GPU-hours cover training rounds and held-out evaluation over the rounds used in this report. They do not include start-up, checkpoint time, or rounds that were repeated after a resume. Phase A has used 474.6 such GPU-hours so far, including the SGD runs.

Checkpoints hold fp32 weights, the optimizer state and diagnostic buffers. They take about 20–126 GB per run. The SOAP separate-state checkpoint is the largest (about 126 GB).

# Appendix B. Common panel

The common panel is a fixed set of items that we did not screen for difficulty: 64 math items and 62 puzzle items. We evaluate it before training, at round 64 and at round 128. It shows performance on a typical, easier mix of items. Before training, the model scores 13.3% on panel math and 3.7% on panel puzzles.

| Optimizer, seed | Math-only, round 64 | Shared-state, round 64 | Math-only, round 128 | Shared-state, round 128 |
|---|---|---|---|---|
| Adam, 0 | 19.0 / 3.7 | 24.4 / 24.6 | 14.5 / 5.3 | 23.2 / 26.0 |
| Adam, 1 | 20.8 / 4.5 | 20.3 / 21.0 | 19.8 / 3.6 | 23.9 / 26.6 |
| SOAP, 0 | 18.6 / 1.6 | 20.1 / 19.6 | 21.1 / 0.4 | 23.1 / 27.0 |
| SOAP, 1 | 17.9 / 4.2 | 23.7 / 21.2 | 15.5 / 3.5 | |
| Muon, 0 | 6.3 / 5.0 | 11.1 / 9.5 | 5.3 / 4.1 | 3.5 / 3.0 |
| Muon, 1 | 10.5 / 5.3 | 15.2 / 11.3 | 7.2 / 3.5 | |

Table B1. Panel pass@1, % (math / puzzle). The same-seed Adam repeat scores 18.9 / 4.2 at round 64 and 20.9 / 1.7 at round 128.

With puzzles, panel math is equal or higher for Adam and SOAP at round 128 (+2.0 to +8.7 points). But the same-seed Adam repeat differs from its original by 6.5 points at round 128, so these panel differences are within noise. With puzzles, panel puzzle success rises to 20–27% for Adam and SOAP. The Muon seed-0 shared-state run falls to 3.5% panel math and 3.0% panel puzzles at round 128.

# Appendix C. SGD (exploratory)

SGD with momentum (learning rate 2.5e-3) was in the original plan. We removed it from scope to give its compute to Adam, SOAP and Muon. We keep its data but draw no conclusions from it.

- One shared-state run is complete. Its held-out math fell from 5.4% at round 16 to 1.0% at round 128. Its held-out puzzle pass@1 rose to 32.9%.
- The math-only run stopped at round 111. By round 96, 75% of its held-out math answers reached the length limit.
- A second shared-state run stopped at round 80.

![SGD: math and puzzle training success per round (exploratory).](build/figures/curves_sgd.png)

# Appendix D. Reproducibility

One build script makes all numbers, tables and figures. It reads the exported training logs, applies the validity rules and the archived-attempt substitutions in `build/validity.json`, and writes the tables and figures. It makes no network calls. From the study folder:

    PYTHONPATH=code ~/.venvs/qis-analysis/bin/python reports/intermediate/build/make_all.py --export artifacts/results/boi-A-export6/export
    PYTHONPATH=code ~/.venvs/qis-analysis/bin/python reports/intermediate/build/test_analysis.py   # 11 tests

The archived attempts are read from `artifacts/results/boi-A-export6/export_archive/`, next to the export. The environment and the export are described in `reports/intermediate/build/README.md`. The build tables are in `reports/intermediate/build/out/`. Per-run held-out values with item intervals are in `heldout.md`, and the paired-by-item differences are in `heldout_paired.md`.
