# Do hard puzzles slow math learning under GRPO? Adam, SOAP and Muon on Qwen3-1.7B

**Final report.** All data in this report are final. Phase A (thinking mode off) is complete. Phase B (thinking mode on) stopped during item screening, before any training run started.

## Summary

Language models are often trained with reinforcement learning on several tasks at once. A common concern is that one task slows the learning of another. We test this concern in a controlled setting. We train Qwen3-1.7B with GRPO, a reinforcement-learning method, on hard math problems. We ask whether adding hard, unrelated logic puzzles to the same training makes math learning slower, through which mechanism, and whether the answer depends on the optimizer (Adam, SOAP or Muon).

For each optimizer and each of two seeds, we train three runs from the same starting weights:

- **math-only:** every update uses only math;
- **shared-state:** every update uses math and puzzles, and one optimizer state serves both tasks;
- **separate-state:** every update uses math and puzzles, but each task has its own optimizer state and its own gradient clip.

All runs see the same math items in the same order and run for 128 rounds (512 updates). "Points" means percentage points throughout.

**The noise standard comes first.** We trained one Adam math-only run twice, with the same seed, data and code, so the copies differ only by GPU nondeterminism. Even so, the second copy is 4.85 points higher in math training success over rounds 1–128, and up to 4.3 points different on held-out math. We call a single-seed effect "beyond noise" only if it is larger than this gap. Most effects in this study are of a similar size.

The main findings are these.

1. **Adam: puzzles go with slower math learning on the training items, but the size is not resolved.** Shared-state runs are 3.03 points (seed 0) and 5.08 points (seed 1) below math-only over rounds 1–128. Only seed 1 is beyond noise, and only a little. Meanwhile, puzzle training success rises from about 10% to 78–79%.
2. **SOAP: the two seeds disagree** (−3.25 and +1.12 points, both within noise). Puzzle training success rises to 65–84%.
3. **Muon: puzzles go with faster math learning (+7.04 and +6.79 points), a little beyond noise.** But the Muon math-only runs stop improving after 32–48 rounds and lose most of their learning signal. Against this degraded reference, the result does not show that puzzles help. Muon also learns the puzzles less well.
4. **Held-out math shows no loss with puzzles.** At round 128, it is equal to or higher than math-only in all four Adam and SOAP pairs; three differences are beyond noise. Held-out puzzle success in the same runs reaches 39.6–52.0%, against 3.2% before training.
5. **For Adam, the shared optimizer state shrinks the math update about as predicted, but learning barely changes.** In rounds 9–64, the math part of the update is 0.35–0.48 of its math-only size; the pre-registered square-root prediction gives 0.32–0.36. Later, the two move apart. A two- to three-fold smaller math update goes with only a few points less math success.
6. **We find no sign of gradient conflict.** The cosine between the math and puzzle gradients is close to zero for every optimizer.
7. **Separate optimizer states restore the size of the math update for Adam and SOAP, but not math learning in a consistent way.** For Muon, both separate-state runs lose almost all their math learning.
8. **Puzzle results are noisy.** Restarting one run with identical settings changed its puzzle training success by 26.9 points in one 16-round block, but its math success by only 2.6 points.
9. **Phase B produced no training data.** Its item screening is reported, but no claim about thinking mode can be made.

## 1. Introduction

### 1.1 The question

Reinforcement learning (RL) from verifiable rewards now trains many reasoning models, often on several tasks in one run. If one task slows the learning of another, the mix wastes compute. This slowdown is often called interference.

Interference can come from at least four sources:

- **Gradient conflict.** The two tasks push the weights in opposite directions, so their updates cancel.
- **Shared optimizer state.** Adaptive optimizers keep running statistics of past gradients. When two tasks share these statistics, one task can change the step size of the other.
- **Shared gradient clipping.** Training usually caps the total gradient size. If one task makes the total large, the cap shrinks the other task's gradient too.
- **Missing learning signal.** RL on hard problems learns only from attempts that sometimes succeed. If a task gives no usable signal, the model cannot learn it, whatever the other task does.

These sources predict different things. This study measures each one, and compares three optimizers whose step rules differ.

### 1.2 Why the optimizer matters

Adam divides each weight's update by the square root of a running mean of squared gradients. This running mean is the **second moment**. It is part of the **optimizer state**, the statistics an optimizer carries from one update to the next. Adam also keeps a running mean of gradients, the **first moment** or momentum.

When math and puzzles share one second moment, both tasks' gradients add to it. The math update is then divided by a larger number. Let **s** be the math share of the second moment. If puzzles raise the second moment by a factor 1/s, the math update shrinks by the factor **√s**. For example, if puzzles contribute three quarters of the second moment, s = 0.25 and the math update halves. We pre-registered this **square-root prediction** for Adam before training.

The other two optimizers scale updates in different ways:

- **SOAP** runs Adam in a rotated coordinate system. A second set of statistics chooses the rotation, which is refreshed every 10 updates. We expected SOAP to behave like Adam.
- **Muon** keeps a momentum matrix for each weight matrix. It replaces this matrix with the nearest orthogonal matrix and scales the result to a fixed size. Every Muon update thus has about the same size, whether the gradient is strong, weak or absent. Muon uses AdamW, a form of Adam, for the embedding, the output layer and all one-dimensional weights (18% of all weights).

### 1.3 Research questions

1. Does adding hard puzzles slow math learning under GRPO?
2. If so, through which mechanism: gradient conflict, the shared optimizer state, the shared clip, or missing signal?
3. Does the answer depend on the optimizer?
4. Do separate optimizer states, with a separate clip for each task, remove a slowdown?

### 1.4 Scope of the study

The study planned four phases. Phases A and B use Qwen3-1.7B with thinking mode off and on. Phases C and D use Qwen3-4B. Thinking mode lets the model write a long reasoning trace before its answer.

- **Phase A** (thinking off) is complete: 19 runs of 128 rounds. Sections 2–7 report it.
- **Phase B** (thinking on) was stopped during item screening, when the compute cluster went offline. No Phase B run trained. Section 8 reports what was done.
- **Phases C and D** were cancelled by the study owner.
- **SGD with momentum** was in the original plan. It was removed from scope mid-study, to give its compute to the other three optimizers. Appendix B shows its partial runs as exploratory data.

## 2. Methods

### 2.1 Model and training method

All runs start from the same Qwen3-1.7B weights, with thinking mode off. We train with **GRPO** (Group Relative Policy Optimization). For each problem, the model samples a group of 16 answers. Each answer gets a reward of 1 if correct and 0 if not. An answer's **advantage** is its reward minus the group's mean reward, divided by the group's standard deviation. A correct answer in a group with many failures thus gets a large positive advantage.

A group in which all 16 answers are right, or all are wrong, has zero advantage everywhere. It gives no gradient. We call a group with mixed outcomes **informative**. On hard problems, most groups are all wrong, so the share of informative groups limits how fast the model can learn.

The loss is the standard clipped policy-gradient objective. It compares each answer's probability under the current weights with its probability under the weights at the start of the round. This probability ratio is clipped to the range 0.8–1.2. There is no KL penalty and no entropy bonus.

### 2.2 Tasks and examples

**Math.** Math items come from Omni-MATH (difficulty 4 or higher, numeric answers) and from AIME. Math-Verify, a standard math grader, checks the final answer, with a numeric fallback. An example training item:

> Find the largest integer *n* such that 3^512 − 1 is divisible by 2^*n*. (Answer: 11.)

**Puzzles.** Puzzle items come from four Reasoning Gym tasks at hard settings: word sorting, letter jumbles, spelling words backward, and Caesar ciphers. Each task has a programmatic checker. An example training item:

> Spell this word backward (example: sun -> nus): dumbness. (Answer: ssenbmud.)

This task is easy for a person but hard for a language model, which reads text in multi-letter pieces rather than single letters. Puzzles are thus a different skill from math, with clear answers that a program can check.

Every prompt asks the model to show its working and to put its final answer in a box. The grader reads only the boxed answer. An answer without a box scores zero.

### 2.3 Item selection

We want items that are hard but not hopeless for the starting model. To measure difficulty, we **screen** each candidate item: the starting model samples up to 64 answers, stopping early at the sixth success. Let k be the number of correct answers among the 64. An item is **eligible** when it has all 64 answers and k ≤ 5, a success rate of at most 7.8%. Invalid and truncated answers count as failures.

From the eligible items, a seeded random draw selects 64 items per split. The draw aims for 11, 11, 11, 11, 10 and 10 items with k = 0, 1, 2, 3, 4 and 5. This balance spreads difficulty evenly, so that some items give signal early and others later.

Each task has four separate item sets:

- **training items** (64), used in training;
- **held-out items** (64), never trained on, used to measure generalization;
- **development items**, used to choose settings such as learning rates and puzzle difficulty;
- **a common panel** of unscreened items (64 math, 62 puzzles), which shows performance on a typical, easier mix.

No setting was chosen on held-out items. Before training, the model scores 4.10% on held-out math and 3.22% on held-out puzzles.

### 2.4 Training protocol

In each round, the model first samples 16 answers for each of 8 math items, and in the mixed runs also for 8 puzzle items. Four updates follow, each using 2 items (32 answers) per task. An 8-round block visits each of the 64 training items once. A run has 128 rounds, or 512 updates.

Each task's loss is the mean over its 32 answers. In the mixed runs, the math and puzzle losses are added, not averaged, so math keeps the same loss weight with or without puzzles.

**Gradient clipping** scales the gradient down to a total length (norm) of 1.0 whenever it is longer. We say clipping **binds** when this happens.

**Decoding.** Answers are sampled at temperature 1.0, with no other change to the model's probabilities, up to 8,192 new tokens. An answer that reaches this limit is **truncated** and scores zero.

**Precision and pairing.** Weights, gradients and optimizer states are kept in 32-bit floating point (fp32); the forward and backward passes use 16-bit arithmetic (bf16). Within a seed, every run sees the same math items in the same order, with the same sampling seeds. Every run used one NVIDIA L40S GPU.

**Restarts.** A storage failure stopped three runs. Each went on from a full fp32 checkpoint with its optimizer state, or restarted from round 1. A round that ran twice counts once, from its second run.

### 2.5 Conditions and paired comparisons

- **Math-only.** Each update uses only math answers.
- **Shared-state.** Each update adds the math and puzzle gradients. One clip applies to the sum, and one optimizer state serves both tasks.
- **Separate-state.** The tasks share the network but nothing else. Each task's gradient is clipped on its own and has its own optimizer state. The two task updates are then added, with the same learning rate as the other conditions.

We compare runs with the same optimizer and seed:

| Comparison | Definition | Question |
|---|---|---|
| Effect of puzzles | shared-state − math-only | Do puzzles slow math? |
| Effect of separate states | separate-state − shared-state | Do separate states remove a slowdown? |
| Remaining effect | separate-state − math-only | Is a slowdown left with separate states? |

A negative effect of puzzles means slower math with puzzles. We have no puzzle-only runs, so we cannot say whether math slows puzzle learning.

### 2.6 Optimizers and learning rates

All optimizers use a constant learning rate, no weight decay, and the clip at norm 1.0.

| Optimizer | Main settings | Learning rate |
|---|---|---|
| Adam | moment decay rates 0.9 and 0.999 | 2e-6 (reference) |
| SOAP | as Adam; rotation refreshed every 10 updates | 4e-6 |
| Muon | momentum 0.95; update scaled to the size of an AdamW update | 1.2e-5 |

We did not choose learning rates by reward. Short pilot runs on training items measured **policy drift**: how much each optimizer changes the model's output probabilities on a fixed set of probe answers. For each optimizer, we chose the stable rate whose drift was closest to that of Adam at 2e-6. Two caveats follow:

- **SOAP runs below matched drift.** At 4e-6 it moves the probe about seven times less than Adam. The next rate on the grid (1.2e-5) was unstable.
- **Muon runs at the largest stable rate on the grid.** At the next rate (3.6e-5), puzzle success fell to near zero and answers grew longer.

### 2.7 Measures

**Math training success** is the primary outcome. At the start of each round, before its updates, the model samples 128 math answers. Training success is the share of these answers that are correct. The same measure exists for puzzles in the mixed runs.

**The paired effect** of one run against another is the mean, over rounds 1 to R, of their per-round difference in training success. The headline horizon is rounds 1–128, the full run. We also report rounds 1–64, the pre-registered window, and rounds 1–96, the horizon of an earlier report.

**Held-out pass@1.** After every 16 rounds, each run answers every held-out math and puzzle item 16 times. Pass@1 is the mean success over these answers: the chance that one sampled answer is correct. We compare two runs item by item.

**Learning signal.** For each update, we record the share of informative math groups, and whether the update has any math gradient at all. From the starting model's success rates, we expect about 41% of math groups to be informative.

**Relative math update size.** In a shared-state run, we split the update exactly into a math part and a puzzle part, using diagnostic copies of the first moment that do not change training. The split is exact for Adam and SOAP, but for Muon only on the 18% of weights that use AdamW. The relative math update size is the size of the math part divided by the size of the paired math-only update, averaged over 8-round blocks. A value of 1 means no shrinkage.

**Math share s (Adam).** We keep separate running means of the squared math and puzzle gradients, summed over all weights. s is the math sum divided by the total; here it lies between about 0.10 and 0.28. The square-root prediction states that the relative math update size equals √s.

**Gradient alignment** is the cosine between the math and puzzle gradients, before and after the optimizer's transform. A cosine near −1 means conflict; near 0 means no relation.

**Stalls.** A stall is two adjacent 8-round blocks in which the shared-state run gains at most 2 points of math training success and trails math-only by at least 5 points in both. The **depth** is the largest gap in any stall. **Recovery** is the first block after the first stall with a gap below 5 points. Two other threshold pairs (1 and 3 points; 3 and 7 points) test sensitivity.

**Intervals.** Our bootstrap intervals over rounds and over held-out items show only round-to-round and item-to-item variation. They exclude GPU nondeterminism and seed-to-seed variation, which Section 3 shows to be large. We therefore do not use them to judge effects.

## 3. The noise standard

Every comparison in this study rests on one question: how much do two runs differ when nothing but chance differs? Two seeds per condition cannot answer it well, so we trained one control directly.

**The repeat.** We ran one Adam math-only run a second time, with the same seed, items, code and GPU type. Only GPU nondeterminism differs: a GPU does not always add numbers in the same order, and sampling amplifies the tiny differences. We call the second copy "the repeat".

The repeat is above its original in every 16-round block. Its gaps are these:

| Measure | Gap of the repeat over the original |
|---|---|
| Math training success, rounds 1–64 | +3.98 points |
| Math training success, rounds 1–96 | +4.62 points |
| Math training success, rounds 1–128 | +4.85 points |
| Math training success, single 16-round blocks | +1.2 to +7.7 points |
| Held-out math, any evaluation round | −1.8 to +4.3 points |
| Common panel math, round 128 | +6.4 points |

The two copies also differ in answer length. At round 128, the repeat truncates 5% of its held-out math answers; the original truncates 22%.

This gap matters for how we read every result. The bootstrap interval over rounds for the repeat against its original runs from 3.74 to 6.24 points. It excludes zero, yet nothing but chance differs. An interval that excludes zero is thus not evidence of an effect here.

**The noise rule.** A single-seed effect is **beyond noise** only if it is larger than the repeat's gap for the same measure and horizon. We say "a little larger" when it is less than twice the gap, and "about twice" near twice the gap. For held-out math we use the largest gap at any round (4.3 points). For one 16-round block, and for stall depths, we use 7.7 points.

**Puzzle noise.** The repeat is a math-only run, so it gives no noise gap for puzzles. A different event did. One SOAP separate-state run had to restart from round 1 after the storage failure. Both attempts had the same seed, items, settings and item schedule, and they matched in round 1. Their code differed only in how checkpoints are saved, which does not change training. In rounds 81–96, the two attempts differ by 2.6 points in math training success (33.9% against 36.5%), within the math noise. But they differ by 26.9 points in puzzle training success (43.2% against 70.1%).

GPU nondeterminism alone thus produced a 26.9-point puzzle difference. We therefore do not judge single-seed differences in puzzle training success between two mixed runs against noise. The differences between puzzle-trained and math-only runs on held-out puzzles are of another order: 12 points or more at round 64 and later.

**One assumption.** The repeat is one pair of Adam math-only runs. We apply its gap to SOAP, Muon and the mixed runs as an assumption. We do not know whether their noise is the same. The mean of two seeds has less noise than one seed, but one repeat cannot measure how much less. We therefore judge single seeds, not seed means.

## 4. Adam

Adam is the reference optimizer and the subject of the pre-registered hypotheses.

### 4.1 Optimization

![Figure 1](figures/curves_adam.png)

*Figure 1. Adam: math training success (top) and puzzle training success (bottom) per round. Thin lines show single rounds; thick lines show 8-round trailing means. The shared-state runs (orange) trail math-only (blue) on math for most of training, while their puzzle success rises to about 80%.*

**Learning.** Table 1 gives the start and end of each Adam run, with math and puzzles side by side.

| Run | Math training success, rounds 1–16 → 113–128 | Puzzle training success, rounds 1–16 → 113–128 | Held-out math, round 128 | Held-out puzzles, round 128 |
|---|---|---|---|---|
| Math-only, seed 0 | 5.1 → 36.2 | — | 7.3 | 3.2 |
| Math-only, seed 0 (repeat) | 6.3 → 40.3 | — | 11.6 | 1.5 |
| Math-only, seed 1 | 5.5 → 30.6 | — | 10.2 | 4.4 |
| Shared-state, seed 0 | 4.8 → 29.7 | 11.1 → 77.9 | 16.0 | 52.0 |
| Shared-state, seed 1 | 4.9 → 29.7 | 9.8 → 78.8 | 10.4 | 51.8 |
| Separate-state, seed 0 | 5.6 → 24.2 | 13.4 → 64.7 | 9.1 | 43.4 |
| Separate-state, seed 1 | 5.8 → 29.3 | 10.4 → 65.9 | 8.6 | 35.1 |

*Table 1. Adam outcomes, in %. Training success is the mean over a 16-round block.*

All Adam runs learn math steadily, from about 5% to 24–40%. The shared-state runs also learn the puzzles well, from about 10% to nearly 80%. Table 2 gives the paired effects on math.

| Paired effect on math training success | Seed 0 | Seed 1 |
|---|---|---|
| Puzzles (shared − math-only), rounds 1–64 | −1.51 (within noise) | −5.92 (a little larger) |
| Puzzles (shared − math-only), rounds 1–96 | −2.39 (within noise) | −6.01 (a little larger) |
| Puzzles (shared − math-only), rounds 1–128 | −3.03 (within noise) | −5.08 (a little larger) |
| Separate states (separate − shared), rounds 1–128 | −1.11 (within noise) | +5.62 (a little larger) |
| Remaining (separate − math-only), rounds 1–128 | −4.14 (within noise) | +0.53 (within noise) |

*Table 2. Adam paired effects, in points, judged against the repeat's gap (3.98, 4.62 and 4.85 points for the three horizons).*

On every horizon, both shared-state seeds are below math-only. Seed 0 is always within the noise. Seed 1 is always a little larger than the noise. The direction thus agrees across seeds, but the size is not resolved.

The gap does not close in the same way on both seeds. In rounds 81–96, 97–112 and 113–128, shared-state trails math-only by 2.3, 3.5 and 6.5 points on seed 0, and by 4.5, 3.6 and 0.9 points on seed 1. Single 16-round blocks of the repeat and its original differ by up to 7.7 points, so these late gaps are all within noise.

**Learning signal.** Puzzles do not starve Adam of math signal. In every Adam run, informative math groups start at 41–46% in rounds 1–16 and reach 55–66% in rounds 113–128. This rise reflects learning: as items move away from zero success, more groups have mixed outcomes. Updates with no math gradient become rare by rounds 113–128: 12–20% of updates in the math-only runs, and 9–11% in the shared-state runs (Figure 2).

![Figure 2](figures/signal.png)

*Figure 2. Math learning signal per 16-round block. Top: share of updates with no math gradient. Bottom: share of informative math groups; the dash-dot line marks the 41% expected from the starting model. Adam and SOAP gain signal as they learn. Muon loses it.*

**Gradient alignment and clipping.** The math and puzzle gradients are almost unrelated: their cosine is about 0.005 before Adam's transform and about 0.0004 after it (Figure 3). We see no sign of conflict. The test is weak, however. With 1.7 billion weights, near-zero cosines are expected even for related tasks.

![Figure 3](figures/mechanism.png)

*Figure 3. Gradient alignment and clipping per 8-round block. Top: cosine between the math and puzzle gradients. Middle: the same cosine after the optimizer's transform. Bottom: share of updates in which clipping binds (for separate-state runs, the clip of the math gradient alone). All cosines stay near zero. Clipping binds far more often when the tasks share one clip.*

The shared clip binds on 78.4% of Adam shared-state updates, against 8.2% of math-only updates, and on average scales the summed gradient by 0.64. The puzzle gradient drives this: with separate clips, the math gradient alone binds on 15.0% of updates, the puzzle gradient on 68.6%. This clipping may matter less than it seems. Adam divides by the root of its second moment, so a constant scale on all gradients cancels out. The clip changes Adam's update only when its scale varies from one update to the next.

**Weight movement and the square-root prediction.** With a shared state, the math part of the update is much smaller than the math-only update (Figure 4). The relative size moves in three phases:

- **Rounds 1–8:** 0.51–0.68 of the math-only size, well above √s (about 0.36).
- **Rounds 9–64:** 0.35–0.48, two to three times smaller than math-only. The prediction √s is 0.32–0.36. The measured size is 0.01–0.14 above it.
- **Rounds 65–128:** the measured size rises to 0.48–0.70. √s also rises, to 0.35–0.53, but more slowly. The measured size is now 0.09–0.25 above the prediction.

With separate states, the math update is 0.91–1.22 of its math-only size. Separate states thus restore the full math update, as predicted.

![Figure 4](figures/norm_ratio.png)

*Figure 4. Relative math update size per 8-round block (1 = the size in the paired math-only run). Black crosses: the square-root prediction √s for Adam. Shared-state runs (orange) sit close to the prediction in rounds 9–64 and above it later. Separate-state runs (green) stay near 1.*

The square-root prediction thus describes the shrinkage in the middle of training, but not at the start or the end; we have not analysed why. More important is what the shrinkage does *not* do. The math update is two to three times smaller with puzzles, yet math training success is only a few points lower. We have not tested why learning responds so weakly to update size.

**Stalls.** The stall rule flags stalls on both seeds.

- Seed 0: stalls start at rounds 49, 65 and 113. The depth is 7.0 points. The first recovery is in rounds 81–88, but a new stall starts at round 113.
- Seed 1: stalls start at rounds 25, 41 and 73. The depth is 10.2 points. The first recovery is in rounds 89–96.
- The looser rule (1 and 3 points) also flags both seeds. The stricter rule (3 and 7 points) flags seed 1 only.

Only the seed-1 depth (10.2) is larger than the largest single-block gap of the repeat (7.7). The rule also flags the separate-state seed-0 run against math-only from round 89, 12.9 points deep, with no recovery by round 128. The separate-state seed-1 run has no stall.

**Separate states.** Separate states give no consistent result for Adam. For seed 1, they are 5.62 points above shared-state over rounds 1–128 (+6.82 over rounds 1–96), a little beyond noise, and equal to math-only. For seed 0, they are 1.11 points below shared-state and 4.14 points below math-only, both within noise. The seeds disagree, so we cannot say that separate states remove the slowdown.

With separate states, puzzle training success is lower late in training: 64.7% and 65.9% in rounds 113–128, against 77.9% and 78.8% with a shared state. Given the puzzle noise (Section 3), we do not judge this difference.

### 4.2 Generalization

Held-out math tells a different story from training success: with puzzles, held-out math is not lower at the end of training.

- **Seed 0.** The shared-state run is ahead of math-only by 8.7 points at round 128 (16.0% against 7.3%) and by 8.9 points at round 96. Both are about twice the held-out noise (4.3). It is also ahead by a little more than the noise at rounds 64 (+4.8), 80 and 112.
- **Seed 1.** The two runs are equal at round 128 (10.4% against 10.2%, +0.2). In the middle of training, the shared-state run was lower: −4.7 points at round 48 (a little larger than the noise) and −3.3 points at round 64 (within noise).
- **Separate states** give no held-out math difference beyond noise on either seed (+1.8 and −1.6 points at round 128).

![Figure 5](figures/heldout.png)

*Figure 5. Held-out pass@1 for math (top) and puzzles (middle), and the share of truncated held-out math answers (bottom), per run. The star marks the starting model. Adam and SOAP improve held-out math over training. Muon improves it only up to round 16.*

**Puzzles.** At round 128, held-out puzzle pass@1 is 52.0% and 51.8% with a shared state, and 43.4% and 35.1% with separate states. The math-only runs stay at 3.2% and 4.4%, close to the 3.2% before training. Puzzle skill learned on the training puzzles thus transfers to new puzzles.

**Truncation.** Answer length depends strongly on the training path, even within one seed. At round 128, 21–23% of held-out math answers are truncated in the shared-state runs and 22–28% in the math-only runs. The repeat truncates only 5%, against 22% for its original. Because truncated answers score zero, pass@1 mixes skill with answer length.

### 4.3 Cost

A mixed round samples twice as many answers as a math-only round. Puzzle answers are shorter than math answers (about 1,200–1,400 tokens against 3,200–3,700 in the shared-state runs). A shared-state round thus takes only 1.2–1.7 times as long as a math-only round.

| Condition | Seconds per round | GPU-hours for 128 rounds |
|---|---|---|
| Math-only (including the repeat) | 265–403 | 13.7–23.3 |
| Shared-state | 498–558 | 25.9–29.1 |
| Separate-state | 491–624 | 25.8–33.0 |

*Table 3. Adam cost. GPU-hours count training rounds and held-out evaluation, not start-up or checkpoint time.*

At an equal number of generated tokens, the math-only runs reach higher math training success, because a mixed run spends part of its tokens on puzzles (Figure 6). The mixed runs buy a large puzzle skill with this extra compute.

![Figure 6](figures/cost_tokens_adam.png)

*Figure 6. Adam: math training success against the total number of generated tokens, all tasks. For the same token budget, math-only runs are ahead on math.*

### 4.4 Limitations specific to Adam

The separate-state condition changes the optimizer state and the clip at the same time. It therefore cannot tell which of the two matters. The square-root test uses one learning rate and two seeds. The test for gradient conflict uses whole-model cosines only.

## 5. SOAP

SOAP applies Adam's step rule in a rotated coordinate system, which adapts to the correlations between weights. We expected it to behave like Adam.

### 5.1 Optimization

![Figure 7](figures/curves_soap.png)

*Figure 7. SOAP: math and puzzle training success per round. The three conditions stay close on math. Puzzle success differs widely between runs.*

**Learning.** Table 4 gives the start and end of each SOAP run.

| Run | Math training success, rounds 1–16 → 113–128 | Puzzle training success, rounds 1–16 → 113–128 | Held-out math, round 128 | Held-out puzzles, round 128 |
|---|---|---|---|---|
| Math-only, seed 0 | 4.3 → 42.2 | — | 8.4 | 2.5 |
| Math-only, seed 1 | 6.3 → 42.6 | — | 6.2 | 2.3 |
| Shared-state, seed 0 | 4.7 → 41.1 | 6.0 → 84.2 | 15.4 | 46.9 |
| Shared-state, seed 1 | 5.6 → 42.4 | 9.7 → 64.6 | 11.1 | 39.6 |
| Separate-state, seed 0 | 5.5 → 41.2 | 10.0 → 74.1 | 12.4 | 45.4 |
| Separate-state, seed 1 | 5.4 → 43.6 | 6.4 → 49.0 | 8.9 | 28.3 |

*Table 4. SOAP outcomes, in %.*

SOAP reaches the highest math training success in the study, 41–44% in rounds 113–128 in every run. The shared-state seed-0 run also reaches the highest puzzle training success, 84.2%.

| Paired effect on math training success | Seed 0 | Seed 1 |
|---|---|---|
| Puzzles (shared − math-only), rounds 1–64 | −1.76 (within noise) | +0.38 (within noise) |
| Puzzles (shared − math-only), rounds 1–96 | −3.46 (within noise) | +1.18 (within noise) |
| Puzzles (shared − math-only), rounds 1–128 | −3.25 (within noise) | +1.12 (within noise) |
| Separate states (separate − shared), rounds 1–96 | +5.59 (a little larger) | −1.42 (within noise) |
| Separate states (separate − shared), rounds 1–128 | +4.83 (within noise) | −1.03 (within noise) |
| Remaining (separate − math-only), rounds 1–128 | +1.57 (within noise) | +0.09 (within noise) |

*Table 5. SOAP paired effects, in points. We have no SOAP repeat, so the noise rule uses the Adam repeat.*

The two seeds disagree, and all effects of puzzles are within noise. For seed 0, math is lower with puzzles on every horizon. For seed 1, it is higher. Shared-state seed 1 is ahead of math-only in every 16-round block from rounds 49 to 112 (by 1.3 to 3.2 points), and equal in rounds 113–128.

For seed 0, the gap opens and then closes. Shared-state trails math-only by 8.1 points in rounds 81–96, by 4.1 points in rounds 97–112 and by 1.1 points in rounds 113–128. The 8.1-point gap is a little larger than the largest single-block gap of the repeat (7.7).

**Learning signal.** As with Adam, puzzles do not reduce the math signal. In all SOAP runs, informative math groups rise from 41–54% in rounds 1–16 to 55–65% in rounds 113–128. Updates with no math gradient fall to 16% and 17% in the math-only runs.

**Gradient alignment and clipping.** After SOAP's transform, the cosine between the task gradients is about zero (0.0001 or less in size). The shared clip binds on 60.7% of shared-state updates, against 11.9% of math-only updates. As with Adam, the puzzle gradient drives it. With separate clips, the math gradient alone binds on 10.5% of updates and the puzzle gradient on 54.4%.

**Weight movement.** With a shared state, the relative math update size is 0.51–0.80. With separate states, it is 0.83–1.25 (Figure 4). The shared state thus shrinks the SOAP math update too, but less than for Adam. We pre-registered the square-root prediction for Adam only, so we make no √s comparison for SOAP.

**Stalls.** The stall rule flags one stall for seed 0, in rounds 73–88. It is 7.2 points deep, with recovery in rounds 97–104. The other two threshold pairs do not flag it. No stall is flagged for seed 1, or for either separate-state run.

**Separate states.** For seed 0, separate states are 4.83 points above shared-state over rounds 1–128. This is within the noise, just below the gap of 4.85. Over rounds 1–96, the same gain (+5.59) was a little larger than the noise. The separate-state seed-0 run is close to math-only (+1.57). For seed 1, separate states make no difference.

With separate states, puzzle training success is again lower in rounds 113–128: 74.1% and 49.0%, against 84.2% and 64.6% with a shared state. This seed-1 gap may be puzzle noise. The first attempt of the same separate-state run scored 70.1% in rounds 81–96, above the shared-state run's 58.5%.

### 5.2 Generalization

Held-out math is equal or higher with puzzles for both SOAP seeds.

- **Seed 0.** The shared-state run reaches 15.4% at round 128, against 8.4% for math-only (+7.0 points, a little larger than the noise). The separate-state run reaches 12.4% (+4.0, within noise).
- **Seed 1.** The shared-state run reaches 11.1%, against 6.2% for math-only (+5.0 points, a little larger than the noise). It is also ahead by a little more than the noise at rounds 80 (+4.9), 96 (+4.4) and 112 (+6.4). The separate-state run reaches 8.9% (+2.7, within noise).
- The separate-state seed-0 run is a little more than the noise above math-only at rounds 48, 80, 96 (+6.1) and 112.

For SOAP seed 0, the two measures thus point in opposite directions. Math training success is lower with puzzles, but held-out math is higher. Section 7.2 discusses this.

**Puzzles.** At round 128, held-out puzzle pass@1 is 46.9% and 39.6% with a shared state, and 45.4% and 28.3% with separate states. The math-only runs stay between 1.2% and 6.7% at every evaluation.

### 5.3 Cost

| Condition | Seconds per round | GPU-hours for 128 rounds |
|---|---|---|
| Math-only | 273–309 | 14.2–16.3 |
| Shared-state | 503–707 | 24.4–37.4 |
| Separate-state | 504–623 | 24.4–31.0 |

*Table 6. SOAP cost.*

A SOAP mixed round takes 1.6–2.3 times as long as the paired math-only round. This ratio is larger than for Adam. We have not analysed where the extra time goes. Puzzle answer length also varies widely: the shared-state seed-1 run writes puzzle answers of 2,252 tokens on average, against 739 for seed 0. The separate-state SOAP runs need the largest checkpoints in the study (about 126 GB), because they keep two full SOAP states.

### 5.4 Limitations specific to SOAP

SOAP runs below matched drift. Its rate moves the model about seven times less than Adam's, and the next rate was unstable. The noise rule borrows the Adam repeat. The square-root prediction was not defined for SOAP's rotated coordinates.

## 6. Muon

Muon scales every matrix update to a fixed size. A weak or missing gradient thus still produces a full-size step, driven by momentum. This property turns out to dominate the Muon results.

### 6.1 Optimization

![Figure 8](figures/curves_muon.png)

*Figure 8. Muon: math and puzzle training success per round. The math-only runs (blue) stop improving after about 40 rounds. The separate-state runs (green) fall toward zero after about round 48. The shared-state runs (orange) stay highest on math.*

**Learning.** Table 7 gives the start and end of each Muon run, with the best 16-round block for math.

| Run | Math training success, rounds 1–16 → best block → 113–128 | Puzzle training success, rounds 1–16 → 113–128 | Held-out math, round 128 | Held-out puzzles, round 128 |
|---|---|---|---|---|
| Math-only, seed 0 | 7.1 → 9.5 → 6.6 | — | 1.6 | 2.8 |
| Math-only, seed 1 | 6.7 → 12.8 → 9.3 | — | 1.3 | 4.7 |
| Shared-state, seed 0 | 6.1 → 18.4 → 14.1 | 11.7 → 34.2 | 3.8 | 15.0 |
| Shared-state, seed 1 | 9.0 → 20.7 → 13.3 | 17.1 → 51.3 | 2.0 | 20.9 |
| Separate-state, seed 0 | 5.1 → 11.3 → 0.0 | 14.9 → 20.0 | 0.0 | 7.4 |
| Separate-state, seed 1 | 7.2 → 15.8 → 2.3 | 13.3 → 38.8 | 0.7 | 14.9 |

*Table 7. Muon outcomes, in %. The separate-state seed-0 run has one correct math answer in rounds 113–128 (0.05%).*

Muon behaves very differently from Adam and SOAP. Its math-only runs improve for 32–48 rounds and then decline. Its shared-state runs climb higher, to about 18–21%, and decline late. Its separate-state runs lose their math learning almost entirely.

| Paired effect on math training success | Seed 0 | Seed 1 |
|---|---|---|
| Puzzles (shared − math-only), rounds 1–64 | +2.87 (within noise) | +4.66 (a little larger) |
| Puzzles (shared − math-only), rounds 1–96 | +5.60 (a little larger) | +6.81 (a little larger) |
| Puzzles (shared − math-only), rounds 1–128 | +7.04 (a little larger) | +6.79 (a little larger) |
| Separate states (separate − shared), rounds 1–96 | −8.16 (a little larger) | −7.64 (a little larger) |
| Separate states (separate − shared), rounds 1–128 | −10.17 (about twice) | −9.18 (a little larger) |
| Remaining (separate − math-only), rounds 1–128 | −3.12 (within noise) | −2.39 (within noise) |

*Table 8. Muon paired effects, in points.*

With puzzles, Muon math training success is higher on both seeds, a little beyond noise. This result needs care, because the reference is weak. The rest of this section shows why.

**Learning signal.** The Muon math-only runs lose their learning signal (Figure 2).

- For seed 0, the share of updates with no math gradient rises from 31% in rounds 1–16 to 88% in rounds 97–112. Over the same rounds, informative math groups fall from 41% to 6%.
- For seed 1, updates with no math gradient rise from 31% to 55%, and informative groups fall from 45% to 26%.
- In both runs, answers grow longer. In rounds 1–16, 2% of math training answers are truncated. This share reaches 59% in rounds 97–112 (seed 0) and 48% in rounds 81–96 (seed 1).

In contrast, the Adam and SOAP math-only runs gain signal: their updates with no math gradient fall to 12–20% by rounds 113–128.

The Muon shared-state runs also lose math signal, but more slowly. Their updates with no math gradient rise from 25–28% in rounds 1–16 to 53–61% in rounds 113–128. The separate-state runs lose it fastest: at their worst, 100% (seed 0) and 95% (seed 1) of updates have no math gradient.

**Why does Muon lose its math learning?** We examined the training logs for the order of events. This check came after the results were known, so it is exploratory.

*First: is the Muon update smaller when there is no math signal?* No. Within each 16-round block, a Muon update with no math gradient is 0.97–1.07 times the size of one with a gradient; for Adam and SOAP, the ratio is 0.71–0.98. Because Muon scales each update to a fixed size, momentum from earlier updates moves the weights as far as a new gradient does. This matters late in Muon training, when up to 88–100% of updates have no math gradient. (Pooled over whole runs, the ratios are closer: 0.87–1.00 for Muon against 0.82–0.89 for Adam and SOAP. The pooled ratio mixes early and late rounds, so the per-block ratio is the fair comparison.)

*Second: do answers grow longer before or after the signal fades?* Before. In the Muon math-only runs, math answers grow by about 1,500–1,700 tokens from rounds 1–16 to rounds 17–32 (from 2,604 to 4,095 and from 2,463 to 4,144 tokens). Over the same rounds, the share of updates with no math gradient changes by only +7 and −8 points. Across 8-round blocks, neither measure clearly predicts a later rise in the other, in Muon or in Adam and SOAP. But in Muon runs the two rise together (rank correlation 0.37–0.92), while in the Adam and SOAP math-only runs they move in opposite directions (−0.75 to −0.18). Adam answers also get longer, but Adam math success rises, so its share of updates without a gradient falls.

The data fit this order of events. Muon answers get longer early. Truncated answers score zero, so more math groups are all wrong, and fewer updates carry a math gradient. When the signal is gone, Muon still moves the weights at full size, with no math gradient to correct the direction.

The data do not show why Muon answers get longer early. The fixed update size alone cannot be the cause, because Muon steps are full size from the start, also when the math signal is strong. These are correlations over 16 blocks per run, not proof of a cause. A test needs new runs, for example Muon at a lower learning rate, or Muon that skips the update when the math gradient is zero.

**What this means for the effect of puzzles.** Two untested explanations fit the positive effect. In a shared-state run, the puzzle gradient still moves the weights when the math gradient is zero. Or the math-only reference is so degraded that almost any change looks like help. Either way, the result does not show that puzzles help math.

**Gradient alignment and clipping.** The cosine between the raw math and puzzle gradients is about 0.01. The shared clip binds on 51.0% of shared-state updates, against 5.3% of math-only updates. With separate clips, the math gradient alone binds on 2.6% of updates and the puzzle gradient on 35.3%.

**Weight movement.** The Muon shared-state update cannot be split exactly by task (only 18% of weights), so we give no relative math update size for it. In the separate-state runs, the math update is exact. Through round 104, it stays at 0.86–1.06 of the math-only size in both runs. For seed 0, this holds even in rounds 65–104, when the run had no math gradient at all. Only in the last 24 rounds of seed 0 does it fall, to 0.86, 0.46 and 0.31.

The separate-state Muon update is also larger overall, as we predicted before the runs: each task's update is scaled to full size on its own, and the two are added. In rounds 1–48, the total update size per step is about 0.10–0.11 in the separate-state runs, against about 0.08 in the shared-state and math-only runs.

**Stalls.** The stall rule flags no stall in the Muon shared-state runs, which stay ahead of math-only. It flags both separate-state runs against math-only: seed 0 from round 57 (8.8 points deep), seed 1 from round 81 (8.4 points deep). These flags describe the collapse below, not a separate effect.

**Separate states.** Both Muon separate-state runs lose their math learning.

- Seed 0 falls to 2.7% math training success in rounds 49–64, and to 0% from round 65 to round 112. Its share of truncated math answers rises from 16% (rounds 33–48) to 58%, and then to 85–95%.
- Seed 1 falls to 9.9%, 5.3%, 2.1% and 0.9% over rounds 49–112, then 2.3% in rounds 113–128. From round 81, 55–79% of its math answers are truncated.

Separate states are thus 10.17 and 9.18 points below shared-state over rounds 1–128: about twice the noise for seed 0, a little more than the noise for seed 1. But they are close to math-only (−3.12 and −2.39, within noise), which also declines. This collapse resembles the math-only collapse, but starts earlier. The negative effect of separate states may therefore show this collapse, rather than a cost of separate states as such.

Puzzle training success also stays lower with separate states: 20–39% in rounds 49–128, against 34–59% with a shared state.

### 6.2 Generalization

Muon improves held-out math only early (Figure 5).

- Both math-only runs peak at round 16, at 8.0% and 7.6%.
- Both fall below the 4.1% level before training, from round 48 (seed 0) and round 64 (seed 1). At round 128, they score 1.6% and 1.3%.
- The shared-state runs also fall, to 3.8% and 2.0% at round 128.
- The separate-state runs reach 0.0% (seed 0, 99% of answers truncated) and 0.7% (seed 1, 42% truncated) at round 128.

The differences between conditions are small. At round 16, the mixed runs are mostly lower than math-only. From round 48 on, shared-state seed 0 is 2–3.5 points higher, and seed 1 is within about 2 points. All these differences are within noise, except one. The separate-state seed-0 run is 4.4 points below math-only at round 16, a little larger than the noise.

Truncation alone does not explain Muon's low held-out math. Truncation of held-out math answers peaks at 44–47% in the math-only runs. For math-only seed 0, it falls from 44% at round 112 to 3% at round 128, but held-out math does not recover.

**Puzzles.** The Muon shared-state runs reach held-out puzzle pass@1 of 26.2% and 38.5% at their best evaluation, but fall to 15.0% and 20.9% at round 128. The separate-state runs reach 7.4% and 14.9% at round 128.

### 6.3 Cost

| Condition | Seconds per round | GPU-hours for 128 rounds |
|---|---|---|
| Math-only | 406–583 | 23.1–31.5 |
| Shared-state | 564–689 | 30.5–37.7 |
| Separate-state | 788–848 | 42.0–48.2 |

*Table 9. Muon cost.*

Muon math-only rounds are the slowest math-only rounds in the study, because their math answers are the longest (about 4,000–5,000 tokens). Muon shared-state puzzle answers average about 2,200–2,400 tokens, 1.6–2 times as long as Adam's. A shared-state round thus costs only 1.2–1.4 times a math-only round. The separate-state rounds are the slowest in the study, because most of their math answers run to the length limit.

### 6.4 Limitations specific to Muon

Muon runs one grid point below a rate that was unstable in the pilots, and its math-only collapse resembles that instability. The Muon rate may thus be near the edge of stability. We did not test other rates, schedules or Muon variants.

## 7. Comparison across optimizers

### 7.1 Optimization: does puzzle training slow math learning?

Table 10 collects the headline results, with math and puzzles side by side.

| Measure | Adam (seed 0; seed 1) | SOAP (seed 0; seed 1) | Muon (seed 0; seed 1) |
|---|---|---|---|
| Effect of puzzles on math training success, rounds 1–128 | −3.03; −5.08 | −3.25; +1.12 | +7.04; +6.79 |
| Same, mean of the two seeds | −4.06 | −1.07 | +6.92 |
| Shared-state puzzle training success, rounds 113–128 (%) | 77.9; 78.8 | 84.2; 64.6 | 34.2; 51.3 |
| Effect of puzzles on held-out math, round 128 | +8.7; +0.2 | +7.0; +5.0 | +2.2; +0.7 |
| Effect of puzzles on held-out puzzles, round 128 | +48.7; +47.4 | +44.3; +37.2 | +12.2; +16.2 |

*Table 10. Summary of the paired effects of puzzles (shared-state − math-only), in points unless marked %. Noise gaps: 4.85 points for training success over rounds 1–128; 4.3 points for held-out math. Seed means are shown for completeness; we do not judge them against the noise gap (Section 3).*

![Figure 9](figures/paired_effects.png)

*Figure 9. Paired effects on math training success for all three comparisons, at three horizons, with 95% bootstrap intervals over rounds. Points below zero mean slower math. Bars show the seed mean. The intervals do not include GPU nondeterminism, so they are narrower than the real uncertainty.*

The answer to the first research question depends on the optimizer and on the measure.

- On the training items, puzzles go with slower math for Adam (both seeds) and SOAP seed 0, and with faster math for Muon.
- Only three single-seed effects of puzzles are beyond noise over rounds 1–128: Adam seed 1 (−5.08) and both Muon seeds (+7.04, +6.79). All three are only a little larger than the noise, and the Muon effects rest on a degraded reference. Every other single-seed effect of puzzles on math training success is within noise.

The pre-registered hypothesis was that Adam shared-state training learns math more slowly. The data agree in direction on both seeds and on all three horizons. They do not establish the size, because only one seed is beyond noise.

### 7.2 Generalization: the two measures disagree

Training success uses the 64 items the model trains on; held-out pass@1 uses 64 other items of the same kind. The two do not agree. On the training items, puzzles go with slower math for Adam. On held-out items, puzzles go with no loss at round 128: held-out math is higher with puzzles by more than the noise for Adam seed 0, SOAP seed 0 and SOAP seed 1. At round 96, Adam seed 0 and SOAP seed 1 are also higher by more than the noise. The other held-out differences at these rounds are within noise.

Two explanations are possible, and we have tested neither. Puzzle training may improve general answer habits, such as format or length, which help on new items. Or math-only training may fit the training items more closely. Training success is the pre-registered primary outcome. We report both measures and do not choose between them.

**The common panel** gives a third view, on unscreened and easier items. Before training, the model scores 13.3% on panel math and 3.7% on panel puzzles. At round 128, panel math with puzzles is 2.1–8.8 points higher than math-only for Adam and SOAP. Only Adam seed 0 and SOAP seed 1 (+8.8 each) are a little larger than the panel noise (6.4). With puzzles, panel puzzle success rises to 20–27% for Adam and SOAP. With separate states, panel math is within the panel noise of math-only in all six pairs. The Muon seed-0 shared-state run falls to 3.5% panel math at round 128.

**Optimizer levels.** Adam and SOAP improve held-out math from 4.1% before training to 6.2–16.0% at round 128. Muon improves it early and then loses the gain. This comparison has limits. The learning rates match policy drift, not reward. SOAP runs below matched drift but still reaches held-out math as high as Adam's. And the length limit acts unequally: at round 64, 20–41% of held-out math answers are truncated in the Muon math-only and shared-state runs, against 2–21% for Adam and SOAP.

### 7.3 Mechanisms and the square-root prediction

We now return to the four possible sources of interference.

**Gradient conflict: no evidence.** For every optimizer, the cosine between the math and puzzle gradients is close to zero, before and after the optimizer's transform. This test is weak, because high-dimensional gradients are nearly orthogonal even for related tasks. It cannot exclude conflict in a few layers or on a few updates.

**Shared optimizer state: a clear effect on update size, a small effect on learning.** This is where the square-root prediction succeeds and where it fails.

- *Where it succeeds.* A shared state shrinks Adam's math update two- to three-fold. In rounds 9–64, the measured size (0.35–0.48) lies 0.01–0.14 above √s (0.32–0.36). Separate states restore the full update (0.91–1.22), as expected. SOAP shows the same pattern with less shrinkage (0.51–0.80).
- *Where it fails in size.* In rounds 1–8, the measured size (0.51–0.68) is well above √s. After round 64, it rises faster than √s, and the gap grows to 0.09–0.25. The prediction holds only in the middle of training.
- *Where it fails in consequence.* The prediction assumed that a smaller math update means slower math learning. That link is weak. The much smaller update goes with only a few points less math training success. Restoring the full update with separate states does not consistently restore math learning, and held-out math does not fall at all. In these runs, the size of the math update alone does not set the speed of math learning.

**Shared clip: active, but not separated from the state.** A shared clip binds on 51–78% of updates, against 5–12% without puzzles, mostly because of the puzzle gradient. For Adam and SOAP, a constant clip scale cancels in the step, so the clip matters only through its variation. Our separate-state condition changes the state and the clip together, so it cannot tell them apart.

**Learning signal: the dominant factor for Muon, not for Adam or SOAP.** Adam and SOAP gain math signal as they learn, with or without puzzles. Muon loses it, most of all with separate states and without puzzles, and its fixed update size keeps moving the weights without a corrective math gradient. This loss of signal, not interference between tasks, explains the largest Muon effects.

### 7.4 Separate optimizer states

Separate states were meant to test whether the shared state causes the slowdown. They give no consistent answer. Only Adam seed 1 gains beyond noise (+5.62 points over shared-state). SOAP seed 0 gains +4.83, just below the gap. Both Muon runs lose beyond noise, because they collapse. In all six pairs, puzzle success with separate states is lower than with a shared state, both on training puzzles in rounds 113–128 and on held-out puzzles at round 128. Given the puzzle noise, we do not judge these differences one by one. We treat the separate-state condition as exploratory.

### 7.5 Cost

A shared-state round takes 1.2–1.7 times as long as a math-only round for Adam, 1.6–2.3 times for SOAP and 1.2–1.4 times for Muon. At an equal number of generated tokens, math-only runs learn math faster, because mixed runs spend tokens on puzzles. Separate states cost about as much as a shared state for Adam and SOAP, but the most in the study for Muon (42.0–48.2 GPU-hours per run). Checkpoints with weights, optimizer states and diagnostic buffers took about 20–126 GB per run. Phase A used 586.2 GPU-hours for training and held-out evaluation, including the SGD runs.

## 8. Phase B: thinking mode (screening only)

### 8.1 What was planned and why

Qwen3 has a thinking mode, in which it writes a long reasoning trace before its final answer. Phase B was designed to test whether the Phase A results hold in this mode. Thinking makes answers much longer and changes which items are hard, which could change the learning signal, the role of truncation and the size of any interference.

Phase B kept the Phase A design: the same model, 19 runs, optimizers, learning rates and item-selection rule. Two settings changed:

- **Answer length limit: 30,720 tokens.** We chose this limit before screening, from pilot runs on development items only. At a limit of 16,384 tokens, 44% of pilot math answers were truncated. At 30,720 tokens, 4.2% were (1.2% for puzzles). This limit, plus a prompt of at most 2,048 tokens, fits within the model's 32,768-token context. In the pilot, math answers averaged about 15,600 tokens, about eight times as long as in Phase A.
- **Training length: 80 rounds.** Longer answers make each round several times more expensive. The forecast for all of Phase B at 80 rounds, including screening, was about 3,300–5,500 L40S GPU-hours. Training and evaluation for all of Phase A used 586. The owner set 80 rounds to fit the budget and the time. The learning rate is constant, and rounds 1–80 follow the first 80 rounds of the 128-round schedule exactly. Phase B results would thus compare with rounds 1–80 of Phase A.

Because thinking changes which items are hard, every Phase B item needed a fresh screen, and puzzle difficulty levels were chosen again on development items.

### 8.2 What was completed

Phase B completed most of its item screening, with the Phase A rule (Section 2.3).

- **Puzzles: complete.** We screened 1,443 puzzle items (597 training, 846 held-out) with 68,176 answers. Of these answers, 0.36% were truncated.
- **Math: mostly complete.** We screened 1,590 of 1,804 candidate math items (671 of 769 training, 919 of 1,035 held-out) with 61,632 answers. The math screen ran in 24 parallel parts. Seventeen finished and seven stopped part-way. Of the math answers, 4.5% were truncated, concentrated in a few items. This is close to the pilot's 4.2%.
- **Math expansion pool: started.** One training bin was projected to run short, so we began to screen a reserve pool of training items, as the pre-registered rule requires. We screened 53 of its 463 items (1,360 answers, 3.9% truncated).

Table 11 gives the eligible items per difficulty bin.

| Item set | k = 0 | k = 1 | k = 2 | k = 3 | k = 4 | k = 5 | Status |
|---|---|---|---|---|---|---|---|
| Target | 11 | 11 | 11 | 11 | 10 | 10 | |
| Math, held-out | 239 | 43 | 26 | 20 | 19 | 14 | every bin filled |
| Math, training (with expansion pool) | 199 | 30 | 19 | 21 | 15 | 8 | k = 5 short by 2 |
| Puzzles, held-out | 280 | 66 | 29 | 24 | 22 | 12 | every bin filled |
| Puzzles, training | 189 | 59 | 34 | 32 | 20 | 12 | every bin filled |

*Table 11. Phase B eligible items by number of successes k in 64 answers. The k = 0 counts are before the grader check of zero-success items, which can only lower them.*

### 8.3 What the screening shows

With thinking mode on and a 30,720-token limit, truncation is low: 4.5% of math answers and 0.36% of puzzle answers. Hard items are plentiful at the low end: every item set has far more k = 0 items than it needs. The scarce bin is k = 5, the items the model solves 5 times in 64. Three of the four item sets filled it. Math training reached 8 of 10, including one item from the expansion pool.

### 8.4 What was not done

The compute cluster was taken offline, and on the owner's instruction all jobs were stopped. The following steps of Phase B did not happen:

1. finishing the math screen and filling the last training bin, by further expansion or, failing that, by moving its slots to the neighbouring bin as the rule prescribes;
2. checking the grader on zero-success items;
3. selecting the final item sets;
4. sampling fresh baseline answers for each selected item;
5. all 19 training runs and their evaluations.

**No Phase B training happened. This report therefore makes no claim about thinking mode.** The screening data, with every sampled answer, are kept for later use (Appendix C).

## 9. Conclusions

We return to the four research questions. All conclusions apply to Qwen3-1.7B with thinking off, one learning rate per optimizer, and two seeds.

1. **Do hard puzzles slow math learning?** For Adam, puzzles go with slower math on the training items on both seeds, but only one seed is beyond noise, and only a little. For SOAP, the seeds disagree within noise. For Muon, puzzles go with faster math, against a degraded reference. On held-out math, puzzles cost nothing at the end of training. Meanwhile, puzzle training adds 37–49 points of held-out puzzle success over math-only for Adam and SOAP. Any slowdown on the training items is a few points at most, and it comes with a large gain in a second skill.
2. **Through which mechanism?** We find no evidence of gradient conflict. The shared optimizer state shrinks Adam's math update by about the square-root factor in mid-training, but this barely changes math learning. The shared clip binds often, but our design cannot separate it from the state. For Muon, the loss of math signal dominates.
3. **Does it depend on the optimizer?** Yes, strongly. Adam and SOAP gain math signal over time. Muon at our learning rate loses it and keeps moving at full size, so its results reflect this collapse more than interference.
4. **Do separate optimizer states help?** They restore the size of the math update for Adam and SOAP, but not math learning in a consistent way. For Muon, the separate-state runs collapse earlier and deeper.

The broadest lesson concerns noise. Runs that differ only by GPU nondeterminism differ by about 5 points in math training success, and in one case by 26.9 points in puzzle training success. Most effects of puzzles in this study are of a similar size. Studies of interference in RL fine-tuning need repeats, or many more seeds, to measure them.

## 10. Limitations

- **Few seeds.** Each condition has two seeds, and our intervals include neither seed-to-seed variation nor GPU nondeterminism.
- **One noise reference.** The noise standard rests on one pair of Adam math-only runs; we assume it holds elsewhere. It does not measure puzzle noise, which one restart shows can be large.
- **Restarted and resumed runs.** Resumed runs used full fp32 checkpoints with their optimizer state. Because of GPU nondeterminism, a resumed run follows the same distribution as the original, not the same path.
- **Length limit.** Truncated answers score zero, and truncation changes at different rates for each optimizer and run. Pass@1 thus mixes skill and answer length.
- **Learning rates.** One rate per optimizer, matched by policy drift. SOAP runs below matched drift; Muon runs one grid point below an unstable rate.
- **State and clip are confounded** in the separate-state condition.
- **No puzzle-only runs,** so we cannot say whether math slows puzzle learning.
- **Whole-model diagnostics.** Effects inside single layers are not analysed.
- **Scope.** All results are for Qwen3-1.7B with thinking off. No setting was tuned on held-out items.

## 11. Incomplete work

The following parts of the planned study were not done:

1. **Phase B (Qwen3-1.7B, thinking on).** Screening stopped with one math training bin short by two items and 7 of 24 math screening parts unfinished. The grader check, item selection, baseline sampling, all 19 training runs and the Phase B analysis were not done.
2. **Phases C and D (Qwen3-4B).** Cancelled by the owner.
3. **SGD.** Descoped mid-study. One shared-state run is complete; the others are partial or never started (Appendix B).
4. **Separating the shared state from the shared clip.** The separate-state runs logged replays of their gradients under all four combinations of shared or separate state and shared or separate clip. These replays were not analysed.
5. **Splitting the Muon update by task.** The logs contain replay steps that attribute the Muon update to each task. They were not analysed, so the Muon shared-state math update size is unknown.
6. **Per-layer analysis.** Gradient sums for 30 layer groups exist for every update of every Phase A run. Only whole-model values were analysed.
7. **Further noise references.** Runs that failed and restarted overlap with their new attempts over many rounds. Together with the repeat, they could give a better estimate of GPU noise. Only the one comparison in Section 3 was analysed.
8. **Logged but unreported diagnostics.** Policy drift per update, answer entropy, and a finite-change check of the update direction were logged but not reported.
9. **Tests of the Muon collapse.** A test of the order of events that uses the length of each answer, and new runs with a lower Muon learning rate or with no update when the math gradient is zero.
10. **Controls not run.** Puzzle-only runs, more seeds, and repeats for SOAP, Muon and the mixed conditions.

## Appendix A. Cost per run

| Optimizer | Condition, seed | Tokens per round | Seconds per round | Tokens per answer, math / puzzle | GPU-hours |
|---|---|---|---|---|---|
| Adam | math-only, 0 | 414,664 | 338 | 3,240 / — | 18.6 |
| Adam | math-only, 0 (repeat) | 337,638 | 265 | 2,638 / — | 13.7 |
| Adam | math-only, 1 | 484,273 | 403 | 3,783 / — | 23.3 |
| Adam | shared-state, 0 | 645,656 | 558 | 3,651 / 1,393 | 29.1 |
| Adam | shared-state, 1 | 564,204 | 498 | 3,183 / 1,225 | 25.9 |
| Adam | separate-state, 0 | 580,661 | 491 | 3,232 / 1,304 | 25.8 |
| Adam | separate-state, 1 | 699,751 | 624 | 4,092 / 1,375 | 33.0 |
| SOAP | math-only, 0 | 314,641 | 273 | 2,458 / — | 14.2 |
| SOAP | math-only, 1 | 357,182 | 309 | 2,790 / — | 16.3 |
| SOAP | shared-state, 0 | 507,410 | 503 | 3,225 / 739 | 24.4 |
| SOAP | shared-state, 1 | 775,428 | 707 | 3,806 / 2,252 | 37.4 |
| SOAP | separate-state, 0 | 610,554 | 623 | 3,795 / 975 | 31.0 |
| SOAP | separate-state, 1 | 509,839 | 504 | 2,698 / 1,286 | 24.4 |
| Muon | math-only, 0 | 514,742 | 406 | 4,021 / — | 23.1 |
| Muon | math-only, 1 | 636,286 | 583 | 4,971 / — | 31.5 |
| Muon | shared-state, 0 | 703,801 | 564 | 3,063 / 2,436 | 30.5 |
| Muon | shared-state, 1 | 817,757 | 689 | 4,171 / 2,217 | 37.7 |
| Muon | separate-state, 0 | 1,009,238 | 848 | 5,785 / 2,100 | 48.2 |
| Muon | separate-state, 1 | 957,644 | 788 | 5,081 / 2,401 | 42.0 |

*Table A1. Cost per run, 128 rounds each. GPU-hours cover training rounds and held-out evaluation. They do not include start-up, checkpoint time, or rounds that ran again after a resume. Phase A used 586.2 such GPU-hours in total, including the SGD runs.*

## Appendix B. SGD (exploratory)

SGD with momentum (learning rate 2.5e-3) was in the original plan. It was removed from scope mid-study, so its runs are incomplete. We keep the data but draw no conclusions from them.

- One shared-state run is complete. Its held-out math fell from 5.4% at round 16 to 1.0% at round 128. Its held-out puzzle pass@1 rose to 32.9%.
- The math-only run stopped at round 111. By round 96, 75% of its held-out math answers were truncated.
- A second shared-state run has 80 usable rounds.

![Figure 10](figures/curves_sgd.png)

*Figure 10. SGD: math and puzzle training success per round (exploratory, incomplete runs).*

## Appendix C. Reproducibility and data

**Build.** One build script makes every Phase A number, table and figure in this report from the exported training logs. It drops rounds that a resumed run ran a second time and makes no network calls. A second script makes the Muon collapse check (Section 6.1), and a third runs the analysis tests. A fourth script tallies the Phase B screening. Run these commands from the study folder:

```
PYTHONPATH=code ~/.venvs/qis-analysis/bin/python reports/intermediate/build/make_all.py --export artifacts/results/boi-A-export9/export
PYTHONPATH=code ~/.venvs/qis-analysis/bin/python reports/intermediate/build/muon_collapse.py --export artifacts/results/boi-A-export9/export
PYTHONPATH=code ~/.venvs/qis-analysis/bin/python reports/intermediate/build/test_analysis.py
python3 reports/final/build/phaseB_screen.py
```

These commands were run on 15 December 2026. The Phase A tables reproduced byte for byte, and 11 of 11 tests passed.

**Data kept offline.** The full training logs of every Phase A run, and all Phase B screening data, are kept in `artifacts/babel-export/` (about 1.9 GB, not tracked by git). They include:

- the per-update logs of every Phase A run, with per-layer gradient sums for 30 layer groups (28 decoder layers, the shared embedding and output layer, and the final normalisation layer), which this report does not analyse;
- per-group rewards, held-out evaluations, item schedules and run-start records;
- the Phase B screening data, with every sampled answer, its status and token count, and the full answer texts;
- the candidate item pools and their assignment to training, held-out, development and panel sets.

The build above reads a smaller export of the same logs, without the per-layer sums. Model checkpoints and optimizer states were not kept, so training cannot be resumed. Every logged analysis can be rerun.

**Software.** Training used Python 3.12, vLLM 0.31.0, PyTorch 2.13.0, Transformers 5.10.4, Math-Verify 0.9.0 and Reasoning Gym 0.1.25.
