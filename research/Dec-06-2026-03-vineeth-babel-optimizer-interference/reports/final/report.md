# Do hard puzzles slow math learning under GRPO? Adam, SOAP and Muon on Qwen3-1.7B

This report covers Phase A of the study (Qwen3-1.7B, thinking mode off), which is complete. Phase B (thinking mode on) stopped during item screening, before any training run.

![Overview of Phase A: training success, gradient shares and gradient cosines for Adam, SOAP and Muon](figures/headline.png)

*Overview of Phase A (Qwen3-1.7B, thinking mode off, 128 rounds). One row per optimizer. Columns 1–2: share of correct answers on each round's own training problems. Column 3: in the shared-state runs, the math and puzzle parts of the total gradient size, ‖g_math‖ / (‖g_math‖ + ‖g_puzzle‖), before clipping; an update with no math signal counts as 0% math. Column 4: cosine between the math and puzzle gradients over all weights (+1: same direction; −1: opposite; 0: unrelated); the Muon row has its own y-scale. Lines: mean of the two seeds over 8-round blocks; bands: range of the two seeds. A run's block is left out when fewer than 4 of its 32 updates had both gradients, so late Muon separate-state cosines show seed 1 alone, then stop. Math differences below about 5 points are within the noise between two identical runs (Section 3).*

## Summary

Reinforcement learning (RL) often trains a language model on several tasks at once, and one task may slow the learning of another. We test this on Qwen3-1.7B, trained with GRPO on hard math problems. We ask whether adding hard, unrelated logic puzzles slows math learning, through which mechanism, and whether the answer depends on the optimizer: Adam, SOAP or Muon.

For each optimizer and seed (two seeds), we train three runs from the same weights for 128 rounds. **Math-only** runs train on math alone. **Shared-state** runs train on math and puzzles with one optimizer state and one gradient clip. **Separate-state** runs give each task its own state and clip. "Points" means percentage points.

**Noise sets the standard.** We trained one Adam math-only run twice with identical seed, data and code. GPU nondeterminism alone made the copies differ by 4.85 points in math training success (mean over rounds 1–128) and by up to 4.3 points in held-out math success. We give each single-seed effect as a multiple of this noise gap: below 1 times it is *within noise*, from 1 to about 1.5 times *at the noise level*, and above that *beyond noise*. Most effects here are within noise or at the noise level.

The main findings:

1. **Adam: puzzles go with slower math learning on the training items, but the size is not resolved.** Shared-state runs trail math-only by 3.03 points (0.62 times the noise gap) and 5.08 points (1.05 times), while their puzzle training success rises from about 10% to 78–79%.
2. **SOAP: the two seeds disagree** (−3.25 and +1.12 points, within noise). Puzzle training success reaches 65–84%.
3. **Muon: puzzles go with faster math learning** (+7.04 and +6.79 points, 1.45 and 1.40 times the gap, at the noise level), against a weak reference: the math-only runs plateau after 16–48 rounds and then decline. The Muon learning rate may be near the edge of stability. The result does not show that puzzles help.
4. **Held-out math shows no cost of puzzles, and puzzle skill generalises to held-out puzzles.** At round 128, Adam and SOAP shared-state runs match or exceed math-only on held-out math, and reach 39.6–52.0% on held-out puzzles (3.2% before training).
5. **For Adam, the shared optimizer state shrinks the math update about as predicted, but math learning changes little.** In rounds 9–64, the math update is 0.35–0.48 of its math-only size; the pre-registered square-root prediction gives 0.32–0.36. This two- to three-fold shrinkage costs only a few points of math training success.
6. **No average gradient conflict,** only a weak positive alignment; the test is weak, as we measured no math–math baseline.
7. **Separate optimizer states restore the size of the math update for Adam and SOAP; their effect on math training success differs between seeds.** Both Muon separate-state runs lose almost all their math learning. At the end of training, puzzle success is lower with separate states in all six pairs; earlier, some pairs lead.
8. **Puzzle training success is far noisier than math.** Two identical attempts of one run differed by 26.9 points in puzzle training success over one 16-round block, and by 2.6 points in math.
9. **Phase B produced no training data** and supports no claim about thinking mode.

## 1. Introduction

### 1.1 The question

RL from verifiable rewards trains many reasoning models, often on several tasks at once. If one task slows the learning of another, the mix wastes compute. This slowdown is called **interference**. Three mechanisms could cause it:

- **Gradient conflict.** The two tasks push the weights in opposite directions, so their updates cancel.
- **Shared optimizer state.** Adaptive optimizers keep running statistics of past gradients; when two tasks share them, one task can change the other's step size.
- **Shared gradient clipping.** Training caps the total gradient size; if one task makes the total large, the cap also shrinks the other task's gradient.

A fourth factor slows learning without any interaction between tasks: **missing learning signal**. RL on hard problems learns only from attempts that sometimes succeed; if math gives little usable signal, math learning slows whatever the other task does. It is a competing explanation that must be excluded before a slowdown is called interference.

### 1.2 Why the optimizer matters

Adam keeps a running mean of gradients (the **first moment**) and of squared gradients (the **second moment**), and divides each weight's update by the square root of the second moment. These statistics form the **optimizer state**.

When math and puzzles share one second moment, both tasks add to it. Let **s** be the math share of the shared second moment. Puzzles then raise the second moment by the factor 1/s, so the math update shrinks by the factor **√s**: if puzzles contribute three quarters, s = 0.25 and the math update halves. This holds exactly only if s is the same for every weight. We pre-registered this **square-root prediction** for Adam, fixing it in writing before training.

**SOAP** runs Adam in a rotated coordinate system, refreshed every 10 updates; we expected it to behave like Adam. **Muon** replaces each weight matrix's momentum with the nearest orthogonal matrix, scaled to a fixed size, so every update has about the same size, whatever the gradient. Muon uses AdamW for the embedding and output layer and all one-dimensional weights (18% of all weights).

### 1.3 Research questions and scope

1. Does adding hard puzzles slow math learning under GRPO?
2. If so, is the cause gradient conflict, the shared optimizer state or the shared clip? Or does missing learning signal explain it?
3. Does the answer depend on the optimizer?
4. Do separate optimizer states, with a separate clip for each task, remove a slowdown?

Phase A (thinking mode off, 19 runs of 128 rounds) is complete (Sections 3–7). Phase B (thinking mode on) stopped during item screening, when access to the compute cluster ended (Section 8). Two Qwen3-4B phases and SGD as a fourth optimizer were removed from scope (Appendix B).

## 2. Data and methods

### 2.1 Model and training method

All runs start from the same Qwen3-1.7B weights, with thinking mode off, and train with **GRPO** (Group Relative Policy Optimization). For each problem, the model samples a group of 16 answers, each rewarded 1 if correct and 0 if not. An answer's **advantage** is its reward minus the group mean, divided by the group's population standard deviation. A group whose answers are all right, or all wrong, gives no gradient; a group with mixed outcomes is **informative**. On hard problems most groups are all wrong, so the share of informative groups limits learning.

The loss is the standard clipped policy-gradient objective, with the probability ratio against the start of the round clipped to 0.8–1.2, no KL penalty and no entropy bonus. Each answer's loss is a mean over its tokens; a task's loss is the sum over its 32 answers in the update, divided by 32.

### 2.2 Tasks, examples and item selection

**Math** items come from Omni-MATH (difficulty 4 or higher, numeric answers) and AIME, graded by Math-Verify with a numeric fallback. Example: "Find the largest integer *n* such that 3^512 − 1 is divisible by 2^*n*." (Answer: 11.)

**Puzzle** items come from four Reasoning Gym tasks at hard settings (word sorting, letter jumbles, spelling words backward, Caesar ciphers), each with a programmatic checker. Example: "Spell this word backward (example: sun -> nus): dumbness." (Answer: ssenbmud.) This is easy for a person but hard for a model that reads text in multi-letter pieces: a different skill from math. Every prompt asks for a boxed final answer; an answer without a box scores zero.

We want items that are hard but not hopeless. To **screen** an item, the starting model samples up to 64 answers, stopping early at the sixth success. An item is **eligible** when all 64 answers were sampled and the number correct, k, is at most 5 (at most 7.8% success); invalid and truncated answers count as failures. A seeded draw selects 64 eligible items per item set, aiming for 11 items each with k = 0 to 3 and 10 each with k = 4 and 5, so that items give signal at different times. About 41% of math groups are then expected to be informative at the start.

Each task has 64 **training items**, 64 **held-out items** (never trained on), **development items** (for choosing settings such as puzzle difficulty) and a **common panel** of unscreened, easier items (64 math, 62 puzzles). No setting was chosen on held-out items. Before training, the model scores 4.10% on held-out math and 3.22% on held-out puzzles.

### 2.3 Training protocol

Each round, the model samples 16 answers for each of 8 math items and, in mixed runs, 8 puzzle items. Four updates follow, each using 2 items (32 answers) per task. An 8-round block visits every training item once; a run has 128 rounds (512 updates). In mixed runs, the math and puzzle losses are added, not averaged, so math keeps the same loss weight.

**Gradient clipping** scales the gradient down to a length (L2 norm) of 1.0 whenever it is longer; we say the clip **binds**. Answers are sampled at temperature 1.0 up to 8,192 new tokens; an answer that reaches this **length limit** is **truncated** and scores zero. Weights, gradients and optimizer states are fp32; forward and backward passes use bf16. Within a seed, all runs see the same math items in the same order, with the same sampling seeds, each on one NVIDIA L40S GPU.

**Restarts.** The planned length was first 64 rounds and was extended to 128 during the study. Runs that had already finished 64 rounds were trained again from the start; their 64-round versions are not used. Eleven of the 19 runs started more than once: after time limits, preemption or a storage failure, and, for seven runs that were training when the length changed, a planned stop and resume under the extended schedule. Nine runs resumed from a full fp32 checkpoint with its optimizer state; three have earlier attempts that restarted from round 1 (one run did both). A round that ran twice counts once, from its last run. Code changed between attempts (the longer item schedule and evaluation plan, checkpoint and storage handling); according to the study records, none of these changes altered the training computation.

### 2.4 Conditions and comparisons

- **Math-only:** each update uses only math answers.
- **Shared-state:** each update adds the math and puzzle gradients; one clip and one optimizer state serve both.
- **Separate-state:** each task has its own clip and optimizer state and gets a full update at the common learning rate; the two updates are added.

The shared-state and separate-state runs are the **mixed runs**. Each comparison pairs two runs with the same optimizer and seed. The **effect of puzzles** is shared-state minus math-only (negative means slower math learning). The **effect of separate states** is separate-state minus shared-state. The **remaining effect** is separate-state minus math-only.

The separate-state condition changes three things at once: the optimizer state, the clip and the total update size. Because two full updates are added, the total update is about 1.3–1.45 times larger than with a shared state (mean size of the weight change per update, rounds 1–48, for all three optimizers).

### 2.5 Optimizers and learning rates

All optimizers use a constant learning rate, no weight decay and the clip at 1.0. Adam uses decay rates 0.9 and 0.999 and the reference rate 2e-6; SOAP the same decay rates and 4e-6; Muon momentum 0.95 and 1.2e-5, with its update scaled to the size of an AdamW update. Muon's AdamW part also uses 1.2e-5, six times the Adam reference; no separate rate was set.

We did not choose learning rates by reward. We matched **policy drift**: the KL divergence between the model before and after one round, estimated in fp32 on a fixed probe (one answer to each of 16 math training items, cut to 1,024 tokens). Pilot runs of 16 rounds on training items measured its median per round for rates 1e-6, 2e-6 and 4e-6. When the best-matching rate was the largest one tested, we extended the grid by factors of 3 (1.2e-5, 3.6e-5). A rate counted as stable if, in its pilot, the largest update and the largest per-round drift stayed within 10 times Adam's values at 2e-6, and training success never fell by more than 10 points. Each optimizer got the stable rate with drift closest to Adam's at 2e-6. **SOAP runs below matched drift:** at 4e-6 it moves the probe about seven times less than Adam; 1.2e-5 was unstable. **Muon runs at the largest stable rate on its grid:** at 3.6e-5, puzzle training success fell to near zero and answers grew longer.

### 2.6 Measures

**Math training success** is the primary outcome: the share of correct answers among the round's own 8 math items × 16 answers, sampled before the round's updates. Each round measures different items, so single rounds are noisy. **Puzzle training success** is defined in the same way. The **paired effect** of one run against another is the mean, over rounds 1 to R, of their per-round difference; R is the **horizon**. The pre-registered horizon was rounds 1–64; because all runs completed, the headline uses rounds 1–128.

**Held-out success** (pass@1) is the mean success when a run answers every held-out item 16 times, every 16 rounds. **Learning signal** is the share of informative math groups; an update has **no math gradient** when both its math groups are all-right or all-wrong.

**Update size** is the L2 norm over all trainable weights. In a shared-state run, we split each update into a math part and a puzzle part. For Adam, the **math update** is a diagnostic first moment that accumulates only the math gradient, divided by the shared denominator; these copies do not affect training. The split is exact for Adam and SOAP, and for Muon only on its 18% AdamW weights. The **relative math update size** is the sum of math-update sizes over an 8-round block divided by the sum of the paired math-only update sizes (1 = no shrinkage).

**Math share s (Adam)** is the sum over all weights of the decayed mean (β2 = 0.999) of the squared clipped math gradient, divided by the same sum for both tasks. Both means run on the same clock, so bias correction cancels. Here s lies between about 0.10 and 0.28.

**Gradient alignment** is the cosine between the math and puzzle gradients, raw and after the **optimizer's transform** (its rescaling before the update). Near −1 means conflict; near 0, no relation.

**Stalls.** A stall is two adjacent 8-round blocks in which a mixed run gains at most 2 points of math training success and trails math-only by at least 5 points in each. The **depth** is the largest gap in any stall; **recovery** is the first block after the first stall with a gap below 5 points. Two other threshold pairs (1 and 3; 3 and 7 points) test sensitivity.

## 3. The noise standard

Every comparison rests on one question: how much do two runs differ when only chance differs? Two seeds cannot answer this, so we ran the Adam math-only seed-0 run a second time with the same seed, items, code and GPU type. Only GPU nondeterminism differs: a GPU does not always add numbers in the same order, and sampling amplifies the tiny differences. Adam seed-0 comparisons use the original as reference; we call the second copy **the repeat**.

![Figure 1](figures/noise_repeat.png)

*Figure 1. Two Adam math-only runs that differ only by GPU nondeterminism. Left: math training success, 8-round block means. Middle: repeat minus original per 8-round block; every block is positive, with a maximum of 8.2 points and a mean of 4.85. Right: held-out math success (pass@1) at each evaluation. Chance alone keeps the repeat ahead for the whole run.*

The repeat leads in every 8-round block (Figure 1), by 4.85 points on average over rounds 1–128. Held-out math differs by −1.8 to +4.3 points across evaluations, and panel math by 6.4 points at round 128. At round 128 the repeat truncates 5% of held-out math answers against 22%. Over the whole run, its clip binds on 27.1% of updates against 7.8%. A bootstrap interval over rounds puts the lead at 3.74–6.24 points, excluding zero. Such intervals omit GPU nondeterminism and seed variation, so we do not use them to judge effects.

**The noise rule.** The **noise gap** is the repeat's difference for the same measure and horizon. An effect smaller than the gap is **within noise**; between 1 and about 1.5 times the gap, **at the noise level**; above that, **beyond noise**. A paired effect is itself a difference of two noisy runs, so an effect of about one gap is weak evidence. The gaps are 3.98 points (rounds 1–64) and 4.85 points (rounds 1–128) for training success; 7.7 points for one 16-round block; 8.2 points for one 8-round block and for stall depths; 4.3 points for held-out math; 6.4 points for panel math.

**The reference copy matters.** We use the original as the reference. Against the repeat, the Adam seed-0 effect of puzzles on math training success would be −7.88 points (1.62 times the gap, beyond noise), and the held-out math difference at round 128 +4.4 points (16.0 − 11.6, at the noise level). The repeat's held-out puzzle success at round 128 is 1.5%.

**Stalls in pure noise.** Applied to the original against the repeat, the stall rule flags stalls under all three threshold pairs, 8.2 points deep, so a stall flag alone is no evidence of a slowdown.

**Puzzle noise.** The SOAP separate-state seed-1 run restarted from round 1 after the storage failure, with identical settings; both attempts matched in round 1. In rounds 81–96, the first attempt scored 36.5% math and 70.1% puzzle training success, the reported attempt 33.9% and 43.2%. GPU nondeterminism thus moved puzzles by 26.9 points but math by 2.6, so we make no noise judgement on single-seed differences in puzzle training success between mixed runs. On held-out puzzles, shared-state runs, and Adam and SOAP separate-state runs, lead math-only by 12 points or more from round 64 on.

**One assumption.** We assume, without evidence, that the Adam math-only noise gap holds for SOAP, Muon and the mixed runs. A two-seed mean is less noisy than one seed, but one repeat cannot say how much less, so we judge single seeds.

## 4. Adam

Adam is the reference optimizer; the hypotheses were pre-registered for it.

### 4.1 Learning

![Figure 2](figures/curves_adam.png)

*Figure 2. Adam: math (top) and puzzle (bottom, mixed runs) training success per round. Faint lines: single rounds; dashed (seed 0) and dotted (seed 1): 8-round trailing means; thick: seed mean. The repeat is not shown. Shared-state runs (orange) trail math-only (blue) on math for most of training, while their puzzle success rises to about 80%.*

| Run | Math training, rounds 1–16 → 113–128 | Puzzle training, rounds 1–16 → 113–128 | Held-out math, round 128 | Held-out puzzles, round 128 |
|---|---|---|---|---|
| Math-only, seed 0 | 5.1 → 36.2 | — | 7.3 | 3.2 |
| Math-only, seed 0 (repeat) | 6.3 → 40.3 | — | 11.6 | 1.5 |
| Math-only, seed 1 | 5.5 → 30.6 | — | 10.2 | 4.4 |
| Shared-state, seed 0 | 4.8 → 29.7 | 11.1 → 77.9 | 16.0 | 52.0 |
| Shared-state, seed 1 | 4.9 → 29.7 | 9.8 → 78.8 | 10.4 | 51.8 |
| Separate-state, seed 0 | 5.6 → 24.2 | 13.4 → 64.7 | 9.1 | 43.4 |
| Separate-state, seed 1 | 5.8 → 29.3 | 10.4 → 65.9 | 8.6 | 35.1 |

*Table 1. Adam outcomes, in %. Training success: mean over a 16-round block. Held-out: pass@1.*

All Adam runs learn math steadily, from about 5% to 24–40% (Table 1, Figure 2). Over rounds 1–128, shared-state runs trail math-only by 3.03 points on seed 0 (0.62 times the gap, within noise) and 5.08 points on seed 1 (1.05 times, at the noise level). Rounds 1–64 agree in direction: −1.51 (0.38 times) and −5.92 (1.49 times). The pre-registered hypothesis, slower math learning with a shared state, thus holds in direction, but its size is not established.

Average gaps are a few points; gaps over single 8-round blocks reach 11.5 points (seed 1, 1.40 times the 8.2-point noise gap). The stall rule flags seed 0 from rounds 49, 65 and 113, at most 7.0 points deep (0.85 times the stall noise), and seed 1 from rounds 25, 41 and 73, 10.2 points deep (1.24 times); neither depth is beyond noise.

### 4.2 Learning signal

Puzzles do not starve Adam of math signal (Figure 3). In every Adam run, informative math groups rise from 41–46% in rounds 1–16 to 55–66% in rounds 113–128, as items move away from zero success. By rounds 113–128, updates with no math gradient fall to 12–20% (math-only) and 9–11% (shared-state). Missing signal cannot explain a slowdown for Adam.

![Figure 3](figures/signal.png)

*Figure 3. Math learning signal per 16-round block. Top: share of updates with no math gradient. Bottom: share of informative math groups; the dash-dot line marks the 41% expected before training. Adam and SOAP gain signal as they learn; Muon loses it, fastest with separate states.*

### 4.3 Gradient alignment and clipping

In the shared-state runs, the raw cosine between the math and puzzle gradients averages 0.0045, and about 0.0004 after Adam's transform (Figure 4). Across all 12 mixed runs, the mean raw cosine is positive in 11, while 35–53% of single updates have a negative cosine: a weak positive mean alignment, with no average conflict. The test is weak: without a math–math baseline (the cosine between two independent math batches), we cannot say what related tasks would give, and whole-model cosines cannot exclude conflict in a few layers or updates.

![Figure 4](figures/mechanism.png)

*Figure 4. Gradient alignment and clipping per 8-round block. Top: raw cosine between the math and puzzle gradients. Middle: the same after the optimizer's transform ("pre-step transform"); for Muon, only on the 18% of weights updated by AdamW ("fallback (AdamW) tensors only"). Bottom: share of updates in which the clip binds ("steps with clipping"); for separate-state runs, the math clip. Y-scales differ. A shared clip binds far more often.*

The shared clip binds on 78.4% of shared-state updates, scaling the summed gradient by 0.64 on average. The math-only runs bind on 8.2%, the repeat on 27.1%, so the rate varies even between identical runs. The puzzle gradient drives the shared binding: separate clips bind on 15.0% (math) and 68.6% (puzzles). Clipping may matter less than it seems: Adam divides by the root of its second moment, so a constant scale on all gradients cancels. But the shared clip rate changes over training, and that variation does not cancel.

### 4.4 Weight movement and the square-root prediction

With a shared state, the relative math update size moves in three phases (Figure 5):

- **Rounds 1–8:** 0.51–0.68, well above √s (about 0.36).
- **Rounds 9–64:** 0.35–0.48, against a prediction of 0.32–0.36 (0.01–0.14 above it).
- **Rounds 65–128:** 0.48–0.70, while √s rises more slowly, to 0.35–0.53 (0.09–0.25 below the measured size).

With separate states, the math update is 0.91–1.22 of its math-only size, as predicted.

![Figure 5](figures/norm_ratio.png)

*Figure 5. Relative math update size per 8-round block (1 = the paired math-only size). Black crosses: the prediction √s for Adam, one line per seed ("math share of 2nd moment"). Muon shared-state runs are not shown: their update can be split by task on only 18% of the weights. Adam shared-state runs (orange) approach the prediction by round 9 and move above it after round 64; SOAP shrinks less; separate-state runs (green) stay near 1.*

The measured size is above √s in all 32 blocks of the two seeds, so the prediction behaves as a lower bound, close only in mid-training. We have not tested why. One candidate reason: s is a ratio of whole-model sums, while Adam shrinks each weight separately.

More important, the prediction assumed that a smaller math update means slower math learning. Yet a two- to three-fold smaller update goes with only a few points less math training success. The direct control, math-only Adam at a lower learning rate, was not run (Section 11).

### 4.5 Separate states

Separate states give no consistent result for Adam. On seed 1, they are 5.62 points above shared-state over rounds 1–128 (1.16 times the gap, at the noise level) and level with math-only (+0.53). On seed 0, they are 1.11 points below shared-state and 4.14 below math-only (both within noise), and the stall rule flags this run against math-only from round 89, 12.9 points deep (1.6 times the stall noise), without recovery. We cannot say that separate states remove the slowdown. Puzzle success is lower with separate states, in training and held-out (Table 1).

### 4.6 Generalization

Held-out math is not lower with puzzles at round 128 (Figure 6).

- **Seed 0.** The shared-state run leads math-only at every evaluation from round 64: by 4.8 points at round 64 (1.1 times the gap), then by 7.8–8.9 points (1.8–2.1 times, beyond noise). Against the repeat, the round-128 lead is +4.4, at the noise level.
- **Seed 1.** The runs are equal at round 128 (10.4% against 10.2%), after a mid-training deficit: −4.7 points at round 48 (1.1 times) and −3.3 at round 64 (within noise).
- **Separate states** differ from math-only by +1.8 and −1.6 points at round 128, within noise. Against shared state, seed 0 is lower from round 64 on: by 9.6 points at round 96 (2.2 times the gap) and 6.9 at round 128 (1.6 times, beyond noise); seed 1 is 1.8 points lower at round 128.

![Figure 6](figures/heldout.png)

*Figure 6. Held-out evaluation every 16 rounds. Top: held-out math success (pass@1). Middle: held-out puzzle success. Bottom: share of held-out math answers truncated. Star and dotted line: the starting model. The repeat is not shown. Adam and SOAP improve held-out math; Muon's peaks at round 16 and ends below the start.*

Puzzle skill generalises to held-out puzzles: held-out puzzle success reaches 52.0% and 51.8% with a shared state, against 3.2% and 4.4% for math-only. At round 128, 21–28% of held-out math answers are truncated in the shared-state and math-only runs, but only 5% in the repeat, so held-out success mixes skill with answer length.

### 4.7 Cost

A mixed round samples twice as many answers, but puzzle answers are shorter (about 1,200–1,400 tokens against 3,200–3,700 for math in the shared-state runs), so a shared-state round takes 1.2–1.7 times as long as a math-only round; separate states cost about the same. At equal generated tokens, math-only runs lead on math (Figure 7); the mixed runs spend that compute on a large puzzle skill.

![Figure 7](figures/cost_tokens_adam.png)

*Figure 7. Adam: math training success (8-round trailing mean) against tokens generated, math and puzzles together. The repeat is not shown. At equal token counts, math-only runs (blue) lead on math.*

## 5. SOAP

SOAP applies Adam's rule in rotated coordinates that adapt to correlations between weights.

### 5.1 Learning

![Figure 8](figures/curves_soap.png)

*Figure 8. SOAP, drawn as in Figure 2. The conditions stay close on math; shared-state seed 0 (dashed orange) dips below math-only in rounds 81–96. Puzzle training success differs widely between runs.*

| Run | Math training, rounds 1–16 → 113–128 | Puzzle training, rounds 1–16 → 113–128 | Held-out math, round 128 | Held-out puzzles, round 128 |
|---|---|---|---|---|
| Math-only, seed 0 | 4.3 → 42.2 | — | 8.4 | 2.5 |
| Math-only, seed 1 | 6.3 → 42.6 | — | 6.2 | 2.3 |
| Shared-state, seed 0 | 4.7 → 41.1 | 6.0 → 84.2 | 15.4 | 46.9 |
| Shared-state, seed 1 | 5.6 → 42.4 | 9.7 → 64.6 | 11.1 | 39.6 |
| Separate-state, seed 0 | 5.5 → 41.2 | 10.0 → 74.1 | 12.4 | 45.4 |
| Separate-state, seed 1 | 5.4 → 43.6 | 6.4 → 49.0 | 8.9 | 28.3 |

*Table 2. SOAP outcomes, in %.*

SOAP reaches the highest math training success in the study (41–44% in rounds 113–128 in every run) and the highest puzzle training success (84.2%; Table 2, Figure 8). The seeds disagree, and every effect of puzzles is within noise: −3.25 points on seed 0 (0.67 times the gap) and +1.12 on seed 1 (0.23 times) over rounds 1–128, with the same signs over rounds 1–64 (−1.76 and +0.38). On seed 0, the gap opens and closes (8.1, 4.2 and 1.1 points in the last three 16-round blocks; 8.1 is 1.05 times the single-block gap). On seed 1, the shared-state run leads in every 16-round block from round 33 to 112, by up to 3.1 points. The only SOAP stall is on seed 0 (rounds 73–88, 7.2 points deep, 0.88 times the stall noise; no other threshold pair flags it).

### 5.2 Signal, alignment and weight movement

As with Adam, puzzles do not reduce the math signal: informative math groups rise from 41–54% to 55–65% (Figure 3). The raw gradient cosine averages 0.0011 in the shared-state runs; after SOAP's transform, run means are at most 0.00012 in size. The shared clip binds on 60.7% of shared-state updates against 11.9% of math-only updates; separate clips bind on 10.5% (math) and 54.4% (puzzles). The shared state shrinks the SOAP math update less than Adam's: 0.51–0.80 of its math-only size, against 0.83–1.25 with separate states (Figure 5). We make no √s comparison for SOAP, because the prediction was pre-registered for Adam only and s is not defined in SOAP's rotated coordinates.

### 5.3 Separate states

On seed 0, separate states are 4.83 points above shared-state over rounds 1–128 (0.996 times the gap, within noise) and close to math-only (+1.57). On seed 1, they make no difference (−1.03 against shared-state, +0.09 against math-only). Neither run stalls. Puzzle success is again lower with separate states, in training and held-out (Table 2). Part of the seed-1 puzzle gap may be noise: in rounds 81–96, the first attempt of that separate-state run scored 70.1%, above the shared-state run's 58.5%.

### 5.4 Generalization

Held-out math is equal or higher with puzzles on both seeds (Figure 6). At round 128, seed 0 scores 15.4% against 8.4% (+7.0 points, 1.6 times the gap, beyond noise). Seed 1 scores 11.1% against 6.2% (+5.0, 1.2 times, at the noise level), and also leads at rounds 80–112 by 4.4–6.4 points (1.0–1.5 times). The separate-state runs end +4.0 and +2.7 points above math-only (within noise), after earlier leads of at most 6.1 points (1.4 times). On seed 0, as for Adam, math training success is lower with puzzles but held-out math higher. Held-out puzzle success reaches 39.6–46.9% with a shared state; math-only runs stay at 1.2–6.7% at every evaluation.

### 5.5 Cost and caveats

A SOAP shared-state round takes 1.8–2.3 times as long as a math-only round, more than for Adam; we have not analysed why. Average puzzle answer length ranges from 739 tokens (shared-state seed 0) to 2,252 (seed 1). Separate-state runs need the largest checkpoints in the study, about 126 GB, because they keep two SOAP states.

## 6. Muon

Muon scales every matrix update to a fixed size, so a weak or missing gradient still produces a full-size update, driven by momentum. The Muon results fit this property.

### 6.1 Learning

![Figure 9](figures/curves_muon.png)

*Figure 9. Muon, drawn as in Figure 2. Math-only runs (blue) stop improving after about 40 rounds, then decline. Separate-state runs (green) fall to near zero after about round 48. Shared-state runs (orange) stay highest on math.*

| Run | Math training, rounds 1–16 → best → 113–128 | Puzzle training, rounds 1–16 → 113–128 | Held-out math, round 128 | Held-out puzzles, round 128 |
|---|---|---|---|---|
| Math-only, seed 0 | 7.1 → 9.5 → 6.6 | — | 1.6 | 2.8 |
| Math-only, seed 1 | 6.7 → 12.8 → 9.3 | — | 1.3 | 4.7 |
| Shared-state, seed 0 | 6.1 → 18.4 → 14.1 | 11.7 → 34.2 | 3.8 | 15.0 |
| Shared-state, seed 1 | 9.0 → 20.7 → 13.3 | 17.1 → 51.3 | 2.0 | 20.9 |
| Separate-state, seed 0 | 5.1 → 11.3 → 0.0 | 14.9 → 20.0 | 0.0 | 7.4 |
| Separate-state, seed 1 | 7.2 → 15.8 → 2.3 | 13.3 → 38.8 | 0.7 | 14.9 |

*Table 3. Muon outcomes, in %. "Best block": best 16-round block. Separate-state seed 0 has one correct math answer in rounds 113–128 (0.05%).*

Muon behaves very differently (Table 3, Figure 9). Math-only runs plateau after 16–48 rounds, then decline; shared-state runs climb higher, to 18–21%, and decline late; separate-state runs lose their math learning almost entirely. We call this loss a **collapse**. Over rounds 1–128, puzzles go with faster math learning on both seeds: +7.04 points (1.45 times the gap) and +6.79 (1.40 times), at the noise level, with the same signs over rounds 1–64 (+2.87 and +4.66). The shared-state runs never stall. Muon also learns puzzles less well: shared-state puzzle training success ends at only 34.2% and 51.3% (peaks 44.5% and 59.1%).

### 6.2 Learning signal, alignment and weight movement

The Muon math-only runs lose much of their signal (Figure 3). From rounds 1–16 to rounds 97–112, updates with no math gradient rise from 31% to 88% (seed 0) and to 55% (seed 1); informative groups fall from 41% to 6% and from 45% to 26%. Answers grow longer: truncated math training answers rise from 2% to 59% (seed 0, rounds 97–112) and 48% (seed 1, rounds 81–96). Shared-state runs lose signal more slowly (no math gradient in 25–28% of updates at first, 53–61% in rounds 113–128); separate-state runs fastest (at worst 100% and 95%).

The raw gradient cosine averages 0.0112 in the shared-state runs; after the transform it is measurable only on the 18% AdamW weights, where it is close to zero (Figure 4). The shared clip binds on 51.0% of shared-state updates against 5.3% of math-only updates; separate clips bind on 2.6% (math) and 35.3% (puzzles).

The shared-state math update cannot be split by task. In the separate-state runs, the exact math update stays at 0.86–1.06 of its math-only size through round 104 on both seeds, even in rounds 65–104 of seed 0, when that run had no math gradient at all. After round 104 it falls, to 0.86, 0.46 and 0.31 (seed 0) and 0.83–0.86 (seed 1).

### 6.3 Why does Muon lose its math learning?

This analysis came after the results were known, so it is exploratory.

**Is a Muon update smaller without math signal?** No. Within each 16-round block, a Muon update with no math gradient is 0.97–1.07 times the size of one with a gradient; in the Adam and SOAP math-only runs, the ratio is 0.71–0.98. Momentum moves Muon's weights as far as a new gradient does, which matters late in training, when up to 88–100% of Muon updates have no math gradient.

**Do answers grow longer before or after the signal fades?** Before. From rounds 1–16 to rounds 17–32, math answers in the math-only runs grow from 2,604 to 4,095 tokens (seed 0) and from 2,463 to 4,144 (seed 1), while the share of updates with no math gradient changes by only +6 and −8 points. Across 8-round blocks, neither measure clearly predicts a later rise in the other. But at the level of 8-round blocks, the share of updates with no math gradient and the share of truncated math answers rise together in the Muon runs (rank correlation 0.37–0.93), while in the Adam and SOAP math-only runs they move in opposite directions (−0.79 to −0.36), because their math success rises as answers lengthen.

The data fit this order of events: Muon answers get longer early; truncated answers score zero, so fewer updates carry a math gradient; once the signal is gone, Muon still moves the weights at full size, with no math gradient to correct the direction. Why answers get longer early is unknown. The fixed update size alone cannot be the cause, because Muon updates are full size from the start; the learning rate near the edge of stability, and the AdamW part's rate of six times Adam's, may contribute. These are correlations over 16 blocks per run, not proof of a cause.

**What this means for the effect of puzzles.** Two untested explanations fit the positive effect: the puzzle gradient still moves a shared-state run when the math gradient is zero, or the collapsing reference makes almost any change look like help. Neither shows that puzzles help math.

### 6.4 Separate states

Both separate-state runs collapse. Seed 0 falls to 2.7% math training success in rounds 49–64 and 0% in rounds 65–112, as truncated math answers rise from 16% to 58% and then 85–95%. Seed 1 falls through 9.9%, 5.3%, 2.1% and 0.9% over rounds 49–112, with 55–79% truncated from round 81. Separate states are thus 10.17 and 9.18 points below shared-state over rounds 1–128 (2.1 and 1.9 times the gap, beyond noise), but close to math-only (−3.12 and −2.39, within noise), which also collapses. The stall rule flags them from round 57 (8.8 points deep, 1.07 times the stall noise) and round 81 (8.4 points, 1.02 times). The effect is consistent with the same collapse as in math-only runs, starting earlier and possibly helped by the larger total update (Section 2.4), rather than with a cost of separate states as such. Puzzle success is also lower with separate states: 20–39% in rounds 49–128, against 34–59%.

### 6.5 Generalization

Muon improves held-out math only early. Both math-only runs peak at round 16 (8.0% and 7.6%), fall below the 4.1% start from round 48 (seed 0) and 64 (seed 1), and end at 1.6% and 1.3%. The separate-state runs end with 99% and 42% of held-out math answers truncated. Against math-only, all differences are within noise, except separate-state seed 0 at round 16 (4.4 points below, 1.0 times, at the noise level). Against shared state, separate-state seed 0 is 4.9 points lower at round 96 (1.1 times, at the noise level). Truncation alone does not explain this: for math-only seed 0, truncation falls from 44% at round 112 to 3% at round 128, yet held-out math does not recover. Held-out puzzle success peaks at 26.2% and 38.5% with a shared state but ends at 15.0% and 20.9%; separate-state runs end only 4.6–10.3 points above math-only.

### 6.6 Cost and caveats

Muon math-only rounds are the slowest math-only rounds, because their math answers are the longest (about 4,000–5,000 tokens). Muon puzzle answers are long too (about 2,200–2,400 tokens, 1.6–2 times Adam's), so a shared-state round costs 1.2–1.4 times a math-only round. Separate-state runs cost the most (42.0–48.2 GPU-hours each), because many of their math answers reach the length limit. The main caveat is the learning rate, one grid step below a rate that was unstable in the pilots; we tested no other rates, schedules or Muon variants.

## 7. Comparison of mechanisms

### 7.1 Effects across optimizers

| Measure | Adam (seed 0; seed 1) | SOAP (seed 0; seed 1) | Muon (seed 0; seed 1) |
|---|---|---|---|
| Effect of puzzles on math training success | −3.03 (0.62); −5.08 (1.05) | −3.25 (0.67); +1.12 (0.23) | +7.04 (1.45); +6.79 (1.40) |
| Effect of separate states | −1.11 (0.23); +5.62 (1.16) | +4.83 (1.00); −1.03 (0.21) | −10.17 (2.10); −9.18 (1.89) |
| Remaining effect | −4.14 (0.85); +0.53 (0.11) | +1.57 (0.32); +0.09 (0.02) | −3.12 (0.64); −2.39 (0.49) |
| Shared-state puzzle training success, rounds 113–128 (%) | 77.9; 78.8 | 84.2; 64.6 | 34.2; 51.3 |
| Effect of puzzles on held-out math, round 128 | +8.7 (2.0); +0.2 (0.05) | +7.0 (1.6); +5.0 (1.2) | +2.2 (0.5); +0.7 (0.2) |
| Effect of puzzles on held-out puzzles, round 128 | +48.7; +47.4 | +44.3; +37.2 | +12.2; +16.2 |

*Table 4. Paired effects in points (training success: mean over rounds 1–128). Brackets: ratio to the noise gap (4.85 points for training success, 4.3 for held-out math).*

![Figure 10](figures/paired_effects.png)

*Figure 10. Paired effects on math training success. X-axis: "interference" = effect of puzzles (shared-state − math-only); "intervention" = effect of separate states (separate-state − shared-state); "residual" = remaining effect (separate-state − math-only). Shade gives the horizon: light grey rounds 1–64, mid grey 1–96 (not used in the text), black 1–128 ("all shared rounds"). Circles: seed 0; squares: seed 1; bars: seed mean. Error bars (bootstrap over rounds) omit GPU nondeterminism; compare effects with the 4–5-point noise gap instead.*

No effect of puzzles on math training success is beyond noise (Table 4, Figure 10): Adam seed 1 and both Muon seeds are at the noise level, and the Muon effects rest on a collapsing reference. Seed means (−4.06 Adam, −1.07 SOAP, +6.92 Muon) are not judged (Section 3). The effect of separate states is beyond noise only for Muon. Over rounds 1–64, every effect of puzzles keeps its sign; only the Adam seed-0 effect of separate states (+0.95) and the Muon seed-1 remaining effect (+1.43) change sign.

### 7.2 Training success and held-out success disagree

For Adam and SOAP seed 0, math training success is lower with puzzles, yet held-out math at round 128 is equal or higher in all four Adam and SOAP pairs, beyond noise for Adam seed 0 (at the noise level against the repeat) and SOAP seed 0. Two untested explanations fit: puzzle training may improve general answer habits, such as format or length, or math-only training may fit the training items more closely. Training success is the pre-registered primary outcome.

The **common panel** of easier items gives a third view. Before training, the model scores 13.3% on panel math and 3.7% on panel puzzles. At round 128, shared-state panel math is 2.1–8.8 points above math-only for Adam and SOAP, at most 1.4 times the 6.4-point panel gap. Panel puzzle success reaches 25.3–27.0% in these runs (17.3–27.0% including separate-state runs). With separate states, panel math is within the panel gap of math-only in all six pairs. Muon shared-state seed 0 falls to 3.5% panel math.

**Optimizer levels** are hard to compare. Adam and SOAP raise held-out math from 4.1% to 6.2–16.0%; Muon loses its early gain. But rates match drift, not reward; SOAP reaches Adam's level below matched drift; and at round 64, truncation of held-out math is 20–41% in Muon math-only and shared-state runs, against 2–21% for Adam and SOAP.

### 7.3 Where the square-root prediction succeeds and fails

**Gradient conflict: no evidence,** under a weak test (Section 4.3).

**Shared optimizer state: a clear effect on update size, a small effect on learning.** The square-root prediction *succeeds* in mid-training: √s matches Adam's two- to three-fold shrinkage within 0.01–0.14 in rounds 9–64, and separate states restore the size; SOAP shrinks less. It *fails in size* elsewhere: across all 32 blocks √s is only a lower bound, perhaps because a whole-model s misstates how much each weight shrinks. It *fails in consequence*: the much smaller update costs only a few points of math training success, restoring its size does not change math training success consistently, and held-out math does not fall. The size of the math update alone does not set the speed of math learning here.

**Shared clip: active, but not separated from the state.** It binds on 51–78% of shared-state updates against 5–12% in math-only runs (27.1% in the Adam repeat), mostly because of the puzzle gradient; for Adam and SOAP, a constant clip scale cancels, but its changes over training do not. The separate-state condition cannot isolate the clip.

**Missing learning signal fits Muon, not Adam or SOAP.** Adam and SOAP gain math signal as they learn, with or without puzzles. Muon loses it, most of all with separate states and without puzzles, and keeps moving at full size. The largest Muon effects are consistent with this loss of signal and a learning rate near the edge of stability, rather than with interference between tasks.

**Separate states lower puzzle success at the end of training.** In all six pairs, puzzle success is lower with separate states, on training puzzles in rounds 113–128 and on held-out puzzles at round 128. Earlier this is not always so: SOAP seed 0 with separate states leads on held-out puzzles at rounds 32–80 by 6–8 points. We report the end-of-training pattern as a sign count over six pairs, with two caveats: puzzle training success is noisy, and the condition also changes the clip and update size, so the cause is unknown.

**Cost.** A shared-state round costs 1.2–1.7 (Adam), 1.8–2.3 (SOAP) and 1.2–1.4 (Muon) times a math-only round. Checkpoints took about 15–126 GB per run.

## 8. Phase B: thinking mode (screening only)

Phase B was to test whether the Phase A results hold in thinking mode, in which Qwen3 writes a long reasoning trace before its answer. Thinking changes answer length and which items are hard, and so could change the learning signal and the role of truncation.

Phase B kept the Phase A design with two changes. The length limit rose to 30,720 tokens, chosen from pilot runs on development items: at 16,384 tokens, 44% of pilot math answers were truncated; at 30,720, 4.2% (1.2% for puzzles). Pilot math answers averaged about 15,600 tokens, eight times Phase A's. Training was cut to 80 rounds, as Phase B was forecast at about 3,300–5,500 GPU-hours against 586 for Phase A; with a constant learning rate, these rounds compare directly with rounds 1–80 of Phase A.

Each difficulty level k is a **bin** that the draw must fill with 11 or 10 items; if a bin is projected to run short, the pre-registered rule screens a **reserve pool** of further candidates. The puzzle screen finished (1,443 items, 68,176 answers, 0.36% truncated). The math screen covered 1,590 of 1,804 candidates (61,632 answers, 4.6% truncated, mostly in a few items), and 53 of the reserve pool's 463 items (1,360 answers, 3.9% truncated).

| Item set | k = 0 | k = 1 | k = 2 | k = 3 | k = 4 | k = 5 | Status |
|---|---|---|---|---|---|---|---|
| Target | 11 | 11 | 11 | 11 | 10 | 10 | |
| Math, held-out | 239 | 43 | 26 | 20 | 19 | 14 | filled |
| Math, training (with reserve pool) | 199 | 30 | 19 | 21 | 15 | 8 | k = 5 short by 2 |
| Puzzles, held-out | 280 | 66 | 29 | 24 | 22 | 12 | filled |
| Puzzles, training | 189 | 59 | 34 | 32 | 20 | 12 | filled |

*Table 5. Phase B eligible items by number of successes k in 64 answers. The k = 0 counts precede the grader check of zero-success items, which can only lower them.*

With thinking on, truncation is low and hard items are plentiful: every item set has far more k = 0 items than needed. The scarce bin is k = 5, where math training reached 8 of 10, including one reserve item. Work stopped when access to the compute cluster ended, before the grader check, item selection, baseline sampling and all training. **This report makes no claim about thinking mode.** The screening data, with every answer, are kept (Appendix C).

## 9. Conclusions

These conclusions apply to Qwen3-1.7B with thinking mode off, one learning rate per optimizer and two seeds.

1. **Do hard puzzles slow math learning?** For Adam, slightly, on the training items of both seeds; neither effect is beyond noise against the original reference, but seed 0 is (1.62 times) against the repeat. For SOAP the seeds disagree; for Muon, puzzles go with faster learning against a collapsing reference. Average gaps are a few points; 8-round gaps reach 11.5 points, 1.4 times the 8.2-point noise. On held-out math, puzzles cost nothing at round 128, and they add 37–49 points of held-out puzzle success for Adam and SOAP.
2. **Through which mechanism?** No average gradient conflict, under a weak test. The shared state shrinks Adam's math update by about √s in mid-training, but this changes learning little. The shared clip binds often but cannot be separated from the state.
3. **Does it depend on the optimizer?** Yes. Adam and SOAP gain math signal over time; Muon at our learning rate loses it and keeps moving at full size, which fits its results better than interference.
4. **Do separate optimizer states help?** They restore the size of the math update for Adam and SOAP, but their effect on math training success is inconsistent, and they lower puzzle success in every pair. Muon separate-state runs collapse earlier and deeper.

The broadest lesson concerns noise. Runs that differ only by GPU nondeterminism differ by about 5 points in math training success, and once by 26.9 points in puzzle training success. Most effects here are of that size. Studies of interference in RL fine-tuning need repeats, or many more seeds, to measure them.

## 10. Limitations

- **Few seeds, one noise reference.** Two seeds per condition. The noise standard is one pair of Adam math-only runs, assumed to hold elsewhere; it gives no puzzle noise, which one restart shows can be large. Adam seed-0 results depend on the reference copy (Section 3).
- **Resumed runs** follow the same distribution as uninterrupted runs, not the same path (GPU nondeterminism).
- **Length limit.** Truncation changes at different rates per optimizer and run, so success mixes skill and answer length.
- **Learning rates.** One rate per optimizer, matched by drift. SOAP runs below matched drift; Muon one grid step below an unstable rate, with its AdamW part at six times the Adam rate.
- **Design.** The separate-state condition changes state, clip and total update size together. Without puzzle-only runs, we cannot say whether math slows puzzle learning.
- **Diagnostics** are whole-model values, without a math–math cosine baseline; √s applies to Adam only.
- **Scope.** Qwen3-1.7B, thinking mode off.

## 11. Incomplete work

**Not done.** Phase B stopped with one math training bin two items short and 7 of the 24 parallel screening jobs for math unfinished (1,590 of 1,804 candidates screened). These controls were not run: puzzle-only runs; more seeds; repeats for SOAP, Muon and the mixed conditions; math-only Adam at about 0.4 times the learning rate, to test whether a smaller math update alone slows learning; a math–math baseline cosine; and Muon at a lower rate, or Muon that skips the update when the math gradient is zero.

**Possible with existing logs.** (1) Gradient replays of the separate-state runs under all four combinations of shared or separate state and clip, to separate state from clip. (2) Replay updates that split the Muon update by task. (3) Per-layer analysis of gradient alignment and size, from gradient sums kept for 30 layer groups at every update. (4) Overlaps between interrupted runs and their new attempts, for a better noise estimate. (5) Per-update policy drift, answer entropy, a check that each update lowers the math loss, and per-answer lengths.

## Appendix A. Cost per run

| Optimizer | Condition, seed | Tokens per round | Seconds per round | Tokens per answer, math / puzzle | GPU-hours |
|---|---|---|---|---|---|
| Adam | math-only, 0 | 414,664 | 338 | 3,240 / — | 18.6 |
| Adam | math-only, 0 (repeat) | 337,638 | 265 | 2,638 / — | 13.7 |
| Adam | math-only, 1 | 484,273 | 403 | 3,783 / — | 23.3 |
| Adam | shared-state, 0 | 645,656 | 558 | 3,651 / 1,393 | 29.1 |
| Adam | shared-state, 1 | 564,204 | 498 | 3,183 / 1,225 | 25.9 |
| Adam | separate-state, 0 | 580,661 | 491 | 3,232 / 1,304 | 25.7 |
| Adam | separate-state, 1 | 699,751 | 624 | 4,092 / 1,375 | 33.0 |
| SOAP | math-only, 0 | 314,641 | 273 | 2,458 / — | 14.2 |
| SOAP | math-only, 1 | 357,182 | 309 | 2,790 / — | 16.3 |
| SOAP | shared-state, 0 | 507,410 | 503 | 3,225 / 739 | 24.4 |
| SOAP | shared-state, 1 | 775,428 | 707 | 3,806 / 2,252 | 37.4 |
| SOAP | separate-state, 0 | 610,554 | 623 | 3,795 / 975 | 31.0 |
| SOAP | separate-state, 1 | 509,839 | 504 | 2,698 / 1,286 | 24.4 |
| Muon | math-only, 0 | 514,742 | 406 | 4,021 / — | 23.0 |
| Muon | math-only, 1 | 636,286 | 583 | 4,971 / — | 31.5 |
| Muon | shared-state, 0 | 703,801 | 564 | 3,063 / 2,436 | 30.5 |
| Muon | shared-state, 1 | 817,757 | 689 | 4,171 / 2,217 | 37.7 |
| Muon | separate-state, 0 | 1,009,238 | 848 | 5,785 / 2,100 | 48.2 |
| Muon | separate-state, 1 | 957,644 | 788 | 5,081 / 2,401 | 42.0 |

*Table A1. Cost per run, 128 rounds each. GPU-hours cover training rounds and held-out evaluation, not start-up, checkpoints or rounds rerun after a resume. Phase A total, including SGD: 586.2 GPU-hours.*

## Appendix B. SGD (exploratory)

SGD with momentum (learning rate 2.5e-3, chosen by the same drift rule) was removed from scope mid-study; its runs are incomplete and support no conclusion. At this rate SGD did not learn math (Figure 11): math training success stayed at 2.7–5.6% in every 16-round block of every run. In the one complete run (shared-state seed 0), puzzle training success rose to 49.9% in rounds 113–128, held-out puzzle success to 32.9%, and held-out math fell from 5.4% at round 16 to 1.0%. The math-only run stopped at round 111, with 75% of held-out math answers truncated by round 96.

![Figure 11](figures/curves_sgd.png)

*Figure 11. SGD with momentum (exploratory), drawn as in Figure 2. A vertical tick marks the last round of an incomplete run: math-only seed 0 (round 111) and shared-state seed 1 (round 80).*

## Appendix C. Reproducibility and data

One build script makes every Phase A number, table and figure from the exported logs, dropping rounds that ran twice, without network calls. Further scripts make the Muon analysis (Section 6.3), run the analysis tests, tally the Phase B screening, and draw Figure 1 and the overview figure. Run from the study folder:

```
PYTHONPATH=code ~/.venvs/qis-analysis/bin/python reports/intermediate/build/make_all.py --export artifacts/results/boi-A-export9/export
PYTHONPATH=code ~/.venvs/qis-analysis/bin/python reports/final/build/muon_collapse.py --export artifacts/results/boi-A-export9/export
PYTHONPATH=code ~/.venvs/qis-analysis/bin/python reports/intermediate/build/test_analysis.py
python3 reports/final/build/phaseB_screen.py
~/.venvs/qis-analysis/bin/python reports/final/build/noise_figure.py --export artifacts/results/boi-A-export9/export
PYTHONPATH=code ~/.venvs/qis-analysis/bin/python reports/final/build/headline_figure.py --export artifacts/results/boi-A-export9/export
```

The Muon analysis uses a corrected script: an earlier version ranked tied values in arbitrary order when it computed rank correlations; the corrected version gives ties their average rank. On the final rerun, the Phase A tables reproduced byte for byte and all 11 tests passed, also from a clean checkout of the repository. In a clean checkout, the exported logs are in `artifacts/snapshots/latest/results/`; link each folder there into `artifacts/results/` before running the commands. The Phase B tally and the per-layer data need the offline copy described below, which git does not hold.

The full logs are kept offline in `artifacts/babel-export/` (about 1.9 GB, not tracked by git): per-update logs with gradient sums for 30 layer groups (28 decoder layers, the shared embedding and output layer, the final normalisation layer); rewards, held-out evaluations, item schedules and run-start records; every Phase B screening answer with its text; and the candidate item pools. The build reads a smaller export without the per-layer sums. Checkpoints were not kept, so training cannot be resumed, but every logged analysis can be rerun.

Software: Python 3.12, vLLM 0.31.0, PyTorch 2.13.0, Transformers 5.10.4, Math-Verify 0.9.0, Reasoning Gym 0.1.25.
