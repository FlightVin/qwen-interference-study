# One Adam State, Two Tasks: How a Shared Optimizer Slows Hard-Math Learning in GRPO

## Abstract

When a language model is post-trained with reinforcement learning on several tasks at once, one task can learn more
slowly than it would alone, even when the tasks' gradients do not conflict. We test one explanation: the tasks share
Adam's running average of squared gradients, so the task with smaller gradients takes a smaller step. We trained
Qwen3-1.7B with GRPO on hard competition math, alone or mixed with word puzzles, with one shared Adam state or one state
per task, and judged each setup mainly by its training progress. With a shared state, easy puzzles cut the hard-math
step to between an eighth and two fifths of its size alone, close to the square root of hard math's share of the
squared gradient. Hard-math training success stalled in all five seeds. In both seeds tested, hard math trained alone
with an equally small step stalled in the same way; as far as this design can show, the cut is enough to cause the
stall. Separate states restored the step in every seed. Averaged over five seeds, they also restored training progress in
rounds 33–48, less clearly later; the pre-registered test of this repair is undecided. Separate states can match hard
math alone only if the puzzle updates have no net effect on hard math's reward. They matched it on average (+1.2
points), but the uncertainty allows a net cost of up to 60% of the slowdown, and the logged cosines do not measure this
effect. Training to 128 rounds showed that the cut persists, yet the
shared-state run caught up, fully in one seed and partly in the other. On unseen problems, no clear effect was found.

## 1. Introduction

Reinforcement-learning post-training of language models now usually mixes many tasks in one run, such as mathematics,
code and puzzles with checkable answers. Sometimes one task learns more slowly in the mix than it would alone. The usual
explanations are conflicting gradients, unequal sampling of tasks, or interference through the shared data.

An earlier study in this project found a slowdown that gradient conflict did not seem to explain. It trained Qwen3-1.7B
with GRPO on 32 hard competition-math problems for 128 rounds, in two seeds, alone or with one of two companion tasks:
easy word puzzles or related competition math. The easy puzzles lowered hard-math training success by 9.8 and 4.0 points
in the two seeds over rounds 33–48, yet the two tasks' gradients were nearly perpendicular. Under plain gradient
descent, perpendicular gradients cannot slow each other to first order. That pointed to something else coupling the
tasks.

This report tests one candidate: the optimizer. For every weight, Adam keeps a running average of squared gradients and
divides each update by its square root. If two tasks share this average, a task with large and frequent gradients fills
it, and the other task's step shrinks. The natural repair is a separate Adam state per task, as AdaTask proposed for
supervised multi-task learning (Section 6.1).

The analysis separates two ways in which training one task can affect another. The *direction effect* is the push that
the other task's update gives along what this task needs; gradient conflict is a negative direction effect. The *scale
effect* changes the size of this task's step without turning it. A shared Adam state creates a scale effect. Separate
states remove it but leave the direction effect, so they can fully repair the slowdown only if the direction effect and
related indirect effects net to about zero. Sections 2.1 and 4.7 make this precise and test it.

We judge every setup mainly by its *training progress*, because the mechanism acts on how fast GRPO raises the reward on
the training problems. Transfer to unseen problems is a separate question about generalization, which we treat briefly
at the end of the results (Section 4.11).

**Key terms.** A *round* samples 4 hard-math problems (and, in joint training, 4 puzzles), draws 16 answers for each,
and then takes 4 optimizer steps. Eight rounds form a *block*. *Training success* is the fraction of correct answers
sampled on the training problems; *training progress* is its rise over rounds. The *hard-math step* is the size of the
weight change caused by hard-math gradients; Section 3.3 defines the three ways we measure it relative to hard math
trained alone. The *hard-math share* is hard math's share of the squared gradient that Adam stores. The main setups are
*hard math alone*, *shared state* (hard math and puzzles with one Adam state) and *separate states* (one Adam state per
task).

We ask four questions:

1. **Does a shared Adam state cut the step of the task with smaller gradients, as simple arithmetic predicts?** Yes: to
   0.13–0.38 of its size alone with easy puzzles, within a factor of two of a square-root law in 87 of 90 blocks.
2. **Is the cut alone enough to slow training progress?** Yes, for the first 64 rounds and as far as this design can
   show: hard math alone, with its learning rate cut to give the same small step, stalled like the shared-state run.
3. **Do separate states restore training progress, and why can they?** On average in rounds 33–48, yes, though the
   pre-registered test is undecided. A full repair requires near-zero net direction and indirect
   effects; the data are consistent with that but cannot exclude a moderate cost.
4. **How long does the slowdown last?** It grew to round 64. By round 128 the shared-state run had caught up, fully in
   one seed and partly in the other, although its step stayed cut.


## 2. The mechanism

### 2.1 Two ways one task can affect another

Adam updates each weight by

> Δw = −lr · m̂ / (√v̂ + ε),

where *m*, the *momentum*, is a running mean of the gradient, and *v*, the *second moment*, is a running mean of the
squared gradient; the hats mark Adam's bias correction. With the standard settings, *m* remembers about the last 10
optimizer steps (β1 = 0.9) and *v* about the last 1,000 (β2 = 0.999). Dividing by √v normalizes the update, so tasks with
large and small gradients take similar steps.

With two tasks, the momentum is linear in the gradient, so *m* = *m*_hard + *m*_puzzle, and each update splits exactly
into a hard-math part *u*_hard and a puzzle part *u*_puzzle (Appendix B.1). To first order, the change in hard math's
expected reward *J* over one optimizer step is

> ΔJ ≈ ∇J · *u*_hard + ∇J · *u*_puzzle.

The first term is hard math's *own progress*, which grows with the size of the hard-math step. The second term is the
direction effect. It is negative when the tasks conflict and positive when one task helps the other. Beyond first
order there are *indirect effects*: the curvature of *J* along the puzzle updates, and the change in the answers hard
math samples once the puzzles have moved the weights.

Hard math alone has only its own progress, at full size. Separate states give hard math exactly the update it would
compute alone from the same history of hard-math gradients, so its own progress is at full size, and the direction and indirect
effects are present (Appendix B.4). A shared state keeps those effects and shrinks own progress; this is the scale effect (Section 2.2).

This qualifies a common intuition: that separate states work only because the tasks do not interfere, since
Adam-corrected gradient cosines are near zero in expectation. Two consequences follow. First, a shared state can slow
hard math even with a zero direction effect, because it acts on
the size of the step. Second, separate states restore the step whatever the direction effect is, but they can match
hard math alone only if the direction and indirect effects together average to about zero. If the tasks conflicted,
separate states would still help but would leave hard math behind, and a conflict-removal method such as PCGrad
(Section 6.5) would also be needed. If the tasks helped each other, separate states would keep that help.

### 2.2 How a shared second moment cuts the step

The second moment is not a sum, because it squares the combined gradient; in every weight the square contains a cross
term, 2 · *g*_hard · *g*_puzzle. Summed over weights, this term is at most the largest cosine magnitude between the two
gradients times the sum of the two tasks' second moments (Appendix B.2). When the gradients are nearly perpendicular and
their cosine varies in sign, the cross term averages out, *v* ≈ *v*_hard + *v*_puzzle, and hard math's part of the update
is divided by √(*v*_hard + *v*_puzzle) instead of √*v*_hard. This gives a simple law:

> **hard-math step with a shared state ≈ hard-math step alone × √(hard-math share)**

*Proof sketch.* If hard math holds the same fraction *s* of *v* in every weight, then *v* = *v*_hard / *s*, and the
divisor grows by 1/√*s*. Appendix B.3 treats a share that varies over weights.

Two inputs set the share: how large each task's gradients are and how often they arrive. A task with a gradient on a
fraction *f* of steps, of squared norm *G*², contributes about *f* · *G*² (Appendix B.3). We measure the share after
gradient clipping, accumulated from the first step. The 64-round runs last at most 256 steps, well within Adam's
1,000-step memory, so this is close to the share Adam holds. The law assumes a cross term that averages out in each weight,
not only in the sum; a share that is similar in every weight; a negligible ε; and hard-math gradients of similar
size in the joint run and the run alone. The two runs follow different policies, so the last holds only on average, and
we test the law on eight-round blocks.

A worked example uses the medians measured later (Section 4.2). A hard-math gradient of norm 0.46 on 38% of steps and a
puzzle gradient of norm 2.9 on 83% give a share of about 1.1% before clipping; √0.011 ≈ 0.10, so the hard-math step
falls to about a tenth. Clipping raises the share to about 2.5% (Appendix B.3).

<img src="figures/paper/fig01_mechanism.png" alt="Figure 1" width="85%">

*Figure 1. A shared second moment shrinks the step of the task with smaller gradients (schematic). Left: one shared
state, filled by the puzzles' larger, more frequent gradients. Right: one state per task; each takes its step alone.*

The mechanism needs no gradient conflict, so conflict-based methods cannot see it. It is lopsided: the task with the
smaller share loses most of its step, while the other barely changes.

### 2.3 Predictions made before training

Before training any model, we ran the arithmetic on synthetic gradients (4,096 weights, 192 steps, 12 seeds). A "hard"
task had a gradient on 40% of steps. A companion had perpendicular gradients four times larger, on every step until step
64 and on 30% of steps after. Success did not affect which gradients arrived, so the simulation has no on-policy
feedback. With one shared state, the hard task progressed along its true direction at a quarter of its rate alone
(Figure 2). Separate states and equal gradient sizes restored the full rate; removing the clip made the cut stronger; one task per
step or a shorter memory barely helped (Figure 2). The simulation is arithmetic, not evidence about language models; it
fixed these predictions in advance.

<img src="figures/paper/fig02_simulation.png" alt="Figure 2" width="85%">

*Figure 2. In a simulation, a shared state cuts the hard task's progress to 0.25 of its rate alone; separate states
(1.00) or equal gradient sizes (1.01) restore it. Without the clip: 0.17; one task per step: 0.26; β2 = 0.95: 0.32;
separate states that step only when their task has a gradient: 0.64 (12 seeds; error bars are standard deviations).*

### 2.4 First evidence from the earlier study

The earlier study had logged, for one seed over 128 rounds, the split of every update into its hard-math and companion
parts. With easy puzzles, the hard-math block ratio (the step summed over each eight-round block; Section 3.3) rose from about a fifth to about two fifths and tracked √(share)
within a factor of two in all 16 blocks. With related math, the step was cut to about 0.45, as the law predicts, yet hard
math learned at least as well as alone (26.3% against 24.0% training success over rounds 49–128). So a step cut does not
always slow training. Section 2.1 suggests one reason, which was not tested: related math may have a positive direction
effect that offsets smaller own progress. This exploratory, one-seed observation motivated the causal test of Section 4.4.

## 3. Experimental design

### 3.1 Model, algorithm and tasks

We trained Qwen3-1.7B with GRPO (group relative policy optimization). For each problem, the model samples a *group* of 16
answers, each rewarded 1 if correct and 0 otherwise. An answer's *advantage* is its reward minus the group mean, divided
by the group's standard deviation. A group in which every answer is right, or every answer is wrong, gives no gradient;
only *mixed* groups carry a learning signal. On hard problems, most groups are all wrong.

The loss follows PPO (proximal policy optimization). Each token's term is weighted by its advantage and its *importance
ratio*, the token's probability under the current weights divided by its probability when sampled. A *ratio clip* stops
the gradient once this ratio has moved more than 0.2 from 1 in the direction the update favors. It does not stop a ratio
that grows on a token of a wrong answer, so one such token can produce a very large gradient. The loss averages token
terms within each answer and is divided by a fixed constant, so a group's gradient has the same scale with one task or
two.

Each optimizer step trains on one hard-math group and, jointly, one puzzle group, through separate backward passes. The optimizer is AdamW (learning rate 2×10⁻⁶, β1 = 0.9, β2 = 0.999, ε = 10⁻⁸, no weight decay) with its state in
32-bit precision. A *gradient clip* rescales the gradient when its norm exceeds 1.0. Answers are capped at 8,192 tokens;
a truncated answer earns no reward. Runs last 48 rounds; the core setups of seeds 2–4 and the matched-step runs continue
to round 64. 

The tasks are:

- **Hard math:** 32 olympiad-level training problems from Omni-MATH, which the base model solves 2.3% of the time, each
  revisited every 8 rounds, and 32 held-out problems of the same difficulty.
- **Easy word puzzles:** word sorting, letter jumbles and spelling words backward, solved 41% of the time; 64 for
  training and 64 held out.
- **Hard word puzzles:** the same generators at harder settings, kept if the base model solved them 3 to 5 times in 64
  attempts (about 6%); 64 for training and 64 held out, with the grader checked by hand on 24 answers per type.
- **A MATH-500 subset:** 100 ordinary problems (76.0% for the base model), to check that general math is not damaged.

### 3.2 Training setups

Each setup answers one question. Within a seed, every setup sees the same hard-math problems in the same order, with the
same sampling seeds. The first three rows are the *core setups*.

| Setup | What changes | Question | Seeds |
|---|---|---|---|
| Hard math alone | hard math only, one Adam state | the reference | 2–6 |
| Shared state | hard math and easy puzzles, one Adam state | do the puzzles slow hard math and cut its step? | 2–6 |
| Separate states | as above, one Adam state and one gradient clip per task | does removing the shared state repair the slowdown? | 2–6 |
| Matched step | hard math only; learning rate cut each round to match the shared-state hard-math step | is the step cut alone enough? | 2, 3 |
| Halved or doubled learning rate | hard math only; learning rate × ½ or × 2 | how does learning depend on step size? | 2 |
| Skip empty steps | hard math only; no optimizer step without a hard-math gradient | do Adam's steps between gradients matter? | 2 |
| Short memory | β2 = 0.95, hard math alone and shared state | does a shorter memory lift the cut? | 2 |
| No clipping | shared state without a gradient clip (12 rounds) | is clipping needed for the cut? | 2 |
| One task per step | shared state; each step sees one task (8 steps per round at half the learning rate; 12 rounds) | is sharing a step needed for the cut? | 2 |
| Hard-puzzle companion | shared and separate states, with hard puzzles | does a companion that stays hard cut more? | 2, 3 |
| Puzzles alone | easy or hard puzzles only | the reference for puzzle learning | 2 |

### 3.3 What we measure, and why training progress comes first

**Training progress is the main outcome.** The mechanism predicts the size of each hard-math step and, through hard
math's own progress in Section 2.1, a slower rise of the quantity GRPO is meant to raise: the expected reward on the training
problems under the sampling policy. Training success estimates that quantity directly. Held-out pass@1, the fraction of
correct attempts on unseen problems, answers a different question: whether what the model learned on 32 training
problems carries over. The mechanism predicts nothing about generalization. With only 32 training problems, each seen every
8 rounds, a run can fit them much faster without solving more unseen problems. The pre-registered tests fit this order: their decisive tests were on step size,
and their success tests used training success; the plan listed held-out pass@1 among the supporting measures. Treating
held-out results as secondary is still a choice of emphasis that we make after seeing them, so we report them in full
(Section 4.11 and Appendices A.5 and E). Training success is noisy, since each round samples only 4 problems, so we
average over blocks and seeds and re-evaluate the final weights.

**The hard-math step** is the size (L2 norm over all 1.72 billion weights) of the hard-math part of each update. With a
shared state, we keep a separate running momentum of the puzzle gradients, divide it by Adam's √v̂ + ε to get the puzzle
part, and take the hard-math part as the rest of the applied update. With separate states, each task's part is its own
state's update. Relative to hard math alone in the same seed and rounds, we report it in three forms:

- the **block ratio** sums the step over all 32 optimizer steps of a block, counting both how far each step moves and
  how many steps move; the law predicts this quantity;
- the **per-gradient ratio** averages the step over the steps that carry a hard-math gradient, measuring how far each
  learning signal moves the weights;
- **movement per gradient** divides the block's summed step by its number of gradient-carrying steps, crediting each
  gradient with the momentum-only steps that follow it.

At the first optimizer step, v̂ equals the squared gradient, so every weight moves by ±lr. Where the two tasks' gradients
nearly cancel in a weight, the split gives both parts large, opposite values, which inflates the first block's ratio.
We call this the *first-step artifact* and exclude the first step from all ratios, except in two pre-registered tests
that kept it (Sections 4.2 and 4.9).

**Direction.** On every optimizer step we logged three cosines between the tasks: of the raw gradients; of the gradients
divided by √v̂ + ε of the second moment before the step; and of the hard-math and puzzle parts of the applied update. We
also logged how far each part moved the weights along a fixed hard-math direction (Section 4.7).

**Other measurements.** Each round records success per task, gradient norms before and after clipping, the hard-math
share and answer lengths. Held-out sets are evaluated every 8 rounds with 8 attempts per problem, and the final weights
with 64. The log-likelihood of stored correct solutions fell by 0.04 to 0.18 over 48 rounds for hard math alone, even
while it learned, because the answer style drifts from the base model's; we do not use it as evidence of learning.

### 3.4 Pre-registration and how results are judged

Before the runs, we wrote down seven hypotheses, each with a decisive test on step size and a refutation condition; all
but the last also had a supporting test on training success:

1. **Square-root law:** with a shared state, the hard-math step equals its step alone times √(hard-math share).
2. **Sufficiency:** the step cut alone produces the slowdown.
3. **Repair:** separate states remove the slowdown.
4. **Memory:** the cut persists after the puzzles are mostly solved, because the second moment has a long memory.
5. **Hard companion:** a companion that is never solved suppresses hard math for the whole run.
6. **Momentum boost:** alone, Adam gives a rarely rewarded task extra movement by stepping on its momentum between
   gradients.
7. **Neither clipping nor shared steps** is needed for the cut.

A hypothesis is *supported* when its test is met, *refuted* when its refutation condition is met, and *undecided*
otherwise. A run is *invalid* for a test when it fails a validity check the test requires. *Exploratory* marks a result
from one seed or from an analysis chosen after seeing the data. We report each verdict as the rule gives it, even where
the success numbers agree with our account; Table G.1 lists them all.

The tests use seeds 2–4 and the *test window*, rounds 33–48. Seeds 5 and 6, a second window (rounds 49–64) and several
diagnostics were added later; seeds 5 and 6 are reported per seed, by a rule written before they ran. Seed-to-seed
spread is large: within each core setup, two seeds differed by up to 9.3 points of hard-math training success in the
test window. Some tests compare a difference against this *noise floor*. Our own claim that the easy-puzzle slowdown is
real rests instead on its consistency across seeds.

## 4. Results

### 4.1 With a shared state, easy puzzles stall hard-math training progress

In the test window, hard-math training success with a shared state was 3.6–5.9% across the five seeds, close to the base
model's 2.3%. Hard math alone reached 9.7–14.5%. The gap was 6.1 to 8.6 points in every seed (Figure 3), and in seeds
2–4, which continued to round 64, it widened to 9.2–14.8 points in rounds 49–64. Within 64 rounds, the slowdown is a
stall, not a short delay; Section 4.10 covers later rounds.

<img src="figures/paper/fig05_core_success.png" alt="Figure 3" width="59%">

*Figure 3. Hard-math training success: a shared state stays near the base model; separate states learn like hard math
alone (bold: mean of seeds 2–6; thin: seeds; 8-round moving average; shaded: test window).*

### 4.2 The shared state cuts the hard-math step

With a shared state, the block ratio was 0.13–0.38 in every block of every seed, and the per-gradient ratio about a
quarter (0.21–0.26). With separate states, the per-gradient ratio was 0.86–1.07 in every seed: the step was restored
(Figure 4).

<img src="figures/paper/fig07_hard_step.png" alt="Figure 4" width="59%">

*Figure 4. Size of the hard-math part of the update per round: cut by the shared state, restored by separate states
(bold: mean of seeds 2–6; thin: seeds; 4-round moving average).*

The hard-math share explains the size of the cut. Hard math contributed less than 1% of the squared gradient in the
first rounds and about 4% by round 48, so √(share) was about 0.05–0.2. Both inputs work against hard math. Its gradients
are smaller: before clipping, their median norm was 0.44–0.49 against 2.63–3.26 for the puzzles, which lay above the
clipping threshold. And they are rarer: hard math had a gradient on only 36–41% of optimizer steps, the puzzles on
82–84%, because most hard-math groups are all wrong. Why hard-math gradients are smaller is not established; their answers
are about ten times longer (2,300–3,500 tokens against 210–420), but another study found no such length effect (Section
6.2).

*Verdict on the square-root law.* The pre-registered test kept Adam's first step. It required, in each seed, a block ratio of at
most 0.5 in every block and a ratio within a factor of two of √(share) in at least five of six blocks. The pre-registered
seeds 2 and 4 met it, and so did the added seed 5: the hypothesis is **supported** in those seeds. In seeds 3 and 6, one
block failed only because of the first-step artifact, so those seeds are **undecided**.

### 4.3 How well the square-root law holds

We tested the law on every run that logged the update split, in this study and the earlier one: 90 shared-state blocks
across three companions and 48 separate-state blocks. The predicted ratio spans a tenfold range, from 0.05 to 0.55, and
the measured block ratios follow it (Figure 5): within a factor of two in 87 of the 90 shared-state blocks (85 of 90 with
Adam's first step). All 48 separate-state blocks lay between 0.72 and 1.34, against a prediction of 1.

The law's first assumption holds in aggregate. In the shared-state runs, the cross term 2 · *g*_hard · *g*_puzzle, summed over
weights and steps, came to −0.06% to +0.09% of all squared gradient entering Adam. We did not check it weight by weight.

The law errs in one consistent direction. With easy puzzles, the measured step is about a third larger than predicted
(median ratio 1.27–1.60 per run); with hard puzzles and related math, the prediction is close (1.06–1.15 and 0.94).
Appendix B.3 shows a sufficient condition for this direction of error. The step depends on the share averaged over
weights in proportion to how much hard math moves them, while the global share is weighted toward weights where the
puzzles' gradients are largest. If puzzle gradients concentrate in weights that hard math barely uses, the global share
understates hard math's effective share. Predicting layer by layer changes the result by only 1–6%, so any such
concentration would occur within layers. We did not test this. Appendix D covers the three misses and the fit within
runs.

<img src="figures/paper/fig21_law.png" alt="Figure 5" width="59%">

*Figure 5. Measured block ratio against the predicted √(share), first step excluded; separate-state runs at 1. Dashed:
equality; grey band: a factor of two.*

### 4.4 The step cut alone is enough to stall training progress

A smaller step and slower training occur together in the shared-state runs, but the puzzles might slow hard math in other
ways too, such as a direction or indirect effect. To test whether the smaller step is *sufficient*, we ran
*matched-step* runs: hard math alone, with its learning rate cut round by round so that its step matched the
shared-state run of the same seed. Each round's multiplier was the shared-state run's hard-math update divided by that of
hard math alone, averaged over five rounds and bounded between 0.05 and 1.5.

A run was *valid* if its step stayed within 15% of the shared-state run's in every block; the hypothesis was then
*supported* if its success fell within the noise floor of the shared-state run's, and *refuted* if it differed by more
than the floor in every seed.

In both seeds, the matched-step runs stalled like the shared-state run, within 1.2 points in all three runs (two in seed 2, one of them a rerun, and one in seed 3) (Figure 6).
Shared-state answers stay short, and in seed 2, rounds 41–64, the matched-step run wrote equally short answers
(2,200–2,500 tokens, against 2,100–2,600) without seeing a puzzle. The short answers come from the small step.

<img src="figures/paper/fig10_lr_cut.png" alt="Figure 6" width="85%">

*Figure 6. Matched-step runs stall like the shared-state run (left: seed 2, with the rerun; right: seed 3).*

Seed 3 was valid, and its matched-step run averaged 0.6 points below the shared-state run in the test window, so the
hypothesis is **supported**. Seed 2 is formally **invalid**: its first run fell outside the 15% band in one block (ratio
0.72) because by chance only 7 of its steps there carried a hard-math gradient, against 9, and the one allowed rerun
overshot in the same block (1.21). Both seed-2 runs nonetheless tracked the shared-state run. Since success in
all these runs stays near the base model's level, the test shows that the cut is enough to produce a stall, not that
nothing else contributes.

### 4.5 Step size and learning (one seed)

In seed 2 (Figure 7), halving the learning rate stalled hard math (3.8% training success in the test window, against
9.7% at the standard rate and 2.7% for the matched-step run). Doubling it gained nothing (8.1%). The standard rate was
the best of the three.

<img src="figures/paper/fig12_dose_response.png" alt="Figure 7" width="59%">

*Figure 7. Halving the per-gradient ratio stalls learning; doubling it gains nothing (seed 2). Training success in the
test window against the per-gradient ratio (log scale).*

The run that skipped empty steps is harder to read. Alone, Adam steps even when hard math has no gradient: the zero
enters *v*, and the momentum keeps moving the weights. Skipping those steps cut the summed hard-math update over 48 rounds
to 0.52 of the standard run's and moved the weights about 30% less far from the base model, yet
the per-gradient ratio stayed at 0.95 and training success barely changed (8.5% against 9.7%). Keeping zeros out of *v*
enlarges the divisor while the momentum stops decaying between gradients, and the two roughly offset on
gradient-carrying steps (Appendix B.5). But the same analysis predicts that skipping cuts movement along hard math's
average gradient to about √0.4 ≈ 0.63, close to the halved learning rate's 0.5, yet one run learned and the other
stalled. With one seed each and differences below the noise floor, this section cannot say what sets the threshold.

Skipping empty steps lowered the movement per gradient in all six blocks, so the momentum-boost hypothesis is
**supported** on step size, though the extra movement did not produce clearly more learning. All results in this section
are exploratory.

### 4.6 Separate states restore the step and, on average, training progress

Separate states restored the hard-math step in every seed. Over five seeds, hard-math training success in the test window
averaged 13.1% with separate states, 11.9% for hard math alone and 4.6% with a shared state (Figure 3), and every
shared-state run was below every run of the other two setups.

We measure the repair by *recovery*, the fraction of the gap between hard math alone and the shared state that separate
states closed (1 means matching hard math alone). Because the gap is only 6–9 points, recovery swings widely with seed
noise: 2.19, 1.02, 0.33, 1.33 and 1.13 in seeds 2 to 6. Seed 2's lead over hard math alone (7.2 points) is
not explained by a larger step, since a doubled learning rate gained nothing; we read it as seed variation. Seed 4
lagged, partly by chance: learning in every run is carried by a few problems that take off at unpredictable times, and a
gradient spike knocked back the problem that separate states were beginning to learn (Appendix F; exploratory).
Easy-puzzle training success with separate states matched the shared state's (80.6–86.5% against 80.7–86.4% in seeds
2–4), below easy puzzles trained alone (88.8%, seed 2 only).

*Verdict on the repair.* The rule had three conditions, and the verdict is **undecided** in both windows:

- **Success** (at least two of three seeds recover at least 0.8 of the gap): met, in seeds 2 and 3.
- **Validity** (separate-state block ratio within 0.8–1.25 in at least five of six blocks): failed, with four of six
  blocks in the band in seed 2 and three in seed 3. The misses follow how many steps happened to carry a hard-math
  gradient, not the movement per gradient: in seed 3, block 5, separate states had 15 gradient-carrying steps against 22
  for hard math alone, while their movement per gradient was 1.10 times that of hard math alone.
- **Puzzles** (easy-puzzle success within 5 points of puzzles alone): failed in seed 2 (8.2 points below) and seed 3
  (7.0 below), met in seed 4 (2.2 below); puzzles alone ran only in seed 2, so for seeds 3 and 4 the comparison crosses
  seeds.

In rounds 49–64, recovery was 1.32, 0.67 and −0.16 in seeds 2–4, again undecided. The repair is clearest in rounds 33–48.

Two other explanations fail. **Answer length:** the setups that learn write longer answers and lose up to a fifth of
them to the token cap, while shared-state answers (2,300–2,700 tokens) are almost never truncated. Counting only
untruncated answers raises the learning setups' success (separate states in seed 2 from 16.9% to 19.9%) without changing
the order of the setup means. **Overall movement:** separate states do move the weights
about 1.4 times further in total, but their puzzle part is the same size as with a shared state (3.13–3.24 against
3.15–3.69, summed L2 norm over 48 rounds), so the extra movement is the restored hard-math step itself. One confound remains: separate states also clip each task's gradient
separately, and these runs cannot separate the clip's effect from the state's.

### 4.7 Why separate states can work: the direction effect

Section 2.1 qualified the intuition that separate states work only because the tasks do not interfere. Separate states
restore the step whatever the direction effect is. What requires near-zero net direction and indirect effects is that
they *match* hard math alone: in a separate-state run, hard math's own progress is the same as alone, so the run differs
from hard math alone only by those effects (Appendix B.4). The intuition therefore states a condition for matching hard
math alone, not for improving on a shared state.

Which cosine matters also needs care. The direction effect pairs hard math's raw reward gradient with the rescaled puzzle
update, ∇J · *D*⁻¹ *g*_puzzle, where *D* holds √v̂ per weight; under Adam, even perpendicular gradients can make this
non-zero. And a cosine from single
steps is diluted by sampling noise: it understates the cosine between the expected gradients by the fraction of each gradient
that is signal rather than sampling noise (Appendix B.4). With these cautions, the logs show (Appendix C):

- **Raw gradients.** On steps where both tasks had a gradient, the median cosine magnitude was 0.012–0.022 per run, and
  the signed mean lay between −0.003 and +0.007, within two standard errors of zero in every run. The gradients are far
  from conflict. Two random directions in 1.72 billion dimensions have a median cosine magnitude of about 1.6×10⁻⁵, 750
  to 1,370 times smaller; this shows that both gradients concentrate in a small part of the weights, not that they share
  a direction.
- **Rescaled gradients.** Divided by √v̂ of the second moment before the step, the median cosine magnitude fell 47- to
  670-fold (4,800-fold without clipping). But this is not the product that sets the direction effect, and it is likely
  dominated by weights whose current gradient is large relative to their history, such as rows of rarely used tokens.
  Its heavy tails and several clearly non-zero means show it is not random-like. So the cosine the intuition names
  is small, but not zero in expectation in every run, and it is not the quantity that matters.
- **Update parts.** In all seven separate-state runs, the cosine between the hard-math and puzzle parts of the update
  averaged −0.002 to −0.004, two to ten standard errors below zero, with 68–87% of steps negative. The same-step rescaled
  cosines do not explain this lean, because they weigh the weights differently. It may come from products across steps,
  for example through curvature (hard math's next gradients partly undoing the puzzles' recent weight change, a
  second-order cost), or from a real conflict along ∇J; neither was tested (Appendix B.4). A small cosine need not mean
  a small cost: own progress also comes from only the small part of hard math's update that points along ∇J.
- **Movement along a hard-math direction.** Along the gradient of the likelihood of stored correct hard-math
  solutions, which hard math's own updates move strongly against, the separate-state puzzle updates moved the weights at
  most an eighth as far, with no consistent sign. This direction is not a progress measure, so this says little about
  the direction effect.

The outcome gives the most direct test. Separate states minus hard math alone averaged +1.2 points over five seeds (95%
interval −4.3 to +6.6; an exploratory interval pooled over pre-registered and added seeds), against a shared-state
slowdown of 7.3 points. This is consistent with a net direction and indirect effect near zero but cannot exclude a net
cost of up to about 60% of the slowdown, or a gain of up to about 90%.

In short, separate states need non-interfering tasks only to match hard math alone, not to help; the rescaled cosines
are the wrong quantity; and the update parts lean slightly against each other. Section 5.2 gives a direct measurement.

### 4.8 What the mechanism needs, and what it does not

Three planned runs, each in one seed, tested what the cut depends on.

**A shorter memory does not lift the cut.** If the cut persisted only because *v* remembers old puzzle gradients, a
shorter memory should lift it once the puzzles are learned. With β2 = 0.95, which forgets within about 20 steps, the
block ratio stayed at 0.15–0.35, and the gap to hard math alone was unchanged (5.96 against 6.06 points). Easy puzzles
keep producing mixed groups long after they are mostly solved: a puzzle answered correctly 90% of the time still gives a
mixed group of 16 about four times in five (1 − 0.9¹⁶ ≈ 0.81). In seed 2 they had a gradient on 22 to 32 of the 32 steps
of every block. The memory hypothesis is **undecided**: its test needs blocks with easy-puzzle success above 85%, and the
highest block within 48 rounds reached 84.8%.

**Neither clipping nor shared steps are needed.** Without clipping, the cut was stronger: a block ratio of 0.11 in rounds
1–8 and 0.22 in rounds 9–12, against 0.15 and 0.24 with clipping. The clip leaves the ratio of two gradients on the same
step unchanged, but it cuts down steps that carry only a large puzzle gradient, which raises hard math's share (Appendix
B.3). With one task per step, the cut was weaker but still large (0.20 and 0.37): the shared second moment carries
puzzle gradients into hard-math steps even when the tasks never share a step. This hypothesis is **supported**.

The simulation's predictions mostly held; one task per step weakened the cut more than predicted.

### 4.9 A harder companion cuts less

The hard puzzles were meant to stay unsolved and keep their gradients large. Instead, trained alone, they rose from 9%
training success in the first block to 58% in the last (55.1% in the test window), and their gradients shrank. With hard puzzles as the companion, hard math held a larger share (7–10%), the per-gradient
ratio was milder (0.29–0.36), and hard math slowed by 3.9 and 5.8 points in the two seeds. Separate states again restored
the step (per-gradient ratio 0.95–1.00) and most of the training progress: the same mechanism, acting more weakly.

The hypothesis is **undecided**, with a different condition failing in each seed. In seed 2, the first block's ratio with
Adam's first step (0.57) exceeded the limit of 0.5, and the 3.9-point slowdown was below the noise floor of 9.3. In seed
3, hard-puzzle success was 6.4 points below hard puzzles alone, beyond the limit of 5 (a comparison across seeds).

### 4.10 Beyond 64 rounds: the cut persists, but the shared state partly catches up

We continued seeds 2 and 3 of the core setups from round 64 to round 128, resuming exactly from the round-64 checkpoints
(Appendix A). The shared state kept the hard-math step cut throughout: its movement per gradient averaged 0.41 of hard
math alone in seed 2 and 0.47 in seed 3, against 0.39 and 0.36 in rounds 57–64 (a measure that credits momentum-only
steps, not comparable with Section 4.2's per-gradient ratio). The puzzles, now at 95–96% success,
still held 85% or more of *v* (memory-weighted share, which down-weights old steps; Appendix A). Separate states stayed
near full size (1.03 and 1.15).

Yet the training-set slowdown shrank. The gap between hard math alone and the shared state fell from +10.8 points in
rounds 49–64 to −3.8 points in rounds 113–128 in seed 2, and from +14.8 to +9.8 points in seed 3: the shared-state run
overtook hard math alone after round 88 in seed 2 and closed about a third of the gap in seed 3. So the stall holds for
the first 64 rounds only; late in training, the step cut does not by itself set the pace. The logs do not show why. Meanwhile the
shared-state run's share of *v* rose from 5–7% to about 14% as more of its steps carried a hard-math gradient, while
hard math alone levelled off (Appendix A.3).

A rescue run, switched to separate states at round 64, could not test whether the slowdown is reversible. Both new
states were copies of the shared state, so the hard-math state inherited the puzzles' large second moment, and Adam's
bias correction kept that copy dominant through round 128 (Appendix B.6). Its movement per gradient over rounds 73–128 was 0.47 and 0.61 of hard math alone, below
the 0.7 that the rule required before judging gains, although seed 3 rose to 0.78–0.92 after round 104 (Appendix A.4).

### 4.11 Unseen problems and general math

Held-out results answer the secondary question of Section 3.3: does slower training progress cost ability on new
problems? At the final weights (round 64 for seeds 2–4, round 48 for seeds 5 and 6), the training-set gaps were large and
clear: hard math alone and separate states each beat the shared state by about 10 points (9.7 and 9.6), with 95%
intervals over problems of about +5 to +15. On the 32 held-out problems these gaps nearly vanished. The slowdown averaged
+1.3 points, positive in only two of five seeds, and the repair +0.7 points; a rule written before the re-evaluation
classed them as unresolved and as no measurable difference (Appendix E). The design could detect held-out gaps of about
2.5–3.4 points across seeds: it rules out gaps as large as those on the training problems, not gaps of 1–2 points. An
extension with 301 held-out problems, at rounds 64, 96 and 128 in two seeds, also found no gap (detection limit about 3.7
points; Appendix A.5). Slower training progress thus did not show as a measurable loss on unseen problems: every setup stayed
within a few points of the base model there, so most of what was learned was specific to the 32 training problems.

On MATH-500 at round 48, separate states scored 81.8% and 78.8% in seeds 2 and 3, the shared state 77.0% and 74.8%,
and hard math alone 78.8% and 76.3%: the repair did not damage general math. Doubling the learning rate cost 9 points
(69.8% against 78.8%, seed 2).

## 5. Discussion

### 5.1 What the study establishes

The scale effect was strong. Through the shared per-weight divisor, the task with the smaller summed squared gradient
takes a step cut by about the square root of its share, and in sparse-reward GRPO on hard problems both inputs to the
share work against the hard task: its gradients are smaller, and rarer because most of its groups are all wrong.

Within the first 64 rounds, that cut was enough to stall training progress: an equally small step, with no puzzles,
stalled in the same way. The cut did not fade as the easy puzzles were learned, because nearly solved puzzles still
produce mixed groups on most steps, and it persisted after round 64, when the puzzles had reached 95–96% success.
Separate states removed the cut in every seed and, averaged over five seeds, restored training progress in rounds
33–48.

The net direction and indirect effect was too small to measure: separate states matched hard math alone on average, but
the interval allows a moderate cost or gain, and the update parts lean slightly against each other in every
separate-state run, for a reason not established (Section 4.7).

The size of the cut does not fully set the pace of training, as the related-math run and the late catch-up show.
Learning here is carried by a few problems that take off at unpredictable times, so single-seed comparisons mislead.

### 5.2 Practical implications for multi-task GRPO

1. **Check scale as well as direction.** Cosine diagnostics see only direction. Each task's step, compared with its size
   when trained alone, reveals the scale effect.
2. **Use separate second moments per task or reward source.** Tested: this restores the hard-math step in every seed and,
   in rounds 33–48, training progress on average, at the cost of one extra pair of Adam moments (13.8 GB in 32-bit
   precision for this model). It is a full repair only when the net direction and indirect effects are small.
3. **Measure the direction effect directly.** Before each step, compute the gradient of a held-back hard-math group,
   take its products with the puzzle part and the hard-math part of that step's update, and compare their sums
   (Appendix B.4).
4. **Clip each task's gradient separately.** Tested only as part of separate states. The global clip does not cause the
   cut, and removing it makes the cut stronger.
5. **Do not rely on a shorter second-moment memory** (one seed: no benefit while the companion keeps sending gradients).
6. **Equalizing gradient sizes, or averaging the loss over all tokens, may help** (predicted only).

### 5.3 Limitations

- **Scope.** One model, one optimizer setting (apart from one short-memory run), two puzzle companions. Separate states
  also clip per task, which these runs cannot separate from the state.
- **Seeds and length.** Five seeds for the core comparison, three of them in the pre-registered tests; one or two seeds
  elsewhere. The pre-registered analysis has no pooled tests; the one pooled interval (Section 4.7) is exploratory. Runs
  lasted 48–64 rounds; two seeds per core setup were extended to 128.
- **Strict validity checks.** They were stricter than the natural variation in how many steps carry a hard-math
  gradient, which made the seed-2 matched-step run invalid and failed the repair's validity check in two seeds. The
  repair also failed its puzzle condition in two seeds, by 7–8 points, which is a real shortfall. We keep the verdicts.
- **Indirect direction measurements.** Hard math's true reward gradient is not observable, and the logged cosines are not
  the product that sets the direction effect.
- **Optimization, not generalization.** Our claims concern how fast the training objective improves. Whether the
  slowdown costs held-out ability is beyond what this design can resolve. The 8,192-token cap also penalizes the setups
  that learn.
- **Floor effect.** The stalled runs stay near the base model, so the sufficiency test shows that the cut produces a
  stall, not that nothing else contributes.
- **Exploratory analyses.** The related-math observation, the law's offset, the direction checks, the pooled interval,
  the dose response, the seed-4 account, the late catch-up and the rescue model were chosen after seeing the data.

### 5.4 Open questions

1. **Is the slowdown reversible?** A rescue whose hard-math state starts from hard-math gradients only, or from a suitably rescaled
   copy of the second moment (Appendix B.6), would test it.
2. **When does a step cut slow training?** The related-math run, the dose response and the late catch-up disagree.
3. **How large is the direction effect, and why do the updates lean against each other?** Section 5.2's measurement
   would tell.
4. **Why is the step larger than the law predicts with easy puzzles?** Per-weight shares would test Section 4.3's
   account.
5. **How much of the repair comes from the separate clip?** A run with separate states and one global clip would tell.
6. **Does the coupling affect generalization?** About nine seeds per setup would detect a 2-point held-out gap.

## 6. Related work

This study touches four lines of work: adaptive optimizers in multi-task learning; gradient imbalance and interference
in multi-task RL of language models; the slowing of hard problems by easy ones; and how GRPO averages its loss. 

### 6.1 A shared adaptive optimizer in supervised multi-task learning

**AdaTask** (Yang et al., AAAI 2023) identifies the same mechanism in supervised multi-task learning. When tasks share
parameters and an adaptive optimizer such as AdaGrad, RMSProp or Adam, they also share its accumulated squared
gradients. A task with larger accumulated squared gradients "would dominate both the overall accumulative gradients and
the learning rate", so another task trained jointly receives a much smaller learning rate than alone and "may be
optimized much slower". The fix keeps a separate accumulator per task for every shared parameter; for Adam it also keeps
a separate first moment per task and sums the per-task updates. The evidence comes from a synthetic two-task
regression, depth estimation and segmentation on CityScapes, and two recommendation datasets, with three seeds each. On
CityScapes, for example, the dominated depth task's absolute error fell from 0.0152 to 0.0128.

Our separate-state setup is AdaTask's Adam variant with a per-task gradient clip; the fix is theirs. AdaTask gives no
quantitative law for how much a task's step shrinks and has no reinforcement-learning or language-model experiments. We
add the measurement of the mechanism in GRPO on a language model, a square-root law tested block by block, a causal test
showing that the step cut alone reproduces the stall, and an analysis of when the fix is complete.

### 6.2 Gradient imbalance and interference in multi-task RL post-training

**Imbalanced gradients** (Wu et al.) measures how gradient sizes differ between tasks in multi-task GRPO. With Qwen2.5-3B,
Qwen2.5-7B and Llama-3.2-3B trained on math, code, Countdown, FinQA and arithmetic tasks, sampled uniformly, the average
squared gradient norm differs between tasks by up to 33 times. These differences "cannot be attributed to differences in
learning gains", and sampling tasks in proportion to gradient size does not help on average. Across tasks, gradient size shows no meaningful relation
with prompt or answer length. The authors read the imbalance in plain-gradient terms: a task with larger gradients
is "effectively trained as if its learning rate were 5.7× higher". Adam's state is not discussed.

Under a shared Adam state, our law gives the converse reading: the large-gradient task does not mainly gain a larger
learning rate; it shrinks the other tasks' steps. A task with 33 times smaller squared gradients, arriving as often,
would keep about √(1/34) ≈ 0.17 of its step. Their finding on length also weakens our length explanation of why
hard-math gradients are small.

**SFT conflicts, RL coexists** (Zhu et al.) compares task interference under supervised fine-tuning and under RL. With
GRPO on DeepSeek-R1-Distill-Qwen-1.5B and math, science, logic and code tasks, the average cosine between task gradients
is about 10⁻⁵ under RL, against 10⁻¹ to 1 under supervised fine-tuning. The authors prove that interference between two
tasks under RL is bounded by the product of their within-group reward variances ("interference in RL is
variance-limited") and conclude that RL tasks largely coexist where supervised tasks conflict. Their remedy for the
remaining interference trains tasks separately and merges the weight changes.

Our raw cosines are about a thousand times larger than theirs but still far from conflict. Their interference measure
uses raw gradients, while under Adam the relevant product weighs each weight by Adam's divisor (Section 4.7). And our
tasks couple strongly through the shared second moment, which a cosine cannot see. Training tasks separately and merging
also separates their optimizer states, a confound the paper does not discuss.

**Multi-Task GRPO** (Ramesh et al.) reports that joint GRPO "often leads to imbalanced outcomes, with some tasks
dominating optimization while others stagnate". The authors attribute this to unequal rates of zero-gradient prompts: the
task that produces informative gradients more often "will contribute disproportionately to parameter updates". Their
method reweights tasks toward the worst-performing one and samples so that the intended task ratio holds after
zero-gradient groups are filtered out. With Qwen-2.5-3B on Countdown, Zebra and ARC puzzles, they report worst-task
accuracy 16% above GRPO and 6% above DAPO (a GRPO variant, Section 6.4) in a nine-task setting.

Their explanation is one of the two inputs to our hard-math share: how often a task's gradients arrive. Our mechanism adds
gradient size and acts even with equal loss weights. It also bears on reweighting: multiplying a task's loss by *z*
multiplies its squared gradients by *z*². While hard math's share is small, its step therefore grows roughly in
proportion to *z*; the gain stops once hard math holds most of *v*, and it shrinks the companion's step. We did not test
this.

### 6.3 Easy problems that slow hard ones

**Ray interference** (Schaul et al., 2019) explains learning plateaus in deep RL by two ingredients acting together:
components of the objective that interfere negatively, and performance coupled to learning progress, as in on-policy
learning, where "improvement in one component forces learning to stall or regress for the other components". The
evidence is analytical, from small contextual bandits; plateaus in deep RL are proposed as a hypothesis. Interference
there is a negative cosine between raw gradients, and the optimizer plays no role. Our mechanism needs no negative
cosine, but the two can combine: a stalled task produces fewer mixed groups, so fewer gradients, which lowers its share
further.

**POPE** (Qu et al., 2026) studies the same phenomenon within one domain. On Qwen3-4B-Instruct with GRPO, adding easy
problems to hard ones lowers pass@1 on the hard set from 13.55% to 8.22%, and pass@16 (success in at least one of 16
attempts) from 32.89% to 23.81%. The authors attribute this to ray interference: "optimization focuses on
already-solvable problems in a way that actively inhibits progress on harder ones". Their fix guides exploration on hard
problems with prefixes of reference solutions. The paper does not discuss the optimizer or per-task gradient sizes, so
whether part of its effect is a shared-state step cut is unknown. Its easy problems are math, like our related-math
companion, where the cut was milder and did not slow learning.

### 6.4 Loss aggregation and gradient size

GRPO averages token terms within each answer, so every answer carries the same total weight and each token of a long
answer counts less. **Dr. GRPO** (Liu et al.) points out that this length normalization favors short correct answers and
penalizes long wrong answers less, which can encourage long wrong answers; it removes the normalization. **DAPO** (Yu et
al.) averages over all tokens of a group, so longer answers carry more weight; in its ablation this token-level loss adds
about one point on AIME 2024. **λ-GRPO** (Wang et al.) shows that the three methods differ only in how they weight an
answer by its length, and makes that weighting learnable; on Qwen2.5 models of 1.5, 3 and 7 billion parameters it reports average
accuracy gains over GRPO of +1.9%, +1.0% and +1.7% on math benchmarks. None discusses per-task gradient size or the optimizer's state.
They matter here because aggregation may set the gradient-size ratio between tasks, and so the hard-math share: under
token-level averaging, long hard-math answers would carry more weight and, by the law, take a larger step. We did not
test this.

### 6.5 Classic multi-task balancing methods

**PopArt** (Hessel et al.) observes that in multi-task deep RL the update size scales with each task's scale of returns
("both updates depend linearly on the scale of returns"), so games with large rewards dominate. It normalizes each task's
value targets so that every task contributes updates of similar size, and reports state-of-the-art performance with a
single agent on all 57 Atari games: the value-function counterpart of equalizing
gradient sizes, which removed the cut in our simulation. **PCGrad** (Yu et al.) projects one task's gradient away from
another's only when they conflict: "when gradients do not conflict, we do not change the gradients". It reports "substantial gains in efficiency and performance" on multi-task supervised and RL problems, but for nearly
perpendicular gradients, as here, it does nothing. PCGrad acts on the direction effect and separate states on the scale
effect, so they are complements, not alternatives. **GradNorm** (Chen et al.) tunes loss weights during training so that
all tasks' gradient norms move toward a common target; it matches or surpasses exhaustive grid search over loss weights with a single hyperparameter, trains with Adam and
reports insensitivity to the optimizer.
Balancing gradient norms would also balance the Adam share, so GradNorm should act on our mechanism indirectly. We did
not test this.

### 6.6 What is and is not new

The mechanism and its fix are AdaTask's; gradient-size imbalance, zero-gradient groups, easy problems slowing hard ones
and nearly perpendicular RL gradients are documented in the papers above. We did not find in them: an
attribution of a slowdown in RL post-training of language models to Adam's shared second moment; a quantitative law for
the step cut; a test of separate states in that setting; a causal test that a step cut alone reproduces the slowdown; or
the separation of direction and scale effects, with an analysis of when separate states fully repair the slowdown. We read
nine papers and three classic methods, in part and without a systematic search, so a paper we did not read could contain
any of these.

## 7. Conclusion

When hard math and easy word puzzles share one Adam state under GRPO, the puzzles' larger and more frequent gradients
fill the optimizer's divisor, and the hard-math step shrinks to about the square root of hard math's share. For the first 64 rounds, that cut alone was enough to stall hard-math
training progress. A separate Adam state per task gave the full step back in every seed and, averaged over five seeds,
restored training progress in rounds 33–48; one seed lagged, and the pre-registered test is undecided because two of its
conditions failed. Hard puzzles cut more weakly. Separate states remove only the scale effect,
so they repair the slowdown fully only when the net direction and indirect effects are near zero; here the outcome is
consistent with that but allows a moderate cost. The cut alone does not fix the pace of training: after round 64 the
shared-state run caught up, fully in one seed and partly in the other, with its step still cut. On unseen problems the
slowdown was not clearly measurable. Whether the slowdown is reversible, when a
step cut stalls training, and how large the direction effect is remain open. 

## References

- Chen, Z. et al. GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks.
  arXiv:1711.02257.
- Hessel, M. et al. Multi-task Deep Reinforcement Learning with PopArt. arXiv:1809.04474.
- Liu, Z. et al. Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO). arXiv:2503.20783.
- Qu, Y., Setlur, A., Smith, V., Salakhutdinov, R. and Kumar, A. POPE: Learning to Reason on Hard Problems via
  Privileged On-Policy Exploration. arXiv:2601.18779, 2026.
- Ramesh, S. et al. Multi-Task GRPO: Reliable LLM Reasoning Across Tasks. arXiv:2602.05547.
- Schaul, T., Borsa, D., Modayil, J. and Pascanu, R. Ray Interference: a Source of Plateaus in Deep Reinforcement
  Learning. arXiv:1904.11455, 2019.
- Wang et al. λ-GRPO: Unifying the GRPO Frameworks with Learnable Token Preferences. arXiv:2510.06870.
- Wu et al. Imbalanced Gradients in RL Post-Training of Multi-Task LLMs. arXiv:2510.19178.
- Yang, E. et al. AdaTask: A Task-Aware Adaptive Learning Rate Approach to Multi-Task Learning. AAAI 2023.
  arXiv:2211.15055.
- Yu, Q. et al. DAPO: An Open-Source LLM Reinforcement Learning System at Scale. arXiv:2503.14476.
- Yu, T. et al. Gradient Surgery for Multi-Task Learning (PCGrad). arXiv:2001.06782.
- Zhu et al. SFT Conflicts, RL Coexists: A Theoretical and Empirical Analysis of Multi-Task Learning Paradigms for LLMs.
  arXiv:2608.03573.

---

## Appendix A. Extension to 128 rounds, and a rescue experiment

The extension had three aims: to see whether the training-set slowdown grows after round 64; to test whether the
slowdown can be reversed; and to test, on a larger held-out set, whether the slowdown and the repair show on unseen
problems (the only aim with a numeric rule written in advance). We continued seeds 2 and 3 of the three
core setups from round 64 to round 128. Each continuation
resumed exactly from the round-64 checkpoint, including Adam's state; a check at the first new round of every
continuation confirmed this. We also ran a *rescue*: the shared-state run, switched to separate Adam states at round
64. Finally, we evaluated all runs on 301 held-out problems at rounds 64, 96 and 128.

In this appendix the hard-math step is measured as *movement per gradient* (Section 3.3), relative to hard math alone.
The block ratio equals this measure multiplied by the run's relative number of gradient-carrying steps. Hard math's share
of *v* is given as the *memory-weighted share*: each step's squared gradient weighted by how much of it the second
moment still holds, which is the share Adam actually holds at that time.

### A.1 Summary

- **The cut itself held to round 128.** The step stayed at about 0.4–0.5 of its size alone, because the puzzles kept 85%
  or more of *v*.
- **Why the rescue failed.** The rescue split the states at round 64, but each new state was copied from the shared one.
  So the hard-math state began with a *v* full of puzzle gradients. With a memory of about 1,000 steps, that *v* takes
  far longer than the remaining 256 steps to fall to hard math's own level. This explanation is likely. A model of the copied *v*
  matches part of the measured step (Appendix B.6), but no run tested it directly.
- **The mechanism is not the whole story of training speed.** The shared-state run caught up on the training problems
  after round 64, fully in seed 2 and partly in seed 3, while its step stayed cut. A smaller step slows learning, but
  other factors set the pace too.
- **No effect on unseen problems.** At rounds 64, 96 and 128, no held-out difference between the setups was found. With
  two seeds, this design could only find a gap of about 3.7 points or more.
- **Late held-out scores partly measure answer length.** At round 128, up to 40% of one run's held-out answers were cut
  at the token limit, and a cut answer counts as wrong.

### A.2 Training problems after round 64

The question whether the training-set slowdown grows after round 64 was set before the runs, but without a numeric rule,
so we report the answer as a description. It did not grow; it shrank (Figure A.1). The gap between hard math alone and
the shared state, averaged over two blocks, fell from +10.8 points in rounds 49–64 to −3.8 points in rounds 113–128 in
seed 2, and from +14.8 to +9.8 points in seed 3. In seed 2 the shared-state run overtook hard math alone after round 88;
in seed 3 the gap fell by about a third. The lead of separate states over the shared state disappeared in seed 2 (+14.4
to −0.5 points) but not in seed 3 (+10.0 to +11.8).

**Table A.1. Hard-math training success (%), first and last block of the extension.**

| Setup | Rounds 57–64, seed 2 | Rounds 57–64, seed 3 | Rounds 121–128, seed 2 | Rounds 121–128, seed 3 |
|---|---|---|---|---|
| Hard math alone | 15.0 | 26.0 | 18.4 | 31.4 |
| Shared state | 5.7 | 7.8 | 24.6 | 24.2 |
| Separate states | 17.0 | 17.8 | 26.0 | 33.4 |

<img src="figures/appx-f-train-gap.png" alt="Figure A.1" width="100%">

*Figure A.1. The training-set slowdown falls below zero in seed 2 after round 88 and shrinks in seed 3 after round 96.
Each line is hard math alone minus the shared state, per block. The dotted line marks round 64.*

Throughout, the shared state kept the hard-math step cut (Figure A.2). Over rounds 65–128, its movement per gradient
averaged 0.41 of hard math alone in seed 2 (range over blocks 0.33–0.50) and 0.47 in seed 3 (0.38–0.58). Separate states
stayed near full size: 1.03 and 1.15 on average. The cut stayed below 0.6 in every block, yet the run caught up in seed 2
and gained in seed 3.

<img src="figures/appx-f-step.png" alt="Figure A.2" width="100%">

*Figure A.2. The shared state keeps the hard-math step cut through round 128, while separate states keep it near full
size. The "hard-math step" on the vertical axis is the movement per gradient, relative to hard math alone, per block;
the solid horizontal line marks full size. The first block includes Adam's first step and is inflated by it (Section
3.3), for example to 0.79 for the shared state in seed 3.*

### A.3 Why the slowdown shrinks (exploratory)

The cause is not known, but the logs show what changed between the first and the last block of the extension (Table
A.2).

**Table A.2. What changed from rounds 57–64 to rounds 121–128 (block means). Each cell gives seed 2, then seed 3.**

| Quantity | Rounds 57–64 | Rounds 121–128 |
|---|---|---|
| Easy-puzzle training success, shared state (%) | 94.7, 89.6 | 95.3, 96.1 |
| Hard-math share of *v* (memory-weighted), shared state | 0.052, 0.069 | 0.142, 0.147 |
| Movement per gradient, shared state relative to hard math alone | 0.39, 0.36 | 0.50, 0.56 |
| Optimizer steps per round with a hard-math gradient (of 4), shared state | 2.00, 2.12 | 2.50, 3.00 |
| Optimizer steps per round with a hard-math gradient (of 4), hard math alone | 2.38, 2.75 | 2.25, 2.25 |
| Block ratio, shared state relative to hard math alone | 0.33, 0.28 | 0.56, 0.74 |

The easy puzzles kept their hold on the second moment. Their success stayed at about 90 to 96%, and their update per
round did not fall in seed 2 and fell by about a quarter in seed 3. Hard math's share of *v* stayed below 15%, so the
step stayed cut. In the shared-state run, three things rose together with its hard-math success. More of its optimizer
steps carried a hard-math gradient. Hard math's share of *v* nearly tripled in seed 2 and about doubled in seed 3. Its
movement per gradient rose from about 0.4 to 0.50–0.56. Together, its own summed hard-math update per round grew by a
factor of 1.4 in seed 2 and 1.8 in seed 3.

At the same time, hard math alone slowed down. Its summed update per round fell to 0.83 of its earlier value in seed 2
and to 0.69 in seed 3. On a log scale, this fall accounts for about a third of the rise in the block ratio. Its success
also levelled off: in seed 2 it stayed between 13 and 20% after round 49, and in seed 3 it levelled off near 31 to 34%
after round 97, which may be a ceiling.

These changes happened together, and the logs cannot show which caused which. More success does not by itself bring
more gradient-carrying steps: in hard math alone, success rose while such steps became less frequent. Because learning
is carried by a few problems that take off at random times (Appendix F), two seeds cannot separate a general effect from
these runs' histories.

### A.4 The rescue

**Question.** Can a shared-state run recover if it switches to separate Adam states? The rescue took the shared-state
run at round 64 and continued it to round 128 with separate states. The question was whether it would then learn as
fast as hard math alone had learned from the same level of success.

**Design fault.** Both new states started as copies of the shared Adam state. So the hard-math state inherited the easy
puzzles' large second moment, and the switch did not restore the step (Figure A.3). In seed 2 the rescue's movement per
gradient stayed at 0.44–0.53 of hard math alone throughout. In seed 3 it was 0.49–0.69 until round 104 and then rose to
0.78–0.92.

<img src="figures/appx-g-rescue-step.png" alt="Figure A.3" width="100%">

*Figure A.3. The rescue's step stays below full size in both seeds; in seed 2 it stays near one half, just above the
shared state. Movement per gradient, relative to hard math alone, per block. The dashed line at 0.7 is the smallest step
that counts as restored; the dotted line marks the switch at round 64.*

**Why the step stayed small.** Both states take an optimizer step every time, with a zero gradient when their task has
none, so the copied second moment decays on all 256 optimizer steps of rounds 65–128; 77% of it (0.999²⁵⁶) still remains
at round 128. The copy also kept Adam's step counter, so the bias correction continued: at round 128, the steps before
the switch still carry 44% of the weight in Adam's bias-corrected average, and those steps were dominated by puzzle
gradients. Appendix B.6 turns this into a prediction of the step, 0.37 rising to 0.49 in seed 2 and 0.43 rising to 0.56
in seed 3. It matches seed 2 from round 81 on, but underpredicts the first two blocks after the switch in both seeds
(by 0.13–0.27) and most of seed 3's blocks, including its rise to 0.78–0.92 after round 104. Both new states also
copied the shared momentum, puzzle part included, which may inflate the first blocks; larger hard-math gradients as
success rose may explain seed 3's rise. The data cannot separate these causes.

**Decision rule.** The rule, written before the rescue ran, compared the rescue's gain in success over 64 rounds with two
references: the gain of hard math alone over 64 rounds, starting from the round where it first reached the rescue's
starting level, and the gain of the shared state continued from round 64. It applied only if the switch restored the
step: the rescue's movement per gradient over rounds 73–128 had to reach at least 0.7 of that of hard math alone over the
matching 56 rounds. If it did, the rescue would count as a *pure step-size effect* if its gain came within 4 points of
the gain of hard math alone or above it; as *low success being its own obstacle* if its gain was lower than that and at
most 4 points above the shared state's; and as *partial recovery* otherwise.

**Table A.3. The rescue against its references.**

| Quantity | Seed 2 | Seed 3 |
|---|---|---|
| Starting success, rounds 57–64 (%) | 5.66 | 7.81 |
| Round at which hard math alone reached that level | 29.8 | 24.5 |
| Gain over 64 rounds: rescue (points) | +14.06 | +13.09 |
| Gain over 64 rounds: hard math alone, from the same level (points) | +9.96 | +21.20 |
| Gain over 64 rounds: shared state continued (points) | +18.95 | +16.41 |
| Rescue minus shared state, mean over rounds 65–128 (points) | −0.81 | −0.66 |
| Rescue's movement per gradient relative to hard math alone, matched rounds | 0.47 | 0.61 |

Both step values are below 0.7, so the rule does not judge the gains. Measured against hard math alone over the
rescue's own rounds instead, seed 3's ratio is 0.68; the conclusion is the same. On the training problems, the rescue
stayed level with the shared state on average, within 1 point, but ended 3 to 5 points below it. In seed 2 it gained
more than hard math alone from the same level, but with the step not restored this says nothing about reversibility.

In the first block after the switch (rounds 65–72), the rescue showed no sudden change. Its hard-math success was 10.6%
and 9.2%, against 8.0% and 11.1% for the shared state: about 2 points apart, one seed each way. The standard error of a
difference between two blocks is about 1.4 points, so this check cannot show a small change. In that block the rescue's
movement per gradient was 1.04 times the shared state's in seed 2 and 1.82 times in seed 3.

On unseen problems at round 128, the rescue did not differ measurably from any setup. It scored 1.20 points below the
shared state on average (general interval −3.80 to +1.39), 0.21 above hard math alone and 0.96 below separate states;
every general interval includes zero. It truncated 16.2% of its held-out answers in seed 2 and 1.6% in seed 3.

Whether the slowdown is reversible is therefore still open.

### A.5 The larger held-out set

**The set and the rule.** The held-out set has 301 problems from Omni-MATH, the source of the training problems. Before
training, the base model solved each of them in 1 to 8 of 128 attempts. The set includes the original 32 held-out
problems. It excludes the training problems and any problem whose wording largely repeats a training problem or a
MATH-500 problem. The base model scored 2.34% on the original 32 and 2.28% on the new problems, so the larger set is
neither easier nor harder. A hand check of 20 graded answers found no grading error. Each problem gets 8 attempts per
evaluation.

The rule was written before any run on this set. The *general interval* combines the spread over problems, from 10,000
resamples, with a spread between seeds fixed in advance at 1.75 points from the five seeds of Section 4. A gap counts as
**found** if its mean is at least 1.5 points, its general interval excludes zero, and both seeds are positive. It counts
as **evidence against** if the whole general interval is below zero. Otherwise the design cannot tell the gap from zero.
With two seeds, the smallest gap found with 80% probability is about 3.7 points. A check with a larger seed spread of 3
points gave the same verdicts everywhere.

**Table A.4. Held-out pass@1 (%). Each cell gives seed 2, then seed 3. The base model scores 2.28%.**

| Setup | Round 64 | Round 96 | Round 128 |
|---|---|---|---|
| Hard math alone | 4.19, 5.36 | 4.69, 5.07 | 3.49, 7.35 |
| Shared state | 3.03, 3.95 | 7.35, 5.07 | 8.14, 5.52 |
| Separate states | 4.57, 5.69 | 4.11, 6.19 | 4.73, 8.43 |
| Rescue | — | — | 7.35, 3.90 |

**Table A.5. The slowdown and the repair on held-out problems (pass@1 points): seed 2, seed 3, mean and general 95%
interval.**

| Comparison | Round 64 | Round 96 | Round 128 |
|---|---|---|---|
| Slowdown: hard math alone minus shared state | +1.16, +1.41; mean +1.29 (−1.29 to +3.86) | −2.66, +0.00; mean −1.33 (−3.95 to +1.29) | −4.65, +1.83; mean −1.41 (−4.08 to +1.26) |
| Repair: separate states minus shared state | +1.54, +1.74; mean +1.64 (−0.94 to +4.22) | −3.24, +1.12; mean −1.06 (−3.68 to +1.56) | −3.41, +2.91; mean −0.25 (−2.95 to +2.45) |

Every general interval includes zero, so no gap was found at any round. Separate states and hard math alone never
differed either: their mean difference was +0.35, +0.27 and +1.16 points at the three rounds, and even the intervals
over problems alone (the *same-runs intervals*, which hold the seeds fixed) included zero.

At round 64, both seeds point the way Section 4 expected. Hard math alone led the shared state by 1.3 points and
separate states led it by 1.6 points. The same-runs intervals of both comparisons exclude zero (+0.42 to +2.14 and +0.75
to +2.53), so these particular runs do differ, by 1 to 2 points. That is a statement about these runs only.

After round 64 the seeds disagree (Figure A.4). In seed 2 the shared state scored highest at both later rounds; in seed 3
it scored lowest at round 128. The same-runs intervals of the slowdown lie below zero at both later rounds (−2.29 to
−0.35 and −2.49 to −0.31), as does that of the repair at round 96 (−2.04 to −0.06). So these particular runs favor the
shared state, driven by seed 2. The seed-2 lead is broad: at round 128, 97 problems favor the shared state and 35 favor
hard math alone, and without the 10 problems that favor the shared state most, its lead is still 3.2 points. Truncation
does not explain it. The seed-2 shared-state run truncated more of its answers (23.7% against 12.0%), and counting only
answers within 4,096 tokens it still scored 5.4% against 2.7%. Part of the lead reflects a weak seed-2 run of hard math
alone, whose held-out score fell from 4.69% to 3.49% between rounds 96 and 128.

Held-out answers also grow longer with training, most of all with separate states. Across the six core runs, the share
of held-out answers cut at 8,192 tokens was 0.4–15.6% at round 64, 1.4–27.6% at round 96 and 6.4–40.2% at round 128. A
truncated answer counts as wrong, so late held-out pass@1 understates what the models could solve with a longer limit.
This analysis was not planned in advance.

<img src="figures/appx-f-heldout-slowdown.png" alt="Figure A.4" width="100%">

*Figure A.4. On unseen problems, the slowdown turns negative in seed 2 after round 64, and every general interval
includes zero. Grey square: seed 2; grey triangle: seed 3; black dot and bar: mean of the two seeds with its general 95%
interval.*

## Appendix B. Derivations

This appendix proves the claims that the main text states with brief sketches. Operations on vectors are per weight
unless a dot product is written, and *i* indexes weights. *J* is hard math's expected reward on the training problems,
which training raises; the logged gradients *g* are gradients of the loss, so an update of about $-g$ raises *J*.

### B.1 Notation, and why the update split is exact

At optimizer step *t*, let $g^H_t$ and $g^P_t$ be the hard-math and puzzle loss gradients (zero for a task with no
gradient on that step), and $c_t$ the gradient-clip coefficient. With a shared state, Adam without weight decay computes

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)\,c_t\,(g^H_t + g^P_t), \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2)\,c_t^2\,(g^H_t + g^P_t)^2,$$

$$\Delta\theta_t = -\eta\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}, \qquad \hat m_t = \frac{m_t}{1-\beta_1^t}, \quad \hat v_t = \frac{v_t}{1-\beta_2^t}.$$

The momentum is linear in the gradient, so $m_t = m^H_t + m^P_t$, where $m^H_t = \beta_1 m^H_{t-1} + (1-\beta_1)c_t
g^H_t$ and $m^P_t$ is defined in the same way. Therefore

$$\Delta\theta_t = u^H_t + u^P_t, \qquad u^H_t = -\eta\,\frac{\hat m^H_t}{\sqrt{\hat v_t}+\epsilon}, \quad u^P_t = -\eta\,\frac{\hat m^P_t}{\sqrt{\hat v_t}+\epsilon}.$$

This split is exact. In the runs, we keep $m^P$ as a separate running sum and obtain $u^H$ as the rest of the applied
update. With separate states, each task has its own $m$ and $v$, each gradient is clipped on its own, both states step
on every step (with a zero gradient when their task has none), and the applied update is the sum of the two states'
updates.

### B.2 The cross term in the second moment

Expanding the square,

$$v_t = v^H_t + v^P_t + x_t, \qquad v^H_t = (1-\beta_2)\sum_{k\le t}\beta_2^{t-k}c_k^2 (g^H_k)^2, \qquad x_t = 2(1-\beta_2)\sum_{k\le t}\beta_2^{t-k}c_k^2\, g^H_k g^P_k,$$

with $v^P_t$ defined like $v^H_t$. Summed over weights, with $\cos_k$ the cosine of the two gradients at step *k*,

$$\sum_i x_{t,i} = 2(1-\beta_2)\sum_{k\le t}\beta_2^{t-k}c_k^2\,\lVert g^H_k\rVert\,\lVert g^P_k\rVert\cos_k .$$

By the Cauchy–Schwarz inequality over steps, with *s* here the hard-math share of $\sum_i(v^H+v^P)$,

$$\Big|\sum_i x_{t,i}\Big| \;\le\; 2\sqrt{s(1-s)}\;\max_k|\cos_k| \cdot \sum_i \big(v^H_{t,i} + v^P_{t,i}\big).$$

So the aggregate cross term is bounded by the largest cosine magnitude, and further by $2\sqrt{s(1-s)} \approx 0.4$ when
the share is about 4%; when the signed cosine varies around zero, the sum is much smaller than this bound. In the
shared-state runs it was −0.06% to +0.09% of the total (Appendix C). The bound concerns the sum over weights. The law
needs the cross term to be small in each weight; there it averages over the steps of *v*'s memory when its sign varies.
We did not check this weight by weight.

### B.3 The square-root law

**Uniform share.** Assume ε is negligible and $x \approx 0$, and let hard math hold the same fraction *s* of the second
moment in every weight: $v^H_i = s\,v_i$. Then

$$u^H_i \;=\; -\eta\,\frac{\hat m^H_i}{\sqrt{\hat v^H_i/s}} \;=\; \sqrt{s}\,\Big(-\eta\,\frac{\hat m^H_i}{\sqrt{\hat v^H_i}}\Big).$$

The bracket is the update that a state holding only the hard-math gradients would apply. If those gradients have the
same statistics as in the run alone, it matches hard math's step alone, and $\lVert u^H_{\text{shared}}\rVert \approx
\sqrt{s}\,\lVert u^H_{\text{alone}}\rVert$. ∎ One hidden assumption is worth stating. In the shared state the hard-math
gradients are scaled by the global clip $c_t$, which varies from step to step (about 0.34 on steps that carry both
gradients). Adam is invariant to a constant scale but not to a varying one. For updates dominated by noise the bracket
still matches the update alone in root mean square; for the signal part it carries a factor
$\mathbb E[c]/\sqrt{\mathbb E[c^2]} \le 1$.

**Share that varies over weights.** Let $s_i = v^H_i/(v^H_i+v^P_i)$ be the local share and $r_i = \eta^2(\hat
m^H_i)^2/\hat v^H_i$ the squared own-state step in weight *i*. Then

$$\frac{\lVert u^H_{\text{shared}}\rVert^2}{\lVert u^H_{\text{own}}\rVert^2} = \frac{\sum_i s_i\, r_i}{\sum_i r_i} =: \bar s_r ,$$

so the step ratio is $\sqrt{\bar s_r}$: the square root of the local share averaged with weights $r_i$. The measured
global share is a different average:

$$s = \frac{\sum_i v^H_i}{\sum_i (v^H_i + v^P_i)} = \frac{\sum_i s_i V_i}{\sum_i V_i}, \qquad V_i = v^H_i + v^P_i .$$

The weights $r_i$ do not depend on the scale of the gradients in weight *i* (apart from ε): multiplying a weight's
gradients by a constant leaves $\hat m^2/\hat v$ unchanged. The weights $V_i$ do, and they are largest where the
puzzles' gradients are large, which tends to be where $s_i$ is small. If $r_i$ is unrelated to $s_i$ and $V_i$, then,
with means and covariance taken over weights,

$$s \approx \bar s_r + \frac{\operatorname{Cov}(s_i, V_i)}{\overline{V_i}} .$$

So $s < \bar s_r$ whenever the local share is lowest where the second moment is largest, for example when
$v^H_i \propto (v^P_i)^\alpha$ with $0 \le \alpha < 1$. This is a sufficient condition, not a necessity. Under it, the law
with the global share understates the step. With easy puzzles the measured step was 1.27–1.60 times the prediction,
which corresponds to an effective share 1.6 to 2.6 times the global one. Because the prediction changes by only 1–6%
when computed layer by layer, such variation would have to lie within layers. We did not measure per-weight shares.

**Size and frequency.** Let hard math have a gradient on a fraction $f_H$ of steps, with mean squared norm $G_H^2$
(after clipping) when it does, and let $f_P$ and $G_P^2$ be the same for the puzzles. Over many steps,
$\sum_i v^H \propto f_H G_H^2$ and $\sum_i v^P \propto f_P G_P^2$ with the same factor, so

$$s \approx \frac{f_H G_H^2}{f_H G_H^2 + f_P G_P^2}.$$

With the medians of Section 4.2 and no clipping ($f_H \approx 0.38$, $G_H \approx 0.46$, $f_P \approx 0.83$,
$G_P \approx 2.9$), this gives $s \approx 0.080/7.06 \approx 1.1\%$. Clipping changes the share mainly in one way. On a
step that carries both gradients, the global clip scales both by the same factor and leaves their ratio unchanged. On a
step that carries only a puzzle gradient, the clip cuts its squared norm from about 8.4 to 1. If the two tasks'
gradients arrive independently, the share in this example rises to about 2.5%. (The clip also reweights joint steps
against steps with only a hard-math gradient, which changes the example by less than 0.1 percentage point.) This is why
removing the clip strengthens the cut (Section 4.8). The measured share was below 1% in the first rounds and about 4% by
round 48.

**Bias correction and memory.** The bias correction divides $v^H$ and $v^P$ by the same factor $1-\beta_2^t$, so it
leaves the share unchanged. Within the first 256 steps, the weights $\beta_2^{t-s}$ lie between $0.999^{256} \approx
0.77$ and 1, so *v* is close to an equally weighted average of all past squared gradients. The share accumulated from
the first step is therefore close to the memory-weighted share in the 64-round experiments.

### B.4 Hard-math progress, the direction effect, and when separate states match hard math alone

**The decomposition.** A Taylor expansion over one optimizer step gives

$$J(\theta_{t+1}) - J(\theta_t) = \nabla J(\theta_t)\cdot u^H_t + \nabla J(\theta_t)\cdot u^P_t + R_t, \qquad R_t = \tfrac12\,\Delta\theta_t^{\top}\,\nabla^2 J(\xi_t)\,\Delta\theta_t ,$$

for some $\xi_t$ between $\theta_t$ and $\theta_{t+1}$. Summed over a run, this holds exactly along the path the weights
actually take:

$$J(\theta_T) - J(\theta_0) = \underbrace{\sum_t \nabla J(\theta_t)\cdot u^H_t}_{\text{own progress}} + \underbrace{\sum_t \nabla J(\theta_t)\cdot u^P_t}_{\text{direction effect}} + \sum_t R_t .$$

**Separate states and hard math alone.** In both setups, $u^H_t$ is the same function of the history of hard-math
gradients $g^H_1,\dots,g^H_t$: the hard-math state receives those gradients, clipped on their own, with zeros on steps
without one, exactly as hard math alone does (we checked this in the trainer's code). The two setups therefore differ
only through the puzzle steps. To second order,

$$J_{\text{sep}} - J_{\text{alone}} \approx \sum_t \nabla J\cdot u^P_t \;+\; \Delta_{\text{path}} \;+\; \sum_t\Big(u^{H\top}_t \nabla^2 J\, u^P_t + \tfrac12\, u^{P\top}_t \nabla^2 J\, u^P_t\Big),$$

where $\Delta_{\text{path}}$ collects the change in hard math's own progress because the puzzles moved the weights,
which changes the sampled answers and the gradients. The main text calls the last two parts *indirect effects*. Two
conclusions follow.

- Separate states restore hard math's own step whatever the direction effect is. Because the puzzles hold most of *v*
  (85% or more in our runs), $u^P$ is nearly the same with shared and separate states. To first order and along the same
  path, separate states therefore beat the shared state by about $(1-r)\sum_t \nabla J\cdot u^H_t$, where *r* is the
  measured step ratio and $u^H$ the separate-state hard-math part, even if the tasks conflict somewhat.
- Separate states match hard math alone only if the whole right-hand side is about zero. The terms can cancel, so a
  match does not show that each is zero. The curvature term $\tfrac12 u^{P\top}\nabla^2 J u^P$ is not zero even when
  $\mathbb E[\nabla J\cdot u^P] = 0$: where *J* curves downward along the puzzle steps, as near a maximum, random puzzle
  steps lower *J* on average; where it curves upward, they raise it. With noisy updates
  this term can matter, because first-order terms are scaled down by how little of each update points along $\nabla J$,
  while $R_t$ grows with the squared size of the update.

**Under Adam, perpendicular gradients can still interfere.** The direction effect is
$\nabla J\cdot u^P \approx -\eta\,\nabla J^{\top} D^{-1} \hat m^P$, where *D* is the diagonal matrix of
$\sqrt{\hat v}+\epsilon$ (the shared state's, or the puzzle state's with separate states). It pairs a raw gradient with a rescaled one. Two
gradients that are perpendicular in the ordinary sense need not be perpendicular in this product. For example, with
$\nabla J_H = (1, 1)$, $\nabla J_P = (1, -1)$ and $D^{-1} = \operatorname{diag}(1, 10)$, the ordinary product is 0 but
$\nabla J_H^\top D^{-1}\nabla J_P = -9$. Small raw cosines therefore do not prove a small direction effect, and the
logged rescaled cosine, which uses $(D_H D_P)^{-1}$ (that is, $D^{-2}$ with a shared state), is not this product either.

**Why single-step cosines are weak evidence.** Write each gradient as its expected value plus sampling noise, $g = \mu
+ n$, and let $\rho = \lVert\mu\rVert/\lVert g\rVert$ be the fraction of its norm that is signal. When the two tasks'
noise is independent and $\rho$ is small,

$$\cos(g^H, g^P) \approx \rho_H\,\rho_P\,\cos(\mu^H, \mu^P) + \text{zero-mean noise}.$$

The single-step cosine therefore understates the cosine between the expected gradients by the factor $\rho_H\rho_P$.
Averaging the signed cosine over many steps removes the noise term but keeps this factor. Momentum also averages: with
β1 = 0.9 and a gradient on every step, its variance equals that of an average of $(1+\beta_1)/(1-\beta_1) = 19$
independent gradients. With sparse arrivals the number is about $19f$: about 7 for hard math and 16 for the puzzles.

**The negative update cosine.** In the separate-state runs, the update-part cosines are negative in all seven runs. The
logged same-step rescaled cosines cannot locate this lean: they use the second moment before the step and weigh the
weights differently from the update, and they are mostly positive but rarely significant. The lean may come from
products of gradients at different steps, which the momentum pairs, or from a real conflict along $\nabla J$. One
mechanism of the first kind is curvature. Suppose recent puzzle steps have moved the weights by $\delta$. The hard-math
loss gradient then changes by about $H_H\delta$, where $H_H$ is the curvature of the hard-math loss. If
$\delta^\top D_H^{-1} H_H \delta > 0$, the next hard-math update has a component along $-\delta$, and the two updates
lean against each other. If also $\delta^\top H_H\delta > 0$, the puzzle step first lowers *J* by about
$\tfrac12\delta^\top H_H\delta$, so this is a second-order cost, not an absence of interference. Neither explanation was
tested. Its size cannot be read from the
cosine: if each update is $a\,\hat\jmath + n$ with $\hat\jmath$ the unit vector along $\nabla J$, the ratio of the
direction effect to own progress is about $\mathbb E\cos(u^H, u^P)\,(\lVert u^P\rVert/\lVert u^H\rVert)/\rho_H'^2$,
with $\rho_H' = \cos(u^H, \nabla J)$, which is unknown.

**A direct measurement.** Let $\tilde g^H_t$ be the gradient, at the weights before step *t*, of a hard-math group not
used in any update up to *t* (one extra backward pass per step). Then $\sum_t \tilde g^H_t\cdot u^P_t$ and
$\sum_t \tilde g^H_t\cdot u^H_t$ estimate, up to sign and a positive scale, the first-order direction effect and own
progress for the GRPO objective, and their ratio compares the two. This pairs the raw gradient with the rescaled update,
as the direction effect does. Using the next step's gradient instead adds a second-order bias. We did not log this.

### B.5 Empty steps, momentum and the per-gradient ratio

Alone, hard math has a gradient on a fraction *f* of optimizer steps, and Adam steps every time, with a zero gradient on
the empty steps. Zeros enter the second moment, so $v \approx f\,G^2$ instead of $G^2$, and the momentum keeps moving
the weights on empty steps, decaying by β1 per step. Skipping empty steps keeps the zeros out of *v*, which enlarges the
divisor by $1/\sqrt f$, but the momentum no longer decays between gradients, so it is larger when the next gradient
arrives. On gradient-carrying steps the two effects roughly offset, and on the empty steps the run that skips does not
move at all. This explains why the per-gradient ratio stayed near 1 while the summed update and the movement per
gradient fell: the momentum boost of hypothesis 6.

Along the expected gradient, the account gives a cleaner prediction. Each gradient is eventually applied with total
momentum weight one in both setups, because the weights $(1-\beta_1)\beta_1^k$ sum to one. Movement along the expected
gradient therefore scales with $1/\sqrt v$, and skipping gives $\sqrt f \approx 0.63$ of the movement for *f* = 0.4.

A toy calculation checks both points (script `skip_toy.py`): independent noisy gradients with mean 0.1 and unit noise in
20,000 weights, a gradient on 40% of 192 steps, and the study's Adam settings. Over three seeds, skipping gives a
per-gradient ratio of 1.01–1.04, a summed update of 0.44–0.46, a distance from the start of 0.62–0.64 and movement along
the mean direction of 0.60–0.62. The real run measured 0.95, 0.52 and 0.70 for the first three. The per-gradient ratio
depends on the signal-to-noise ratio: about 1.0 for pure noise and 1.4 for a gradient that is all signal (0.98–1.01 and
1.36–1.44 over three seeds, at 192 steps; with 1,000 steps the pure-noise value falls to about 0.9). The toy therefore
approximately reproduces the measured step sizes. It also predicts that skipping should slow learning about as much as
halving the learning rate (0.63 against 0.5 of the movement along the expected gradient). The real skipping run learned
nearly as well as hard math alone (8.5% against 9.7%, one seed), while the halved learning rate stalled. This account
does not explain that difference.

### B.6 The rescue's copied second moment

At the switch, both new states were copies of the shared state, including Adam's step counter (256), so the bias
correction continued from there. Let *s* be the memory-weighted hard-math share of the shared second moment in rounds
57–64 (0.052 in seed 2 and 0.069 in seed 3). In the shared state, hard-math gradients were scaled by the global clip;
let κ be the ratio of their squared size as clipped there to their squared size when clipped on their own, weighted by
the second moment's memory. From the logs, κ = 0.42 in seed 2 and 0.41 in seed 3. The copied bias-corrected second
moment is then about $\kappa\,\bar v_H/s$, where $\bar v_H$ is the level that hard math's own gradients sustain. After
*n* further steps,

$$\hat v(n) = \frac{\beta_2^{\,n}\,(1-\beta_2^{256})\,\kappa\,\bar v_H/s + (1-\beta_2^{\,n})\,\bar v_H}{1-\beta_2^{\,256+n}},$$

and the step relative to a state holding hard-math gradients only is

$$\text{ratio}(n) = \sqrt{\bar v_H/\hat v(n)} = \Big[\frac{1-\beta_2^{\,256+n}}{\beta_2^{\,n}(1-\beta_2^{256})\,\kappa/s + 1-\beta_2^{\,n}}\Big]^{1/2}.$$

At round 128 (*n* = 256), the steps before the switch carry $\beta_2^{256}(1-\beta_2^{256})/(1-\beta_2^{512}) \approx
0.44$ of the weight in the bias-corrected average, although 77% of the copied raw second moment remains. Because those
steps were dominated by puzzle gradients, they still dominate the divisor. With the measured κ, the model predicts a step
of 0.37 at round 72 and 0.49 at round 128 in seed 2, and 0.43 and 0.56 in seed 3 (script `rescue_model.py`). Measured
per block, the rescue's movement per gradient was 0.51, 0.51, 0.46, 0.47, 0.44, 0.47, 0.49 and 0.53 in seed 2, and
0.69, 0.61, 0.49, 0.58, 0.63, 0.92, 0.78 and 0.86 in seed 3, against model values of 0.36 to 0.49 and 0.42 to 0.56. The
model matches seed 2 from round 81 on but underpredicts the first two blocks in both seeds, by 0.13–0.27, and most of
seed 3's blocks. Both new states also copied the shared momentum, puzzle part included, which may inflate the first
blocks; larger hard-math gradients as success rose may explain seed 3's late rise. A rescue whose hard-math state starts
from the copied second moment scaled by $s/\kappa$, or from hard-math gradients alone, would avoid the inherited
divisor.

## Appendix C. Direction measurements per run

The study has 17 joint runs. The one-task-per-step run has no raw or rescaled cosine, because no step carries both
gradients; its update cosine is +0.12 ± 0.09 (95 steps, 54% negative). The table covers the other 16. All values except the cross term exclude the first optimizer step, which has no Adam state yet; the cross
term is summed from the first step. The signed cosine is averaged over all steps with a value, and its standard error is
computed from 8-round block means, because steps within a block are correlated. The raw and rescaled cosines use only
steps on which both tasks had a gradient. The rescaled cosine divides each gradient by $\sqrt{\hat v}+\epsilon$ of the
second moment before the step: the shared one, or each task's own with separate states. The update cosine uses every
step on which both parts of the update were non-zero. The cross term is the sum of 2 · *g*_hard · *g*_puzzle after
clipping, as a fraction of all squared gradient entering Adam; it enters *v* only in shared-state runs. Two random
directions in 1.72 billion dimensions have a cosine of about $1/\sqrt d \approx 2.4\times10^{-5}$ in root mean square,
and a median magnitude of about 1.6×10⁻⁵.

**Table C.1. Cosines between the two tasks, per run.** Signed means are ± one standard error; "neg." is the fraction of
steps with a negative update cosine.

| Run | Raw: median magnitude | Raw: signed mean | Rescaled: median magnitude | Rescaled: signed mean (×10⁻⁴) | Update parts: signed mean (neg.) | Cross term in *v* |
|---|---|---|---|---|---|---|
| Shared, seed 2 | 0.019 | +0.0072 ± 0.0037 | 5.0×10⁻⁵ | +2.0 ± 0.5 | +0.0116 ± 0.0135 (0.73) | +0.09% |
| Shared, seed 3 | 0.016 | −0.0016 ± 0.0029 | 7.4×10⁻⁵ | −0.9 ± 0.3 | −0.0071 ± 0.0047 (0.88) | −0.04% |
| Shared, seed 4 | 0.018 | −0.0005 ± 0.0032 | 7.7×10⁻⁵ | −0.8 ± 1.1 | −0.0048 ± 0.0027 (0.74) | −0.06% |
| Shared, seed 5 | 0.020 | +0.0035 ± 0.0056 | 3.5×10⁻⁵ | +1.2 ± 0.8 | −0.0087 ± 0.0054 (0.90) | +0.05% |
| Shared, seed 6 | 0.016 | −0.0001 ± 0.0055 | 3.1×10⁻⁵ | +0.3 ± 0.5 | −0.0105 ± 0.0079 (0.92) | −0.03% |
| Separate, seed 2 | 0.021 | +0.0048 ± 0.0025 | 4.5×10⁻⁴ | +5.1 ± 2.0 | −0.0040 ± 0.0010 (0.80) | — |
| Separate, seed 3 | 0.018 | −0.0015 ± 0.0022 | 1.5×10⁻⁴ | +0.4 ± 0.8 | −0.0022 ± 0.0010 (0.68) | — |
| Separate, seed 4 | 0.019 | −0.0002 ± 0.0034 | 1.8×10⁻⁴ | −0.1 ± 2.3 | −0.0043 ± 0.0004 (0.87) | — |
| Separate, seed 5 | 0.012 | +0.0034 ± 0.0041 | 1.9×10⁻⁴ | +2.3 ± 1.7 | −0.0022 ± 0.0004 (0.73) | — |
| Separate, seed 6 | 0.022 | +0.0067 ± 0.0063 | 1.6×10⁻⁴ | +0.8 ± 2.0 | −0.0027 ± 0.0007 (0.70) | — |
| Shared, hard puzzles, seed 2 | 0.018 | +0.0015 ± 0.0026 | 4.1×10⁻⁵ | +0.1 ± 0.5 | −0.0120 ± 0.0066 (0.93) | +0.04% |
| Shared, hard puzzles, seed 3 | 0.015 | −0.0003 ± 0.0052 | 3.1×10⁻⁵ | −0.1 ± 0.1 | +0.0185 ± 0.0230 (0.88) | +0.02% |
| Separate, hard puzzles, seed 2 | 0.017 | −0.0019 ± 0.0023 | 1.1×10⁻⁴ | +0.5 ± 1.1 | −0.0024 ± 0.0005 (0.71) | — |
| Separate, hard puzzles, seed 3 | 0.020 | +0.0012 ± 0.0015 | 7.1×10⁻⁵ | +1.8 ± 0.9 | −0.0021 ± 0.0006 (0.68) | — |
| Shared, short memory, seed 2 | 0.016 | +0.0028 ± 0.0024 | 2.5×10⁻⁵ | +0.2 ± 0.2 | +0.0075 ± 0.0188 (0.97) | −0.01% |
| Shared, no clipping, seed 2 (12 rounds) | 0.015 | −0.0033 ± 0.0078 | 3.2×10⁻⁶ | +1.4 ± 1.1 | +0.1319 ± 0.1050 (0.85) | −0.05% |

**Reading the rescaled cosines.** Their median magnitude is 47 to 670 times smaller than the raw one per run, and 4,800
times smaller without clipping, where it falls even below the random level. They do not behave like random directions.
The ratio of their 90th percentile to their median is 5–15 (3.7 without clipping), against 1.8–3.5 (1.4) for the raw
cosines and about 2.4 for random directions. Their signed mean is more than two standard errors from zero in four runs
(shared seeds 2 and 3, separate seed 2, separate hard puzzles seed 3), more than the one or two that chance would give
with standard errors from 6–8 block means. A likely cause is that
dividing by the second moment from before the step has no upper bound where the current gradient is large relative to
its history, as in rows of rarely used tokens. Such weights are largely task-specific, so the two rescaled vectors
have mostly separate supports. The rescaled cosines are also larger with separate states than with a shared state,
because each gradient is divided by a different second moment. Checking these explanations would need the cosine with
the second moment after the step, or without the embedding rows.

**Reading the update cosines.** With a shared state, the update cosines are negative on 73–97% of steps, an even larger
fraction than with separate states, but their means are noisy and include a few large positive values, probably from
gradient spikes. One possible contributor is a cancellation like the first-step artifact: where the current step
dominates a weight's second moment, the split can give the two parts large, opposite values. This is untested, so we
base the main text on the separate-state values.

**Movement along a hard-math direction.** We also logged a fixed hard-math direction, $d_H$: the gradient that raises the
log-likelihood of the stored correct solutions to the 32 training problems, recomputed every 8 rounds. Hard math's own
updates move the weights strongly against $d_H$ (they lower that likelihood, as Section 3.3 notes). Summed over the run,
the hard-math part of the separate-state updates moved the weights along $d_H$ by −0.05 to −0.36 (in units of $d_H$'s
dot product), and the puzzle part by −0.011 to +0.017: at most 12% of the hard-math part, with a negative ratio in four
runs and a positive one in three. With a shared state, the hard-math part is cut, and the puzzle part is comparable to it or larger in most runs, mostly
in the same direction as hard math's own movement.
The cosines of the loss gradients with $d_H$ average about +0.010 for hard math (positive in 14 of 16 runs) and +0.002
for the puzzles (positive in 12 of 16, and none clearly non-zero with separate states): hard math's gradient lowers that
likelihood, and the puzzles' gradient barely touches it. Under Adam, the sign of a gradient does not fix the sign of
the update: the puzzle update raised the likelihood in four of the seven separate-state runs. Because hard math's learning also lowers it, this direction
measures shared drift in answer style as much as progress, and it separates neither help nor conflict.

**Puzzle training alone.** The two puzzle-only runs (seed 2) evaluated hard math only on the 32 held-out problems at
round 48, with 8 attempts per problem. Hard-math pass@1 was 3.5% after easy puzzles and 5.1% after hard puzzles, against
2.3% for the base model and 4.7% for hard math alone in the same seed; with 256 attempts each, these values carry about one
point of sampling error. Hard-math answers grew from 2,060 tokens (base model) to 2,370 after easy puzzles
and 3,210 after hard puzzles. Puzzle training did not lower hard-math held-out success, but it changed how the model
answers hard-math problems. This is weak evidence on the direction effect: one seed, held-out success rather than
training reward, and the total effect from the base model rather than along the joint run's path.

The scripts `reports/build/cosine_check.py` (Table C.1 and the movement along $d_H$) and `reports/build/rescue_model.py`
(Appendix B.6) compute these values from the per-step records.

## Appendix D. Details of the law's fit

**The three misses.** The three blocks outside a factor of two are where the prediction is smallest. Two are the first
blocks of the shared state in seeds 4 and 6, where the measured step is 2.46 and 2.47 times the prediction. The third is
rounds 9–12 of the short run without clipping (2.03 times). Excluding the first four optimizer steps instead of only the
first brings the two first blocks within a factor of two; we made that choice after seeing the data.

**Blocks and companions.** The 90 shared-state blocks come from easy puzzles (the five core seeds, the short-memory,
no-clipping and one-task-per-step runs, and the earlier study's run), hard puzzles (two seeds) and related math (the
earlier study). Blocks have 8 rounds, except the last block of each 12-round run, which has 4. Measured block ratios
were 0.11–0.51 with easy puzzles, 0.21–0.47 with hard puzzles and 0.39–0.57 with related math.

**Fit within runs.** Within a run, the step and the prediction correlate across blocks at 0.58–0.98 in nine of ten runs.
Part of this comes only from both rising during training: correlating the changes from block to block gives −0.19 to
0.91. The tenfold spread of predictions between runs is the stronger test.

**A short memory calls for a recent share.** Our share weighs all past optimizer steps about equally, which is accurate
for β2 = 0.999 (Appendix B.3) but not for β2 = 0.95, whose second moment remembers only about 20 steps. For that run the
memory-weighted share should fit better, and it does, slightly: the measured step exceeds the law by 9–55% with it,
against 14–72% with the standard share.

**Adam's first step.** Table G.5 shows how the first step inflates the first block's ratio, for example from 0.19 to
0.79 for the shared state in seed 3.

## Appendix E. Held-out results of the 64-round experiments

**Two kinds of interval.** Held-out comparisons use two 95% intervals. The *same-runs interval* resamples problems and
holds the seeds fixed; it asks whether these particular runs differ on these problems. The *general interval* also
accounts for the spread between seeds; it asks whether other training runs of the same setups would show the gap.

**The rule.** A separate rule, written before the final re-evaluation, classified each held-out difference in one of
three ways: a **gain** (a mean of at least 1.5 points, a same-runs interval that excludes zero, and at least four of five
seeds positive); **no measurable difference** (a same-runs interval that includes zero); and **unresolved** (anything
else). The pre-registered hypotheses were defined on step size and training success, so held-out results neither
confirm nor refute the mechanism.

**Results.** At the final weights, both training-set gaps had same-runs intervals of about +5 to +15 points. On the
held-out problems:

- **The slowdown** (hard math alone minus shared state) averaged +1.3 points and was positive in two of five seeds. Its
  same-runs interval excludes zero (+0.6 to +2.1), but its general interval does not (−0.3 to +3.1). The rule calls
  this **unresolved**.
- **The repair** (separate states minus shared state) averaged +0.7 points; its same-runs interval is −0.02 to +1.50
  and its general interval −1.0 to +2.6. The rule calls this **no measurable difference**. With no clear held-out
  deficit, this is neither a repair nor a failure to repair.

The routine evaluations every 8 rounds tell the same story: all setups stay within a few points of the base model. The
hard-puzzle runs show the same pattern. Separate states led the shared state by 8.6 points on the training problems
(same-runs interval +4.0 to +14.1) and by 0.3 points on held-out problems (−0.9 to +1.7). On held-out easy puzzles at
round 48, separate states were within 5 points of easy puzzles alone or above them in all three pre-registered seeds
(−0.4, +5.1 and +7.0 points).

<img src="figures/paper/fig22_final_weights.png" alt="Figure E.1" width="85%">

*Figure E.1. Large gaps on the training problems almost vanish on held-out problems. Final weights of the core setups,
re-evaluated (seeds 2–6). Left: the 32 training problems, 32 attempts each. Right: the 32 held-out problems, 64 attempts
each. Faint points: seeds; large points: means with same-runs 95% intervals.*

**Power.** With 32 problems, 64 attempts each and five seeds, the smallest difference this design detects with 80% power
is about 1.1 points for the same runs, and 2.5–3.4 points in general. Effects as large as the training-set gaps, about
10 points, would have been obvious. Effects of 1–2 points, the size observed, cannot be told apart from zero. Most of
the uncertainty comes from problems and seeds, not from the number of attempts.

**Table E.1. Final weights re-evaluated: pass@1 (%), and held-out differences (points).** The differences are computed
before rounding, so they can differ by 0.1 from differences of the rounded values.

| Seed (final round) | Held-out: alone | Held-out: shared | Held-out: separate | Training: alone | Training: shared | Training: separate | Held-out slowdown | Held-out repair |
|---|---|---|---|---|---|---|---|---|
| 2 (64) | 3.5 | 3.7 | 4.4 | 14.8 | 8.7 | 21.6 | −0.2 | +0.7 |
| 3 (64) | 4.7 | 4.7 | 4.9 | 25.9 | 10.4 | 19.1 | −0.0 | +0.1 |
| 4 (64) | 9.1 | 5.7 | 3.7 | 21.9 | 12.4 | 10.1 | +3.4 | −2.0 |
| 5 (48) | 6.9 | 3.5 | 7.1 | 15.3 | 6.2 | 22.0 | +3.5 | +3.7 |
| 6 (48) | 3.0 | 3.1 | 4.2 | 12.6 | 4.5 | 17.5 | −0.1 | +1.1 |

With hard puzzles at round 48, held-out pass@1 was 4.1% (shared) and 5.7% (separate) in seed 2, and 7.0% and 6.1% in
seed 3; on the training problems it was 5.8% and 13.8% in seed 2, and 10.8% and 20.1% in seed 3.

## Appendix F. Why seed 4 lagged

In seed 4, separate states restored the step but recovered only a third of the gap. Using the logs alone, we asked
whether something specific to separate states held hard math back. The answer appears to be chance plus one
identifiable event. This analysis is exploratory.

Learning in every run is carried by a few problems that "take off" at unpredictable times. The three most-learned
problems supply 40–47% of the correct answers of hard math alone in the test window. Which problems take off differs
between setups of the same seed (Figure F.1). In seed 4, before it fell behind, the separate-state run had as large a
per-gradient step as hard math alone and as many mixed hard-math groups per round (2.00 against 1.69 in rounds 17–32).

<img src="figures/paper/fig15_per_problem.png" alt="Figure F.1" width="85%">

*Figure F.1. Learning is carried by a few problems that take off, and which problems take off differs between setups of
the same seed. Correct answers out of 16 at each visit, for the six problems learned most in seed 3, under hard math
alone, separate states and a shared state.*

Then the problem that the separate-state run was beginning to learn produced a gradient spike in round 29 (Figure F.2).
One token of a wrong answer reached an importance ratio of 457; as Section 3.1 explains, the ratio clip does not cap
such tokens. The gradient norm before clipping reached 26.4. The gradient clip, which in this setup acts on the
hard-math gradient alone, then scaled that group's gradient down 26-fold. A second spike followed in round 47 (norm
28.3). At every later visit, the problem stayed at 0 or 1 correct answers out of 16, down from 5, while hard math alone
went on to solve it 15 of 16 times. The logs do not show exactly how the spike caused the regression.

<img src="figures/paper/fig16_seed4.png" alt="Figure F.2" width="85%">

*Figure F.2. In seed 4, a gradient spike precedes the collapse of the problem the separate-state run was learning. Left:
correct answers out of 16 on that problem under three setups; dotted lines mark the two spikes. Right: the
separate-state run's hard-math gradient norm before clipping, one point per optimizer step (log scale).*

Such spikes come from the loss, not from separate states. Of the 11 spikes in the whole study with a gradient norm above
5 before clipping, 8 came from this one problem, in several setups. Hard math alone in seed 2 also regressed on it after
a spike, from 10 of 16 correct answers at round 41 to 1 and then 0.

This event explains 16 of the 51 correct answers by which the separate-state run trailed hard math alone in the test
window. Removing the problem from all setups raises seed 4's recovery only from 0.33 to 0.44; removing each seed's three
most-learned problems raises it to 0.61. The account rests on one event and on a rule chosen after seeing the data.
Whether a loss that also bounds the importance ratio of wrong-answer tokens would prevent such spikes is untested.

## Appendix G. Verdicts and per-seed results

**Table G.1. Summary of the pre-registered verdicts.**

| Hypothesis | Verdict | Main evidence |
|---|---|---|
| Square-root law | supported in the pre-registered seeds 2 and 4 and the added seed 5; undecided in seeds 3 and 6 (first-step artifact) | block ratio 0.13–0.38; within 2× of the law in 87 of 90 blocks |
| Sufficiency | supported in seed 3; seed 2 consistent but invalid | matched-step runs within 1.2 points of the shared state |
| Repair | undecided in both windows (validity check and puzzle condition fail) | step restored in all seeds; success 13.1% (separate) vs 11.9% (alone) vs 4.6% (shared) over five seeds |
| Memory | undecided (puzzle success never passed 85% within 48 rounds) | β2 = 0.95 gives the same cut |
| Hard companion | undecided (seed 2: first-block ratio and noise floor; seed 3: puzzle condition) | per-gradient ratio about 0.3; slowdown of 3.9 and 5.8 points |
| Momentum boost | supported on step size | half the summed update, similar learning |
| Neither clipping nor shared steps | supported | block ratio 0.11–0.22 without clipping; 0.20–0.37 with one task per step |

**Table G.2. Core comparison: hard-math training success (%) per seed.** Recovery is (separate − shared) / (alone −
shared). The last two columns count only answers that were not truncated.

| Seed | Rounds | Hard math alone | Shared state | Separate states | Recovery | Alone, untruncated | Separate, untruncated |
|---|---|---|---|---|---|---|---|
| 2 | 33–48 | 9.7 | 3.6 | 16.9 | 2.19 | 10.6 | 19.9 |
| 3 | 33–48 | 14.5 | 5.9 | 14.6 | 1.02 | 14.5 | 16.0 |
| 4 | 33–48 | 12.6 | 5.2 | 7.6 | 0.33 | 12.9 | 7.8 |
| 5 | 33–48 | 12.1 | 4.4 | 14.6 | 1.33 | 15.4 | 17.6 |
| 6 | 33–48 | 10.6 | 3.8 | 11.5 | 1.13 | 11.2 | 12.1 |
| mean | 33–48 | 11.9 | 4.6 | 13.1 | — | — | — |
| 2 | 49–64 | 15.0 | 4.2 | 18.6 | 1.32 | — | — |
| 3 | 49–64 | 22.7 | 7.8 | 17.8 | 0.67 | — | — |
| 4 | 49–64 | 19.1 | 10.0 | 8.5 | −0.16 | — | — |

**Table G.3. Hard-math training success in the test window and per-gradient ratio, single-task and mechanism runs.**

| Run | Seed | Success (%) | Per-gradient ratio |
|---|---|---|---|
| Hard math alone | 2 | 9.7 | 1 |
| Matched step, first run and rerun | 2 | 2.7 and 2.4 | 0.23 and 0.24 |
| Matched step | 3 | 5.3 | 0.34 |
| Halved learning rate | 2 | 3.8 | 0.50 |
| Doubled learning rate | 2 | 8.1 | 2.09 |
| Skip empty steps | 2 | 8.5 | 0.95 |
| Short memory: hard math alone | 2 | 12.2 | — |
| Short memory: shared state | 2 | 6.3 | 0.25 |
| Hard-puzzle companion: alone / shared / separate | 2 | 9.7 / 5.8 / 9.5 | — / 0.36 / 0.95 |
| Hard-puzzle companion: alone / shared / separate | 3 | 14.5 / 8.7 / 12.5 | — / 0.29 / 1.00 |

**Table G.4. Per-gradient ratio with easy puzzles, rounds 1–48, per seed.**

| Setup | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Seed 6 |
|---|---|---|---|---|---|
| Shared state | 0.24 | 0.26 | 0.25 | 0.26 | 0.21 |
| Separate states | 1.03 | 0.86 | 1.04 | 1.07 | 0.93 |

**Table G.5. How Adam's first step inflates the block ratio of the first block.**

| Run | With the first step | Without it |
|---|---|---|
| Shared state, seed 3 | 0.79 | 0.19 |
| Shared state, seed 4 | 0.44 | 0.13 |
| Shared state, seed 6 | 1.13 | 0.27 |
| Earlier study, related math | 1.80 | 0.40 |

## Appendix H. Reproducibility

All figures and tables are built from the logged per-round and per-step records by the scripts in `reports/build/`:
`paper_figs.py` and `appx_figs.py` for the figures, `appx_f_recovery.py` for Table A.2, `cosine_check.py` for Appendix C,
`skip_toy.py` for the toy calculation of Appendix B.5 and `rescue_model.py` for Appendix B.6. An independent audit recomputed the reported numbers from the
raw logs, for the 64-round experiments and for the extension's held-out, training-gap and rescue results, and found
agreement. Table A.2, the direction measurements of Section 4.7 and Appendix C, and the models of Appendices B.5 and B.6 were
added later and were not part of that recomputation; a reviewer checked them against the scripts' output.

Runs used two variants of the same GPU (A100-80GB, PCIe and SXM4), sometimes within one seed's comparison. At identical
weights and seeds, the two variants produced bit-identical samples in 10 of 10 test pairs, so the variant did not change
the computation.
