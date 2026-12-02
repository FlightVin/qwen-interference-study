# One Adam State, Two Tasks: How a Shared Optimizer Slows Hard-Math Learning in GRPO

## Abstract

When a language model is post-trained with reinforcement learning on several tasks at once, one task can learn more
slowly than it would alone, even when the tasks' gradients do not conflict. We test one explanation: the tasks share
Adam's running average of squared gradients, so the task with smaller gradients takes a smaller step. We trained
Qwen3-1.7B with GRPO on hard competition math, alone or mixed with word puzzles, with one shared Adam state or one state
per task, and judged each setup by its training progress. With a shared state, easy puzzles cut the hard-math step to
between an eighth and two fifths of its size alone, close to the square root of hard math's share of the squared
gradient, and hard-math training success stalled in all five seeds. In both seeds tested, hard math trained alone with
an equally small step stalled the same way; as far as this design can show, the cut is enough to cause the stall.
Separate states restored the step in every seed and, averaged over five seeds, restored training progress in rounds
33–48, less clearly later; the pre-registered test of this repair is undecided. Separate states can work only because
the tasks barely interfere in direction: after Adam's per-weight rescaling, their gradients were nearly as unrelated as
random directions. Training to 128 rounds showed that the cut persists, yet the shared-state run caught up, fully in one
seed and partly in the other. On unseen problems, no clear effect was found.

## 1. Introduction

Reinforcement-learning post-training of language models now usually mixes many tasks in one run, such as mathematics,
code and puzzles with checkable answers. Sometimes one task learns more slowly in the mix than it would alone. The usual
explanations are conflicting gradients, unequal sampling of tasks, or interference through the shared data.

An earlier study in this project found a slowdown that gradient conflict cannot explain. It trained Qwen3-1.7B with GRPO
on 32 hard competition-math problems for 128 rounds, in two seeds, alone or with one of two companion tasks: easy word
puzzles or related competition math. The easy puzzles lowered hard-math training success by 9.8 and 4.0 points in the
two seeds over rounds 33–48. Yet the two tasks' gradients were nearly perpendicular, and perpendicular gradients cannot
push each other's task backward through the sum of the updates. Something else coupled the tasks.

This report tests one candidate: the optimizer. For every weight, Adam keeps a running average of squared gradients and
divides each update by its square root. If two tasks share this average, a task with large and frequent gradients fills
it, and the other task's step shrinks. The natural repair is a separate Adam state per task, as AdaTask proposed for
supervised multi-task learning (Section 6.1).

The analysis separates two ways in which training one task can affect another. One acts on *direction*: the other
task's update pushes the weights toward or away from what this task needs. Gradient conflict measures this. The other
acts on *scale*: the other task changes the size of this task's step without turning it. A shared Adam state couples the
tasks through scale. Separate states remove that coupling but leave the first, so they can be a full repair only if the
tasks do not interfere in direction (Sections 2.1 and 4.4).

We judge every setup mainly by its *training progress*, because the mechanism acts on the optimizer and predicts how
fast the training objective improves. Transfer to unseen problems is a separate question about generalization, treated
briefly (Section 3.3).

We ask four questions:

1. **Does a shared Adam state cut the step of the task with smaller gradients, as simple arithmetic predicts?** Yes: to
   0.13–0.38 of its size alone with easy puzzles, within a factor of two of a square-root law in 87 of 90 blocks.
2. **Is the cut alone enough to slow training progress?** Yes, for the first 64 rounds and as far as this design can
   show: hard math alone, with its learning rate cut to the same small step, stalled like the shared-state run.
3. **Do separate states restore training progress, and why can they?** On average over five seeds in rounds 33–48, yes,
   though one seed lagged, the repair was weaker later, and the pre-registered test is undecided. They can work because
   the two tasks barely interfere in direction.
4. **How long does the slowdown last?** It grew to round 64. By round 128 the shared-state run had caught up, fully in
   one seed and partly in the other, although its step stayed cut.

**Key terms.** A *round* samples 4 hard-math problems (and, in joint training, 4 puzzles), draws 16 answers for each,
and then takes 4 optimizer steps. Eight rounds form a *block*. *Training success* is the fraction of correct answers
sampled on the training problems; *training progress* is its rise over rounds. The *hard-math step* is the size of the
weight change caused by hard-math gradients, relative to hard math trained alone. The *hard-math share* is hard math's
share of the squared gradient that Adam stores. The main setups are *hard math alone*, *shared state* (hard math and
puzzles with one Adam state) and *separate states* (one Adam state per task).

## 2. The mechanism

### 2.1 Two ways one task can affect another

Adam updates each weight by

> Δw = −lr · m̂ / (√v̂ + ε),

where *m* is a running mean of the gradient, *v* a running mean of the squared gradient, and the hats mark Adam's bias
correction. With the standard settings, *m* remembers about the last 10 optimizer steps (β1 = 0.9) and *v* about the
last 1,000 (β2 = 0.999). Dividing by √v normalizes the update, so a task with large gradients takes about the same step
as a task with small gradients.

With two tasks, the momentum is linear in the gradient, so *m* = *m*_hard + *m*_puzzle, and each update splits exactly
into a hard-math part *u*_hard and a puzzle part *u*_puzzle (Appendix B.1). To first order, the change in hard math's
expected reward *J* over one optimizer step is

> ΔJ ≈ ∇J · *u*_hard + ∇J · *u*_puzzle.

The first term is hard math's own progress, which grows with the size of the hard-math step. The second is the direct
effect of the puzzle update on hard math: negative when the tasks conflict, positive when one helps the other. This
second term is what *gradient interference* means here, and what cosine-based measures of conflict detect.

The setups differ in these two terms (Appendix B.4). Hard math alone has only the first term, at full size. Separate
states give hard math exactly the update it would compute alone from the same gradients, so the first term is at full
size and the second is present. A shared state keeps the second term and shrinks the first (Section 2.2).

Two consequences follow. A shared state can slow hard math even when the second term is zero, because it acts on the
size of the step, not its direction. And separate states can match hard math alone only if the second term averages to
about zero: if the tasks conflicted, separate states would still leave hard math behind, and a conflict-removal method
such as PCGrad (Section 6.5) would also be needed; if the tasks helped each other, separate states would keep that help. The first-order picture leaves out one indirect effect: puzzle training moves the weights, which
can change the answers hard math samples and so its later gradients.

### 2.2 How a shared second moment cuts the step

The second moment is not a sum, because it squares the combined gradient; in every weight the square contains a cross
term, 2 · *g*_hard · *g*_puzzle. Summed over weights, this term is at most the largest cosine between the two gradients
times the total second moment (Appendix B.2). When the gradients are nearly perpendicular and their cosine varies in
sign, the cross term averages out, *v* ≈ *v*_hard + *v*_puzzle, and hard math's part of the update is divided by
√(*v*_hard + *v*_puzzle) instead of √*v*_hard. This gives a simple law:

> **hard-math step with a shared state ≈ hard-math step alone × √(hard-math share)**

*Proof sketch.* If hard math holds the same fraction *s* of *v* in every weight, then *v* = *v*_hard / *s*, and the
divisor grows by 1/√*s*. Appendix B.3 treats a share that varies over weights.

Two inputs set the share: how large each task's gradients are and how often they arrive. A task with a gradient on a
fraction *f* of steps, of squared norm *G*², contributes about *f* · *G*² (Appendix B.3). We measure the share after
gradient clipping, accumulated from the first step. Our runs last at most 256 steps, well within Adam's 1,000-step
memory, so this is close to the share Adam holds. The law assumes that the two tasks' gradients are
nearly perpendicular; that both spread their squared gradients over the weights in similar proportions, so the share is
similar in every weight; that ε is negligible; and that the hard-math gradients of the joint run and the run alone are of
similar size. The two runs follow different policies, so the last assumption holds only on average, and we test the law
on eight-round blocks.

A worked example shows the scale. Suppose a hard-math gradient of norm 0.5 arrives on one step in three, and a puzzle
gradient of norm 2.5 on every step. Over three steps, hard math adds 0.25 to the squared gradient and the puzzles add
18.75. The share is 0.25 / 19 ≈ 0.013, and its square root is 0.11: the hard-math step falls to about one ninth.

<img src="figures/paper/fig01_mechanism.png" alt="Figure 1" width="85%">

*Figure 1. A shared second moment shrinks the step of the task with smaller gradients (schematic). Left: one shared
state, filled by the puzzles' larger, more frequent gradients. Right: one state per task; each takes its solo step.*

The mechanism needs no gradient conflict, so methods that detect or remove conflict cannot see it. It is lopsided: the
task with the smaller share loses most of its step, while the other barely changes. And if the share is the same in
every weight, the cut shrinks the hard-math step without turning it.

### 2.3 Predictions made before training

Before training any model, we ran the arithmetic on synthetic gradients (4,096 weights, 192 steps, 12 seeds). A "hard"
task had a gradient on 40% of steps; a companion had perpendicular gradients four times larger, on every step until step
64 and on 30% of steps after. With one shared state, the hard task progressed along its true direction at a quarter of
its solo rate (Figure 2). Removing the clip made the cut stronger (0.17); one task per step (0.26) or a shorter memory,
β2 = 0.95 (0.32), barely helped; separate states (1.00) or equal gradient sizes (1.01) restored the solo rate; and
separate states that step only when their task has a gradient recovered less (0.64). The simulation is arithmetic, not
evidence about language models; it fixed these predictions in advance.

<img src="figures/paper/fig02_simulation.png" alt="Figure 2" width="85%">

*Figure 2. In a simulation, a shared state cuts the hard task's progress to a quarter of its solo rate; separate states,
or equal gradient sizes, restore it (12 seeds; error bars are standard deviations).*

### 2.4 First evidence from the earlier study

The earlier study had logged, for one seed over 128 rounds, the split of every update into its hard-math and companion
parts. With easy puzzles, the hard-math step rose from about a fifth to about two fifths of its solo size and tracked
√(share) within a factor of two in all 16 blocks. With related math, the step was cut to about 0.45, as the law
predicts, yet hard math learned at least as well as alone (26.3% against 24.0% training success over rounds 49–128). So
a step cut does not always slow training. Section 2.1 suggests one reason: related math may help hard math directly, so
that a positive second term offsets a smaller first term. This was not tested. The observation, from one seed, is why we
designed a direct causal test (Section 4.5).

## 3. Experimental design

### 3.1 Model, algorithm and tasks

We trained Qwen3-1.7B with GRPO (group relative policy optimization). For each problem, the model samples a *group* of 16
answers, each rewarded 1 if correct and 0 otherwise. An answer's *advantage* is its reward minus the group mean, divided
by the group's standard deviation. A group in which every answer is right, or every answer is wrong, gives no gradient;
only *mixed* groups carry a learning signal. On hard problems, most groups are all wrong.

The loss follows PPO. Each token's term is weighted by its advantage and its *importance ratio*, the token's probability
under the current weights divided by its probability when sampled. A *ratio clip* stops the gradient once this ratio has
moved more than 0.2 from 1 in the direction the update favors. It does not stop a ratio that grows on a token of a wrong
answer, so one such token can produce a very large gradient. The loss averages token terms within each answer and is
divided by a fixed constant, so a group's gradient has the same scale with one task or two.

Each optimizer step trains on one hard-math group and, in joint training, one puzzle group, through separate backward
passes. The optimizer is AdamW (learning rate 2×10⁻⁶, β1 = 0.9, β2 = 0.999, ε = 10⁻⁸, no weight decay) with its state in
32-bit precision. A *gradient clip* rescales the gradient when its norm exceeds 1.0. Answers are capped at 8,192 tokens;
a truncated answer earns no reward. Runs last 48 rounds; the core setups of seeds 2–4 and the learning-rate-cut runs
continue to round 64.

The tasks are: **hard math**, 32 olympiad-level training problems from Omni-MATH that the base model solves 2.3% of the
time, each revisited every 8 rounds, plus 32 held-out problems of the same difficulty; **easy word puzzles** (word
sorting, letter jumbles, spelling words backward), 64 for training and 64 held out, solved 41% of the time; **hard word
puzzles**, built from the same generators at harder settings and kept if the base model solved them 3 to 5 times in 64
attempts (about 6%), 64 for training and 64 held out, with the grader checked by hand on 24 answers per type; and a
**MATH-500 subset** of 100 ordinary problems (76.0% for the base model) that checks that general math is not damaged.

### 3.2 Training setups

Each setup answers one question. Within a seed, every setup sees the same hard-math problems in the same order, with the
same sampling seeds. The first three rows are the *core setups*.

| Setup | What changes | Question | Seeds |
|---|---|---|---|
| Hard math alone | hard math only, one Adam state | the reference | 2–6 |
| Shared state | hard math and easy puzzles, one Adam state | do the puzzles slow hard math and cut its step? | 2–6 |
| Separate states | as above, one Adam state and one gradient clip per task | does removing the shared state repair the slowdown? | 2–6 |
| Learning-rate cut | hard math only; learning rate cut each round to match the shared-state hard-math step | is the step cut alone enough? | 2, 3 |
| Halved or doubled learning rate | hard math only; learning rate × ½ or × 2 | how does learning depend on step size? | 2 |
| Skip empty steps | hard math only; no optimizer step without a hard-math gradient | do Adam's steps between gradients matter? | 2 |
| Short memory | β2 = 0.95, hard math alone and shared state | does a shorter memory lift the cut? | 2 |
| No clipping | shared state without a gradient clip (12 rounds) | is clipping needed for the cut? | 2 |
| One task per step | shared state; each step sees one task (8 steps per round at half the learning rate; 12 rounds) | is sharing a step needed for the cut? | 2 |
| Hard-puzzle companion | shared and separate states, with hard puzzles | does a companion that stays hard cut more? | 2, 3 |
| Puzzles alone | easy or hard puzzles only | the reference for puzzle learning | 2 |

### 3.3 What we measure, and why training progress comes first

**Training progress is the main outcome.** The mechanism acts on the optimizer. It predicts how far each hard-math
gradient moves the weights, and so how fast GRPO improves the quantity it optimizes: the expected reward on the training
problems, which training success estimates directly. Held-out pass@1, the fraction of correct attempts on unseen
problems, answers a different question: whether what the model learned on 32 training problems carries over. It depends
on optimization speed and on generalization, and the mechanism predicts nothing about generalization. With only 32
training problems, each revisited every 8 rounds, a run can fit its training problems much faster without solving more
unseen ones. We therefore judge the mechanism on training progress, as the pre-registered tests did, and treat held-out
results as a secondary check of whether the slowdown costs ability on new problems. Training success is noisy, since
each round samples only 4 problems, so we average over blocks and seeds and re-evaluate the final weights.

**The hard-math step** is the size (L2 norm over all 1.72 billion weights) of the hard-math part of each update. With a
shared state, we keep a separate running momentum of the hard-math gradients and divide it by Adam's √v̂ + ε; the
puzzle part is the rest. With separate states, each task's part is its own state's update. Relative to hard math alone
in the same seed and rounds, we report it in three forms. The **block ratio** sums the step over all 32 optimizer steps
of a block, counting both how far each step moves and how many steps move; the law predicts this quantity. The
**per-gradient ratio** averages the step over steps that carry a hard-math gradient, measuring how far each learning
signal moves the weights. **Movement per gradient** divides the block's summed step by its number of gradient-carrying
steps, crediting each gradient with the momentum-only steps that follow it.

At the first optimizer step, v̂ equals the squared gradient, so every weight moves by ±lr. Where the two tasks' gradients
nearly cancel in a weight, the split gives both parts large, opposite values, which inflates the first block's ratio. We
exclude the first step from all ratios, except in two pre-registered tests that kept it (Sections 4.2 and 4.9).

**Direction.** On every optimizer step we logged three cosines between the tasks: of the raw gradients; of the gradients
after Adam's per-weight rescaling (each divided by √v̂ + ε); and of the hard-math and puzzle parts of the applied update.

**Other measurements.** Each round records success per task, gradient norms before and after clipping, the hard-math
share and answer lengths. Held-out sets are evaluated every 8 rounds with 8 attempts per problem, and the final weights
with 64. The log-likelihood of stored correct solutions falls as the answer style drifts from the base model's, even
while the model learns, so we do not use it as evidence of learning.

### 3.4 Pre-registration and how results are judged

Before the runs, we wrote down seven hypotheses, each with a decisive test on step size and a refutation condition; all
but the last also had a supporting test on training success:

1. **Step law:** with a shared state, the hard-math step equals its solo step times √(hard-math share).
2. **Sufficiency:** the step cut alone produces the slowdown.
3. **Repair:** separate states remove the slowdown.
4. **Memory:** the cut persists after the puzzles are mostly solved, because the second moment has a long memory.
5. **Hard companion:** a companion that is never solved suppresses hard math for the whole run.
6. **Momentum boost:** alone, Adam gives a rarely rewarded task extra movement by stepping on its momentum between
   gradients.
7. **Neither clipping nor shared steps** is needed for the cut.

A hypothesis is *supported* when its test is met, *refuted* when its refutation condition is met, and *undecided*
otherwise. A run is *invalid* for a test when it fails a validity check the test requires. For the step law, also
applied to added seeds, we say *confirmed* in the pre-registered seeds and *supported* in the added ones. *Exploratory*
marks a result from one seed or from an analysis chosen after seeing the data. We report each verdict as the rule gives
it, even where the success numbers agree with our account.

The tests use seeds 2–4 and the *test window*, rounds 33–48. We later added a second window (rounds 49–64), seeds 5 and 6
(analyzed per seed, by a rule written before they ran), the learning-rate dose runs, the held-out re-evaluation and
diagnostics such as the direction checks. Seed-to-seed spread is large: within each
core setup, two seeds differed by up to 9.3 points of hard-math training success in the test window. Some tests compare
a difference against this *noise floor*. Our own claim that the easy-puzzle slowdown is real rests instead on its
consistency across seeds.

## 4. Results

### 4.1 With a shared state, easy puzzles stall hard-math training progress

In the test window, hard-math training success with a shared state was 3.6–5.9% across the five seeds, close to the base
model's 2.3%. Hard math alone reached 9.7–14.5%. The gap was 6.1 to 8.6 points in every seed (Figure 3), and in seeds
2–4, which continued to round 64, it widened to 9.2–14.8 points in rounds 49–64. Within 64 rounds, the slowdown is a
stall, not a short delay; Section 4.10 describes what happens later.

<img src="figures/paper/fig05_core_success.png" alt="Figure 3" width="59%">

*Figure 3. With a shared state, hard math stays near the base model; with separate states, it learns like hard math
alone. Hard-math training success (bold: mean of seeds 2–6; thin: seeds; 8-round moving average). Shaded: the test
window.*

### 4.2 The shared state cuts the hard-math step

With a shared state, the block ratio was 0.13–0.38 in every block of every seed, and the per-gradient ratio about a
quarter (0.21–0.26). With separate states, the per-gradient ratio was 0.86–1.07 in every seed: the step was restored
(Figure 4).

<img src="figures/paper/fig07_hard_step.png" alt="Figure 4" width="59%">

*Figure 4. The shared state cuts the hard-math step; separate states restore it. Size of the hard-math part of the update
per round (bold: mean of seeds 2–6; thin: seeds; 4-round moving average; round 1 omitted).*

The hard-math share explains the size of the cut. Hard math contributed less than 1% of the squared gradient in the
first rounds and about 4% by round 48, so √(share) was about 0.05–0.2. Both inputs work against hard math. Its gradients
are smaller: before clipping, their median norm was 0.44–0.49 against 2.63–3.26 for the puzzles, which lay above the
clipping threshold. And they are rarer: hard math had a gradient on only 36–41% of optimizer steps, the puzzles on
82–84%, because most hard-math groups are all wrong. Why hard-math gradients are smaller is not established. Hard-math
answers are about ten times longer (2,300–3,500 tokens against 210–420), and averaging many token terms that point in
different directions shrinks a gradient; but another study found no such length effect (Section 6.2).

*Verdict on the step law.* The pre-registered test kept Adam's first step and required, in each seed, a block ratio of
at most 0.5 in every block, within a factor of two of √(share) in at least five of six. It was met, and the
hypothesis **confirmed**, in seeds 2 and 4, and met in the added seed 5 (**supported**). In seeds 3 and 6, one block
failed only because of the first-step artifact, so those seeds are **undecided**.

### 4.3 How well the square-root law holds

We tested the law on every run that logged the update split, in this study and the earlier one: 90 shared-state blocks
across three companions and 48 separate-state blocks. The predicted ratio spans a tenfold range, from 0.05 to 0.55, and
the measured ratios follow it (Figure 5): within a factor of two in 87 of the 90 shared-state blocks (85 of 90 with Adam's
first step). All 48 separate-state blocks lay between 0.72 and 1.34, against a prediction of 1.

The law errs in one consistent direction. With easy puzzles, the measured step is about a third larger than predicted
(median ratio 1.27–1.60 per run); with hard puzzles and related math, the prediction is close (1.06–1.15 and 0.94).
Appendix B.3 shows why this direction of error is expected: the step depends on the share averaged over weights in
proportion to how much hard math moves them, while the global share is weighted toward weights where the puzzles'
gradients are largest. If puzzle gradients concentrate in weights that hard math barely uses, the global share
understates hard math's effective share. A layer-by-layer prediction changes by only 1–6%, so such differences would
lie within layers; this is untested. Appendix D covers the three misses and the fit within runs.

<img src="figures/paper/fig21_law.png" alt="Figure 5" width="59%">

*Figure 5. Across a tenfold range, the measured step follows the square-root law, mostly from above. Measured block ratio
against the predicted √(share), first step excluded; separate-state runs at a prediction of 1. Dashed: equality; grey
band: a factor of two.*

### 4.4 The two tasks barely interfere in direction

Section 2 relies twice on direction: the law needs the cross term in *v* to average out, and separate states can match
hard math alone only if the puzzle update has no net direct effect on hard math. We checked direction in all 16 joint
runs (Appendix C gives the values; Appendix B.4 the reasoning).

**Raw gradients.** On steps where both tasks had a gradient, the cosine between the raw gradients had a median magnitude
of 0.012–0.022 per run. Its signed average lay between −0.003 and +0.007, within two standard errors of zero in every
run. The gradients are far from conflict but not unrelated: two random directions in 1.72 billion dimensions have a
typical cosine of about 2×10⁻⁵, some 500 to 900 times smaller.

**After Adam's rescaling.** Adam applies each gradient divided by √v̂, not the raw gradient. After this rescaling, the
median cosine magnitude fell by a factor of 50 to 560 per run: to 2×10⁻⁵–8×10⁻⁵ with a shared state, within a factor of
five of random directions, and to 7×10⁻⁵–5×10⁻⁴ with separate states. Its signed average was of order 10⁻⁴ or smaller.
In the geometry in which Adam moves the weights, the two tasks' gradients are nearly as unrelated as random directions.
A likely reason, which we did not check, is that the raw cosine comes from a few weights where both tasks have large
gradients, and Adam's division shrinks exactly those weights.

**The cross term in *v*.** In the shared-state runs, the cross term summed to −0.06% to +0.09% of all squared gradient
entering Adam: the law's first assumption holds to within a tenth of a percent.

**The update parts.** The cosine between the hard-math and puzzle parts of the applied update showed one small but
consistent effect. In all seven separate-state runs, it averaged −0.002 to −0.004, two to ten standard errors below
zero, with 68–87% of steps negative. These parts contain Adam's momentum, which averages about ten steps and can reveal a
weak lean that single steps hide. (The shared-state values carry the cancellation artifact of Section 3.3.) So the two
tasks' updates lean slightly against each other, but only slightly: the puzzle update's component along the hard-math
update is about 0.3% of its length. Its source is unknown; one untested possibility is a curvature response, in which
each task's next gradient partly undoes the other task's recent weight change (Appendix B.4).

**What this shows.** A noisy single-step gradient in 1.72 billion dimensions is nearly perpendicular to almost any
direction, including its own task's average gradient, so small single-step cosines are weak evidence alone; the signed
averages over many steps are more telling, and they are near zero. Hard math's true reward gradient is not observable,
so a small net direct effect cannot be ruled out, but two outcomes bound it. Separate states, which differ from hard math
alone only through the direct and indirect effects, matched it on average (Section 4.7). And training on either puzzle
type alone did not lower hard-math held-out success at round 48 (3.5% and 5.1%, against 2.3% for the base model; one
seed). Puzzle training is not inert for hard math, though: hard-puzzle training lengthened hard-math answers from about
2,060 to 3,210 tokens. The tasks are nearly independent in what moves the reward, not in all behavior. Against a rough
proxy for hard math's direction, the puzzle gradients even leaned slightly positive (Appendix C).

### 4.5 The step cut alone is enough to stall training progress

A smaller step and slower training occur together in the shared-state runs, but the puzzles might slow hard math in other
ways too, for example through the indirect effect of Section 2.1. To test whether the smaller step is *sufficient*, we
trained hard math alone and cut its learning rate round by round so that its step matched the shared-state run of the
same seed. Each round's multiplier was the shared-state run's hard-math update divided by that of hard math alone,
averaged over five rounds and bounded between 0.05 and 1.5.

The run was *valid* if its step stayed within 15% of the shared-state run's in every block. The hypothesis was then
*supported* if its success fell within the noise floor of the shared-state run's, and *refuted* if it was above or below
by more than the floor in every seed.

In both seeds, the learning-rate cut stalled like the shared-state run, within 1.2 points in all three runs (Figure 6).
In seed 2, rounds 41–64, it also wrote short answers like the shared-state run (2,200–2,500 tokens, against
2,100–2,600) without seeing a puzzle, so the short answers come from the small step.

<img src="figures/paper/fig10_lr_cut.png" alt="Figure 6" width="85%">

*Figure 6. Hard math alone, with its learning rate cut to the shared-state step, stalls like the shared-state run
(left: seed 2, with the rerun; right: seed 3; 8-round moving average).*

Seed 3 was valid, and its cut run averaged 0.6 points below the shared-state run in the test window, so the hypothesis
is **supported**. Seed 2 is formally **invalid**. Its first run fell outside the 15% band in one block (ratio 0.72),
because by chance only 7 of its steps in that block carried a hard-math gradient, against 9 in the shared-state run.
The one allowed rerun corrected the multipliers but overshot in the same block (1.21): it could fix the learning rate,
not how many steps carried a gradient. Both seed-2 runs nonetheless tracked the shared-state run. Since success in all
these runs stays near the base model's level, the test shows that the cut is enough to produce a stall, not that nothing
else contributes.

### 4.6 Training progress depends on the step taken when a gradient arrives

How large a cut stalls learning? In seed 2 (Figure 7), halving the learning rate stalled hard math (3.8% training success
in the test window, against 9.7% at the standard rate and 2.7% for the learning-rate cut). Doubling it gained nothing
(8.1%) and cost 9 points on MATH-500 at round 48 (69.8% against 78.8%).

<img src="figures/paper/fig12_dose_response.png" alt="Figure 7" width="59%">

*Figure 7. Cutting the per-gradient step to a half or less stalls learning; doubling it gains nothing (seed 2). Training
success in the test window against the per-gradient ratio (log scale).*

Alone, Adam steps even when hard math has no gradient: the zero enters *v*, and the momentum keeps moving the weights.
Skipping those steps roughly halved the summed hard-math update over 48 rounds (1.81 against 3.45) and moved the weights
about 30% less far from the base model (0.75 against 1.07). Yet the per-gradient ratio stayed at 0.95, and training
success barely changed (8.5% against 9.7%). In this seed, learning followed the step taken when a gradient arrives, not
the total distance travelled. Appendix B.5 shows why the per-gradient step survives skipping: keeping zeros out of *v*
enlarges the divisor, but the momentum also stops decaying between gradients, and the two effects nearly cancel. A toy
calculation reproduces the measured step sizes but predicts that skipping should slow progress along the true gradient
to about 0.6 of its rate, which the real run did not show; why learning held up is not explained.

This run also tested the momentum-boost hypothesis: skipping empty steps lowered the movement per gradient in all six
blocks, so it is **supported** on step size, although the extra movement did not produce clearly more learning. The
threshold is not sharp: the earlier related-math run had its step cut to about 0.45 without a slowdown, while a halved
learning rate stalled hard math here (the runs differ in seed, length and companion). All results in this section come
from one seed and are exploratory.

### 4.7 Separate states restore the step and, on average, training progress

Separate states restored the hard-math step in every seed. Over five seeds, hard-math training success in the test window
averaged 13.1% with separate states, 11.9% for hard math alone and 4.6% with a shared state (Figure 3), and every
shared-state run was below every run of the other two setups.

We measure the repair by *recovery*, the fraction of the gap between hard math alone and the shared state that separate
states closed (1 means matching hard math alone). Because the gap is only 6–9 points, recovery swings widely with seed
noise: 2.19, 1.02, 0.33, 1.33 and 1.13 in seeds 2 to 6. In seed 2, separate states beat hard math alone by 7.2 points;
since a doubled learning rate gained nothing, a larger step cannot explain this, and we read it as seed variation. Seed 4
lagged, partly by chance: learning in every run is carried by a few problems that take off at unpredictable times, and a
gradient spike knocked back the problem that separate states were beginning to learn (Appendix F; exploratory).

Because separate states differ from hard math alone only through the puzzles' direct and indirect effects (Section 2.1),
this comparison also measures those effects. Over five seeds, separate states minus hard math alone averaged +1.2 points
(95% interval −4.3 to +6.6), against a shared-state slowdown of 7.3 points. The effects did not hold hard math back on
average, but effects of a few points either way cannot be excluded.

Separate states cost neither the puzzles nor general math relative to the shared state. Easy-puzzle success matched
the shared state's (80.6–86.5% against 80.7–86.4% in seeds 2–4), below easy puzzles trained alone (88.8%, seed
2 only). On MATH-500 at round 48, separate states scored 81.8% and 78.8% in seeds 2 and 3, the shared state 77.0% and
74.8%, and hard math alone 78.8% and 76.3%.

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
untruncated answers raises the learning setups' success (separate states in seed 2 from 16.9% to 19.9%) without
changing the order of the setup means. **Total step size:** separate states take a total step about 1.4 times larger
than the shared state (4.7–5.0 against 3.3–3.9, summed over 48 rounds), but their puzzle parts are nearly equal
(3.13–3.24 against 3.15–3.69), so the extra is the restored hard-math step itself. One confound remains: separate states also clip each task's gradient separately, and these runs
cannot separate the clip's effect from the state's.

### 4.8 What the mechanism needs, and what it does not

Three planned runs, each in one seed, tested what the cut depends on.

**A shorter memory does not lift the cut.** If the cut persisted only because *v* remembers old puzzle gradients, a
shorter memory should lift it once the puzzles are learned. With β2 = 0.95, which forgets within about 20 steps, the
step stayed at 0.15–0.35 of its solo size, and the gap to hard math alone was unchanged (5.96 against 6.06 points).
Easy puzzles keep producing mixed groups until about 90% success, and so keep sending gradients: in seed 2 they had a
gradient on 22 to 32 of the 32 steps of every block. The memory hypothesis is **undecided**: its test needs blocks with
easy-puzzle success above 85%, and the highest block within 48 rounds reached 84.8%.

**Neither clipping nor shared steps are needed.** Without clipping, the cut was stronger: a block ratio of 0.11 in rounds
1–8 and 0.22 in rounds 9–12, against 0.15 and 0.24 with clipping. Appendix B.3 explains why: the clip leaves the ratio of
two gradients on the same step unchanged, but it cuts down steps that carry only a large puzzle gradient, which raises
hard math's share. With one task per step, the cut was weaker but still large (0.20 and 0.37): the shared second moment
carries puzzle gradients into hard-math steps even when the tasks never share a step. This hypothesis is **supported**.

**The simulation's predictions** mostly held. The one miss: one task per step weakened the cut more than predicted,
though it stayed large. Equal gradient sizes, and separate states that step only on gradients, were not tested.

### 4.9 A harder companion cuts less

The hard puzzles were meant to stay unsolved and keep their gradients large. That premise failed: trained alone, they
went from 9% training success in the first block to 58% in the last (55.1% in the
test window), and their gradients shrank as they were learned. With hard puzzles as the companion, hard math held a
larger share (7–10%), the per-gradient cut was milder (0.29–0.36), and hard math slowed by 3.9 and 5.8 points in the two
seeds. Separate states again restored the step (0.95–1.00) and most of the training progress: the same mechanism, acting
more weakly.

The hypothesis is **undecided**, with a different condition failing in each seed. In seed 2, the first block's ratio with
Adam's first step (0.57) exceeded the limit of 0.5, and the 3.9-point slowdown was below the noise floor of 9.3. In seed
3, hard-puzzle success was 6.4 points below hard puzzles alone, beyond the limit of 5 (a comparison across seeds).

### 4.10 Beyond 64 rounds: the cut persists, but the shared state catches up

We continued seeds 2 and 3 of the core setups from round 64 to round 128, resuming exactly from the round-64 checkpoints
(Appendix A). The shared state kept the hard-math step cut throughout: its movement per gradient averaged 0.41 of hard
math alone in seed 2 and 0.47 in seed 3, because the puzzles still held 85% or more of *v*. Separate states stayed near
full size (1.03 and 1.15).

Yet the training-set slowdown shrank. The gap between hard math alone and the shared state fell from +10.8 points in
rounds 49–64 to −3.8 points in rounds 113–128 in seed 2, and from +14.8 to +9.8 points in seed 3: the shared-state run
overtook hard math alone after round 88 in seed 2 and closed about a third of the gap in seed 3. So the stall holds for
the first 64 rounds only; late in training, the step cut does not by itself set the pace. The logs show what changed
alongside, without showing cause. In the shared-state run, more steps carried a hard-math gradient as it solved more
problems, hard math's share of *v* rose from 5–7% to about 14%, and its movement per gradient rose from about 0.4 to
0.5–0.56. Meanwhile hard math alone levelled off and its own update per round fell (Appendix A.3).

A rescue run, switched to separate states at round 64, could not test whether the slowdown is reversible. Both new
states were copies of the shared state, so the hard-math state inherited the puzzles' large second moment; with a
1,000-step memory, about three quarters of it (0.999²⁵⁶ ≈ 0.77) remained at round 128, and the step stayed near half of
full size (Appendices A.4 and B.6). The rule required a restored step before judging gains, so it gave no verdict.

### 4.11 Unseen problems

Held-out results answer the secondary question of Section 3.3: does slower training progress cost ability on new
problems? At the final weights (round 64 for seeds 2–4, round 48 for seeds 5 and 6), the training-set gaps were large and
clear: hard math alone and separate states each beat the shared state by about 10 points (9.7 and 9.6), with 95%
intervals over problems of about +5 to +15. On the 32 held-out problems these gaps nearly vanished. The slowdown averaged
+1.3 points, positive in only two of five seeds, and the repair +0.7 points; a rule written before the re-evaluation
classed them as unresolved and as no measurable difference (Appendix E). The design could detect held-out gaps of about
2.5–3.4 points across seeds: it rules out gaps as large as those on the training problems, not gaps of 1–2 points. An
extension with 301 held-out problems, at rounds 64, 96 and 128 in two seeds, also found no gap (detection limit about 3.7
points; Appendix A.5). Slower training progress thus did not show as a measurable loss on unseen problems. This fits
the small training set: every setup stayed within a few points of the base model on unseen problems, so most of what was
learned was specific to the 32 training problems.

## 5. Discussion

### 5.1 What the study establishes

Two tasks can affect each other's training through the direction of their updates and through the size of their steps.
In these runs the direction channel was nearly silent: after Adam's rescaling, the two tasks' gradients were nearly as
unrelated as random directions, and their updates leaned against each other by a cosine of only about −0.003. The scale
channel was strong. Through the shared per-weight divisor, the task with the smaller summed squared gradient takes a step
cut by about the square root of its share. In sparse-reward GRPO on hard problems, both inputs to the share work against
the hard task, whose gradients are smaller and rarer because most of its groups are all wrong. A companion with larger
and more frequent gradients therefore cut the hard-math step to about a quarter.

Within the first 64 rounds, that cut was enough to stall training progress: an equally small step, with no puzzles,
stalled in the same way. The cut did not fade as the easy puzzles were learned, because a companion below about 90%
success still produces mixed groups on most steps, and it persisted to round 128. Separate states removed the cut in
every seed and, averaged over five seeds, restored training progress in rounds 33–48. That they could do so is itself
evidence that the direction channel is weak, since separate states remove only the scale channel.

The size of the cut does not fully set the pace of training: a cut to about 0.45 with related math did not slow
learning, and after round 64 the shared-state run caught up with its step still cut. Learning here is carried by a few
problems that take off at unpredictable times, so single-seed comparisons mislead. Every clear effect is on training
progress; on unseen problems, the slowdown was not clearly measurable.

### 5.2 Practical implications for multi-task GRPO

1. **Check scale as well as direction.** Cosine diagnostics see only direction; each task's step, compared with its
   size when trained alone, reveals the scale channel.
2. **Use separate second moments per task or reward source.** Tested: this restores the hard-math step in every seed and
   training progress on average, at the cost of one extra pair of Adam moments (13.8 GB in 32-bit precision for this
   model). It is a full repair only when the tasks do not conflict; if cosines after Adam's rescaling were clearly
   negative, a direction method would be needed too.
3. **Monitor the per-gradient step, not the summed update.** Tested in one seed: halving the learning rate stalled
   learning, while skipping empty steps halved the summed update without clear harm. A per-gradient cut by half or more
   risks a stall, though the related-math run shows it does not always cause one.
4. **Clip each task's gradient separately.** Tested only as part of separate states. The global clip does not cause the
   cut, and removing it makes the cut stronger.
5. **Do not rely on a shorter second-moment memory** (one seed: no benefit while the companion keeps sending gradients).
6. **Equalizing gradient sizes, or averaging the loss over all tokens, may help** (predicted only).

### 5.3 Limitations

- **Scope.** One model, one optimizer setting (apart from one short-memory run), two puzzle companions.
- **Seeds and length.** Five seeds for the core comparison, three of them in the pre-registered tests; one or two seeds
  elsewhere; no pooled tests. Runs lasted 48–64 rounds; two seeds per core setup were extended to 128.
- **Strict validity checks.** They were stricter than the natural variation in how many steps carry a hard-math
  gradient, which made the seed-2 learning-rate cut invalid and failed the repair's validity check in two seeds. We keep
  the rules' verdicts.
- **Indirect direction measurements.** Hard math's true reward gradient is not observable, so a small net direct effect
  cannot be ruled out.
- **Training fit, not general ability.** Training success measures fit to 32 revisited problems; the held-out comparison
  measures ability but is underpowered. The 8,192-token cap penalizes the setups that learn.

- **Floor effect.** The stalled runs stay near the base model, so the sufficiency test shows that the cut produces a
  stall, not that nothing else contributes.
- **Exploratory analyses.** The law's offset, the direction checks, the dose response, the seed-4 account and the
  analysis of the late catch-up were chosen after seeing the data.

### 5.4 Open questions

1. **Is the slowdown reversible?** A rescue whose hard-math state starts from hard-math gradients only, or from the copied
   second moment scaled by the hard-math share, would test it.
2. **When does a step cut slow training?** A cut to 0.45 did not stall the related-math run, a halved learning rate
   stalled hard math alone, and the shared-state run caught up after round 64 with its step still cut.
3. **Why do the two tasks' updates lean slightly against each other**, and why do the raw gradients align more than the
   rescaled ones?
4. **Why is the step larger than the law predicts with easy puzzles?** Per-weight shares would test Section 4.3's account.
5. **How much of the repair comes from the separate clip?** A run with separate states and one global clip would tell.
6. **Does the coupling affect generalization?** About nine seeds per setup would detect a 2-point held-out gap.

## 6. Related work

This study touches four lines of work: adaptive optimizers in multi-task learning; gradient imbalance and interference
in multi-task RL of language models; the slowing of hard problems by easy ones; and how GRPO averages its loss. We read
each paper in part, from its arXiv full text, and report only what we read.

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
showing that the step cut alone reproduces the stall, and evidence that the fix works because the tasks barely interfere
in direction.

### 6.2 Gradient imbalance and interference in multi-task RL post-training

**Imbalanced gradients** (Wu et al.) measures how gradient sizes differ between tasks in multi-task GRPO. With Qwen2.5-3B,
Qwen2.5-7B and Llama-3.2-3B trained on math, code, Countdown, FinQA and arithmetic tasks, sampled uniformly, the average
squared gradient norm differs between tasks by up to 33 times. These differences "cannot be attributed to differences in
learning gains", and sampling tasks in proportion to gradient size does not help on average. Within a task, the gradient
norm tracks the advantage; across tasks, it shows no meaningful relation with prompt or answer length, which suggests
inherent differences between tasks. The authors read the imbalance in plain-gradient terms: a task with larger gradients
is "effectively trained as if its learning rate were 5.7× higher". The text we read does not discuss Adam's state.

Under a shared Adam state, our law gives the converse reading: the large-gradient task does not mainly gain a larger
learning rate; it shrinks the other tasks' steps. A task with 33 times smaller squared gradients, arriving as often,
would keep about √(1/34) ≈ 0.17 of its step. Their finding on length also weakens our length explanation of why
hard-math gradients are small.

**SFT conflicts, RL coexists** (Zhu et al.) compares task interference under supervised fine-tuning and under RL. With
GRPO on DeepSeek-R1-Distill-Qwen-1.5B and math, science, logic and code tasks, the cosine between task gradients averages
about 10⁻⁵ under RL, against 10⁻¹ to 1 under supervised fine-tuning. The authors prove that interference between two
tasks under RL is bounded by the product of their within-group reward variances ("interference in RL is
variance-limited") and conclude that RL tasks largely coexist where supervised tasks conflict. Their remedy for the
remaining interference trains tasks separately and merges the weight changes.

Our direction measurements agree: our raw cosines are small, and after Adam's rescaling they are nearly at the level of
random directions. But their interference measure uses raw gradients, and the parts we read never mention Adam. Our
tasks coexist in direction yet couple strongly through the shared second moment, which a cosine cannot see. Training
tasks separately and merging also separates their optimizer states, a confound the parts we read do not discuss.

**Multi-Task GRPO** (Ramesh et al.) reports that joint GRPO "often leads to imbalanced outcomes, with some tasks
dominating optimization while others stagnate". The authors attribute this to unequal rates of zero-gradient prompts:
the task that produces informative gradients more often "will contribute disproportionately to parameter updates".
Their method reweights tasks toward the worst-performing one and samples so that the intended task ratio holds after
zero-gradient groups are filtered out. With Qwen-2.5-3B on Countdown, Zebra and ARC puzzles, worst-task accuracy rises by
16% over GRPO and by 6% over DAPO in a nine-task setting.

Their explanation is one of the two inputs to our hard-math share: how often a task's gradients arrive. Our mechanism adds
gradient size and acts even with equal loss weights. It also predicts a limit on reweighting: multiplying a task's loss by
*z* multiplies its squared gradients by *z*², so under a shared Adam state reweighting acts on the step only through the
square root of the share. We did not test this.

### 6.3 Easy problems that slow hard ones

**Ray interference** (Schaul et al., 2019) explains learning plateaus in deep RL by two ingredients acting together:
components of the objective that interfere negatively, and performance coupled to learning progress, as in on-policy
learning, where "improvement in one component forces learning to stall or regress for the other components". The evidence is analytical, from small contextual bandits; plateaus in deep RL are proposed as a hypothesis. Interference is a negative cosine between raw gradients, and the optimizer is not analyzed. Our mechanism
needs no negative cosine, but the two can act together: in our runs a stalled task produces fewer mixed groups, and so
fewer gradients, which lowers its share of the second moment further.

**POPE** (Qu et al., 2026) studies the same phenomenon within one domain. On Qwen3-4B-Instruct with GRPO, adding easy
problems to hard ones lowers pass@1 on the hard set from 13.55% to 8.22% and pass@16 from 32.89% to 23.81%. The authors
attribute this to ray interference: "optimization focuses on already-solvable problems in a way that actively inhibits
progress on harder ones". Their fix guides exploration on hard problems with prefixes of reference solutions. The paper
does not discuss the optimizer or per-task gradient sizes, so whether part of its effect is a shared-state step cut is
unknown. Its easy problems are math, like our related-math companion, where the cut was milder and did not slow learning.

### 6.4 Loss aggregation and gradient size

GRPO averages token terms within each answer, so every answer carries the same total weight and each token of a long
answer counts less. **Dr. GRPO** (Liu et al.) points out that this length normalization favors short correct answers
and penalizes long wrong answers less, which can encourage long wrong answers; it removes the normalization. **DAPO**
(Yu et al.) averages over all tokens of a group, so longer answers carry more weight; in its ablation this token-level
loss adds about one point on AIME 2024. **λ-GRPO** (Wang et al.) shows that the three methods differ only in how they
weight an answer by its length, and makes that weighting learnable. None discusses per-task gradient size or the
optimizer's state. They matter here because aggregation may set the gradient-size ratio between tasks, and so
the hard-math share: under token-level averaging, long hard-math answers would carry more weight and, by the law, take a
larger step. We did not test this.

### 6.5 Classic multi-task balancing methods

**PopArt** (Hessel et al.) observes that in multi-task deep RL the update size scales with each task's scale of returns
("both updates depend linearly on the scale of returns"), so games with large rewards dominate. It normalizes each task's
value targets so that every task contributes updates of similar size: the value-function counterpart of equalizing
gradient sizes, which removed the cut in our simulation. **PCGrad** (Yu et al.) projects one task's gradient away from
another's only when they conflict: "when gradients do not conflict, we do not change the gradients". For nearly
perpendicular gradients, as here, it does nothing. PCGrad and separate states act on the two different channels of
Section 2.1, so they are complements, not alternatives. **GradNorm** (Chen et al.) tunes loss weights during training so
that all tasks' gradient norms move toward a common target; it trains with Adam and reports insensitivity to the
optimizer. Balancing gradient norms would also balance the Adam share, so GradNorm should act on our mechanism
indirectly. We did not test this.

### 6.6 What is and is not new

That a shared adaptive optimizer lets the task with larger gradients shrink the others' learning rate, and that per-task
states fix it, is AdaTask's argument and method. Large differences in gradient size between tasks in multi-task GRPO are
documented by Wu et al., the role of zero-gradient groups by Multi-Task GRPO, the slowing of hard problems by easy ones by
POPE, and nearly perpendicular task gradients under RL by Zhu et al. We did not find in the papers we read: an
attribution of a slowdown in RL post-training of language models to Adam's shared second moment; a quantitative law for
the step cut; a test of separate states in that setting; a causal test that a step cut alone reproduces the slowdown;
or the separation of direction from scale, with direction measured after Adam's rescaling. We read nine papers and three
classic methods, in part and without a systematic search, so a paper we did not read could contain any of these.

## 7. Conclusion

When hard math and easy word puzzles share one Adam state under GRPO, the puzzles' larger and more frequent gradients
fill the optimizer's divisor, and the hard-math step shrinks to about the square root of hard math's share: to between
an eighth and two fifths of its size alone. For the first 64 rounds, that cut alone was enough to stall hard-math
training progress. A separate Adam state per task gave the full step back in every seed and, averaged over five seeds,
restored training progress in rounds 33–48, although one seed lagged and the pre-registered test is undecided. The repair
works because the slowdown runs through the size of the step, not its direction: the tasks barely interfere in direction.
The cut alone does not fix the pace of training, since the shared-state run caught up after round 64 with its step still
cut. Whether the slowdown is reversible, and when a step cut stalls training, remain open.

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

The main experiments left two questions about training progress open: does the slowdown persist beyond 64 rounds, and
can it be reversed? We continued seeds 2 and 3 of the three core setups from round 64 to round 128. Each continuation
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
- **The mechanism is not the whole story of training speed.** The shared-state run caught up on the training problems
  after round 64, fully in seed 2 and partly in seed 3, while its step stayed cut. A smaller step slows learning, but
  other factors set the pace too.
- **Why the rescue failed.** The rescue split the states at round 64, but each new state was copied from the shared one.
  So the hard-math state began with a *v* full of puzzle gradients. With a memory of about 1,000 steps, that *v* takes
  far longer than the remaining 256 steps to fall to hard math's own level. This explanation is likely but was not
  tested.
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
none, so the copied second moment decays on all 256 optimizer steps of rounds 65–128. About three quarters of it
(0.999²⁵⁶ ≈ 0.77) still remains at round 128. Appendix B.6 turns this into a rough prediction of the step. The
prediction (about a quarter of full size) is lower than the measured step but agrees that it stays far below the 0.7
the rule required. It fits seed 3's late rise to 0.78–0.92 less well. Smaller hard-math gradients at low success may
also play a part; the data cannot separate these causes.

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

This appendix proves the claims that the main text states with brief sketches. Throughout, operations on vectors are per
weight unless a dot product is written, and *i* indexes weights.

### B.1 Notation, and why the update split is exact

At optimizer step *t*, let $g^H_t$ and $g^P_t$ be the hard-math and puzzle gradients (zero for a task with no gradient
on that step), and $c_t$ the gradient-clip coefficient. With a shared state, Adam without weight decay computes

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)\,c_t\,(g^H_t + g^P_t), \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2)\,c_t^2\,(g^H_t + g^P_t)^2,$$

$$\Delta\theta_t = -\eta\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}, \qquad \hat m_t = \frac{m_t}{1-\beta_1^t}, \quad \hat v_t = \frac{v_t}{1-\beta_2^t}.$$

The first moment is linear in the gradient, so $m_t = m^H_t + m^P_t$, where $m^H_t = \beta_1 m^H_{t-1} + (1-\beta_1)c_t
g^H_t$ and $m^P_t$ is defined in the same way. Therefore

$$\Delta\theta_t = u^H_t + u^P_t, \qquad u^H_t = -\eta\,\frac{\hat m^H_t}{\sqrt{\hat v_t}+\epsilon}, \quad u^P_t = -\eta\,\frac{\hat m^P_t}{\sqrt{\hat v_t}+\epsilon}.$$

This split is exact. In the runs, we keep $m^P$ as a separate running sum and obtain $u^H$ as the rest of the applied
update. With separate states, each task has its own $m$ and $v$, each gradient is clipped on its own, and the applied
update is by construction the sum of the two states' updates.

### B.2 The cross term in the second moment

Expanding the square,

$$v_t = v^H_t + v^P_t + x_t, \qquad v^H_t = (1-\beta_2)\sum_{s\le t}\beta_2^{t-s}c_s^2 (g^H_s)^2, \qquad x_t = 2(1-\beta_2)\sum_{s\le t}\beta_2^{t-s}c_s^2\, g^H_s g^P_s,$$

with $v^P_t$ defined like $v^H_t$. Summed over weights, the cross term is

$$\sum_i x_{t,i} = 2(1-\beta_2)\sum_{s\le t}\beta_2^{t-s}c_s^2\,\lVert g^H_s\rVert\,\lVert g^P_s\rVert\cos_s ,$$

where $\cos_s$ is the cosine between the two gradients at step *s*. Because $2ab \le a^2 + b^2$,

$$\Big|\sum_i x_{t,i}\Big| \;\le\; \max_s|\cos_s| \cdot \sum_i \big(v^H_{t,i} + v^P_{t,i}\big).$$

So the aggregate cross term is at most the largest cosine magnitude times the aggregate second moment; when the signed
cosine varies around zero, the sum is much smaller than this bound. Appendix C reports the measured sum: between −0.06%
and +0.09% of the total in the shared-state runs. The bound concerns the sum over weights. In a single weight, the
product $g^H g^P$ can be large on one step, but *v* averages it over the steps of its memory, and when its sign varies
it shrinks relative to the squared terms, which are always positive. The law assumes that this averaging holds in every
weight; we did not check it weight by weight.

### B.3 The step law

**Uniform share.** Assume ε is negligible and $x \approx 0$, and let hard math hold the same fraction *s* of the second
moment in every weight: $v^H_i = s\,v_i$. Then

$$u^H_i \;=\; -\eta\,\frac{\hat m^H_i}{\sqrt{\hat v^H_i/s}} \;=\; \sqrt{s}\,\Big(-\eta\,\frac{\hat m^H_i}{\sqrt{\hat v^H_i}}\Big).$$

The bracket is the update that a state holding only hard-math gradients would apply, which is hard math's update with
its own state. If the hard-math gradients have the same statistics as in the run alone, it equals hard math's step
alone, and $\lVert u^H_{\text{shared}}\rVert \approx \sqrt{s}\,\lVert u^H_{\text{alone}}\rVert$. ∎

**Share that varies over weights.** Let $s_i = v^H_i/(v^H_i+v^P_i)$ be the local share and $r_i = \eta^2(\hat
m^H_i)^2/\hat v^H_i$ the squared own-state step in weight *i*. Then

$$\frac{\lVert u^H_{\text{shared}}\rVert^2}{\lVert u^H_{\text{own}}\rVert^2} = \frac{\sum_i s_i\, r_i}{\sum_i r_i} =: \bar s_r ,$$

so the step ratio is $\sqrt{\bar s_r}$: the square root of the local share averaged with weights $r_i$. The measured
global share is a different average:

$$s = \frac{\sum_i v^H_i}{\sum_i (v^H_i + v^P_i)} = \frac{\sum_i s_i V_i}{\sum_i V_i}, \qquad V_i = v^H_i + v^P_i .$$

The weights $r_i$ do not depend on the scale of the gradients in weight *i*: multiplying a weight's gradients by a
constant leaves $\hat m^2/\hat v$ unchanged. The weights $V_i$ do, and they are largest where the puzzles' gradients are
large, which is where $s_i$ is small. If $r_i$ is the same in all weights, then with means and covariance taken over
weights,

$$s = \overline{s_i} + \frac{\operatorname{Cov}(s_i, V_i)}{\overline{V_i}} ,$$

so $s < \bar s_r$ whenever the local share is lowest where the second moment is largest. In that case the law with the
global share understates the step. With easy puzzles the measured step was 1.27–1.60 times the prediction, which
corresponds to an effective share 1.6 to 2.6 times the global one. Because the prediction changes by only 1–6% when it
is computed layer by layer, this variation would have to lie within layers. We did not measure per-weight shares.

**Size and frequency.** Let hard math have a gradient on a fraction $f_H$ of steps, with mean squared norm $G_H^2$
(after clipping) when it does, and let $f_P$ and $G_P^2$ be the same for the puzzles. Over many steps,
$\sum_i v^H \propto f_H G_H^2$ and $\sum_i v^P \propto f_P G_P^2$ with the same factor, so

$$s \approx \frac{f_H G_H^2}{f_H G_H^2 + f_P G_P^2}.$$

With the medians of Section 4.2 and no clipping ($f_H \approx 0.38$, $G_H \approx 0.46$, $f_P \approx 0.83$,
$G_P \approx 2.9$), this gives $s \approx 0.080/7.06 \approx 1.1\%$. Clipping changes the share in one way only. On a
step that carries both gradients, the global clip scales both by the same factor and leaves their ratio unchanged. On a
step that carries only a puzzle gradient, the clip cuts its squared norm from about 8.4 to 1. If the two tasks' gradients
arrive independently, this raises the share in the example to about 2.5%. This is why removing the clip strengthens the
cut (Section 4.8). The measured share was below 1% in the first rounds and about 4% by round 48.

**Bias correction and memory.** The bias correction divides $v^H$ and $v^P$ by the same factor $1-\beta_2^t$, so it
leaves the share unchanged. Within the first 256 steps, the weights $\beta_2^{t-s}$ lie between $0.999^{256} \approx
0.77$ and 1, so *v* is close to an equally weighted average of all past squared gradients. The share accumulated from
the first step is therefore close to the memory-weighted share in the 64-round experiments.

### B.4 Hard-math progress, and why separate states need no net interference

Let $J(\theta)$ be hard math's expected reward on the training problems. A Taylor expansion over one optimizer step
gives

$$J(\theta_{t+1}) - J(\theta_t) = \nabla J(\theta_t)\cdot u^H_t + \nabla J(\theta_t)\cdot u^P_t + R_t, \qquad R_t = \tfrac12\,\Delta\theta_t^{\top}\,\nabla^2 J(\xi_t)\,\Delta\theta_t ,$$

for some $\xi_t$ between $\theta_t$ and $\theta_{t+1}$. Summed over a run,

$$J(\theta_T) - J(\theta_0) = \underbrace{\sum_t \nabla J(\theta_t)\cdot u^H_t}_{\text{own progress}} + \underbrace{\sum_t \nabla J(\theta_t)\cdot u^P_t}_{\text{direct effect of the puzzles}} + \sum_t R_t .$$

This holds exactly along the path the weights actually take; only $R_t$ is of second order in the step.

**Claim.** With separate states, the hard-math state receives exactly what hard math alone gives its single state: the
hard-math gradients, clipped on their own, with zeros on steps without one. So at the same weights and with the same
sampled answers, $u^H_t$ equals hard math alone's update. A separate-state run can therefore differ from hard math alone
only through (i) the direct effect $\sum_t \nabla J\cdot u^P_t$; (ii) the path: puzzle steps move $\theta_t$, which
changes the answers hard math samples and so its gradients; and (iii) the second-order terms. It follows that separate
states can match hard math alone only if the direct effect averages to about zero and the path effect is small. If
$\mathbb E[\nabla J\cdot u^P] < 0$, the tasks conflict and separate states fall short of hard math alone; if it is
positive, they gain. With a shared state, the own-progress term is cut by about $\sqrt s$ (B.3), and the direct effect is
also present; a positive direct effect, as related math might have, can offset part of the cut. ∎

**Why single-step cosines are weak evidence.** Write each gradient as its expected value plus sampling noise, $g = \mu
+ n$, and let $\rho = \lVert\mu\rVert/\lVert g\rVert$ be the fraction of its norm that is signal. When the noise of the
two tasks is independent and $\rho$ is small,

$$\cos(g^H, g^P) \approx \rho_H\,\rho_P\,\cos(\mu^H, \mu^P) + \text{zero-mean noise}.$$

The single-step cosine therefore understates the cosine between the expected gradients by the factor $\rho_H\rho_P$.
Averaging the signed cosine over many steps removes the noise term but keeps this factor. Momentum averages the gradients
of recent steps (with β1 = 0.9, its variance is that of an average of about $(1+\beta_1)/(1-\beta_1) = 19$ independent
gradients), which raises $\rho$ for the update parts. This is why the update parts can show a consistent sign that the
single-step cosines hide. The quantity that enters the direct effect, $\nabla J\cdot u^P$, pairs the raw reward gradient
with the rescaled puzzle update. We logged the raw cosine, the cosine with both gradients rescaled, and the cosine of the
update parts, but not this mixed product. The logged cosines therefore constrain the direct effect only relative to the
noise, and the outcome comparison of separate states with hard math alone remains the most direct test.

**A possible source of the negative update cosine.** Suppose recent puzzle steps have moved the weights by *D*. The
hard-math loss gradient then changes by about $H_H D$, where $H_H$ is the curvature of the hard-math loss. If that loss
curves upward along *D*, the next hard-math update has a component along $-D$: it partly undoes the puzzle displacement,
and the two updates lean against each other. The same holds with the roles swapped. This would produce a small negative
cosine between the update parts without any conflict between the expected gradients. We did not test it.

### B.5 Empty steps, momentum and the per-gradient step

Alone, hard math has a gradient on a fraction *f* of optimizer steps. Adam steps every time, with a zero gradient on the
empty steps. This has two effects. First, zeros enter the second moment, so $v \approx f\,G^2$ instead of $G^2$, and the
divisor is smaller by a factor of $\sqrt f$. Second, the momentum keeps moving the weights on empty steps, decaying by
β1 per step. When empty steps are skipped, the zeros no longer enter *v*, which enlarges the divisor by $1/\sqrt f$; but
the momentum no longer decays between gradients either, so it is larger when the next gradient arrives. On
gradient-carrying steps the two effects nearly cancel, which is why the per-gradient ratio stayed near 1. On the empty
steps, however, the run that skips moves not at all, so its summed update and its movement per gradient fall. This is
the momentum boost of hypothesis 6.

A toy calculation checks this account (script `skip_toy.py`): independent noisy gradients in 20,000 weights, a gradient
on 40% of 192 steps, and the study's Adam settings. Skipping empty steps gives a per-gradient ratio of 1.01–1.04, a
summed update of 0.44–0.46 and a distance from the start of 0.62–0.64 of the values without skipping, over three seeds.
The measured values were 0.95, 0.52 and 0.70. The toy calculation also predicts that skipping cuts movement along the
true mean direction to 0.60–0.62. The real run learned nearly as well (8.5% against 9.7% training success, one seed).
The account therefore explains the step sizes, but not why learning held up.

### B.6 The rescue's copied second moment

At the switch, the hard-math state's second moment equals the shared one, which is about $v_H/s$, where *s* is the
memory-weighted hard-math share (0.052 in seed 2 and 0.069 in seed 3 in rounds 57–64). After *n* further steps,

$$v(n) = \beta_2^{\,n}\,\frac{v_H}{s} + \big(1-\beta_2^{\,n}\big)\,\bar v_H ,$$

where $\bar v_H$ is the level hard math's own gradients sustain. Taking $\bar v_H \approx v_H$, the step relative to a
state that holds hard-math gradients only is about

$$\Big[\frac{\beta_2^{\,n}}{s} + 1 - \beta_2^{\,n}\Big]^{-1/2}.$$

With *s* = 0.06, this is 0.25 after 32 steps (round 72) and 0.28 after 256 steps (round 128), where $0.999^{256}
\approx 0.77$. In this simple model, the copied state keeps the step near a quarter of full size for all 64 rounds. The
measured movement per gradient was larger (0.44–0.53 in seed 2; 0.49–0.69 and then 0.78–0.92 after round 104 in seed
3). The error has the same direction as the law's general underestimate (B.3), and the model does not explain seed 3's
late rise. Model and data agree that the step stayed well below the 0.7 that the rescue's rule required. A rescue whose
hard-math state starts from $v$ scaled by *s*, or from hard-math gradients alone, would avoid the inherited divisor.

## Appendix C. Direction measurements per run

All values exclude the first optimizer step, which has no Adam state yet. The signed cosine is averaged over all steps
with a value. Its standard error is computed from 8-round block means, because steps within a block are correlated. The
raw and rescaled cosines use only steps on which both tasks had a gradient; the update cosine uses every step on which
both parts of the update were non-zero. The cross term is the sum over all steps of 2 · *g*_hard · *g*_puzzle, after
clipping, as a fraction of all squared gradient entering Adam; it enters *v* only in shared-state runs. Two random
directions in 1.72 billion dimensions have a cosine of about 2.4×10⁻⁵ in magnitude.

**Table C.1. Cosines between the two tasks, per run.** Signed means are ± one standard error; "neg." is the fraction of
steps with a negative update cosine.

| Run | Raw: median magnitude | Raw: signed mean | Rescaled: median magnitude | Rescaled: signed mean | Update parts: signed mean (neg.) | Cross term in *v* |
|---|---|---|---|---|---|---|
| Shared, seed 2 | 0.019 | +0.0072 ± 0.0037 | 5.0×10⁻⁵ | +2.0×10⁻⁴ | +0.0116 ± 0.0135 (0.73) | +0.09% |
| Shared, seed 3 | 0.016 | −0.0016 ± 0.0029 | 7.4×10⁻⁵ | −0.9×10⁻⁴ | −0.0071 ± 0.0047 (0.88) | −0.04% |
| Shared, seed 4 | 0.018 | −0.0005 ± 0.0032 | 7.7×10⁻⁵ | −0.8×10⁻⁴ | −0.0048 ± 0.0027 (0.74) | −0.06% |
| Shared, seed 5 | 0.020 | +0.0035 ± 0.0056 | 3.5×10⁻⁵ | +1.2×10⁻⁴ | −0.0087 ± 0.0054 (0.90) | +0.05% |
| Shared, seed 6 | 0.016 | −0.0001 ± 0.0055 | 3.1×10⁻⁵ | +0.3×10⁻⁴ | −0.0105 ± 0.0079 (0.92) | −0.03% |
| Separate, seed 2 | 0.021 | +0.0048 ± 0.0025 | 4.5×10⁻⁴ | +5.2×10⁻⁴ | −0.0040 ± 0.0010 (0.80) | — |
| Separate, seed 3 | 0.018 | −0.0015 ± 0.0022 | 1.5×10⁻⁴ | +0.4×10⁻⁴ | −0.0022 ± 0.0010 (0.68) | — |
| Separate, seed 4 | 0.019 | −0.0002 ± 0.0034 | 1.8×10⁻⁴ | −0.1×10⁻⁴ | −0.0043 ± 0.0004 (0.87) | — |
| Separate, seed 5 | 0.012 | +0.0034 ± 0.0041 | 1.9×10⁻⁴ | +2.3×10⁻⁴ | −0.0022 ± 0.0004 (0.73) | — |
| Separate, seed 6 | 0.022 | +0.0067 ± 0.0063 | 1.6×10⁻⁴ | +0.8×10⁻⁴ | −0.0027 ± 0.0007 (0.70) | — |
| Shared, hard puzzles, seed 2 | 0.018 | +0.0015 ± 0.0026 | 4.1×10⁻⁵ | +0.1×10⁻⁴ | −0.0120 ± 0.0066 (0.93) | +0.04% |
| Shared, hard puzzles, seed 3 | 0.015 | −0.0003 ± 0.0052 | 3.1×10⁻⁵ | −0.1×10⁻⁴ | +0.0185 ± 0.0230 (0.88) | +0.02% |
| Separate, hard puzzles, seed 2 | 0.017 | −0.0019 ± 0.0023 | 1.1×10⁻⁴ | +0.5×10⁻⁴ | −0.0024 ± 0.0005 (0.71) | — |
| Separate, hard puzzles, seed 3 | 0.020 | +0.0012 ± 0.0015 | 7.1×10⁻⁵ | +1.8×10⁻⁴ | −0.0021 ± 0.0006 (0.68) | — |
| Shared, short memory, seed 2 | 0.016 | +0.0028 ± 0.0024 | 2.5×10⁻⁵ | +0.2×10⁻⁴ | +0.0075 ± 0.0188 (0.97) | −0.01% |
| Shared, no clipping, seed 2 (12 rounds) | 0.015 | −0.0033 ± 0.0078 | 3.2×10⁻⁶ | +1.4×10⁻⁴ | +0.1319 ± 0.1050 (0.85) | −0.05% |

Three points need comment. First, the shared-state update cosines are noisier than the separate-state ones and include
a few large positive means. Their split carries the cancellation artifact of Section 3.3: in weights where the second
moment is dominated by the current step, the two parts can be large and opposite, and occasional gradient spikes add
large values. The separate-state values are the clean measure. Second, the rescaled cosines are larger with separate
states than with a shared state, because each gradient is divided by its own task's second moment instead of a common
one. Third, the run without clipping has only 12 rounds and few steps with both gradients, so its values are rough.

**A rough reference direction.** We also logged each gradient's cosine with a fixed hard-math direction: the gradient
that raises the log-likelihood of stored correct solutions to the 32 training problems, recomputed every 8 rounds.
Across the 16 runs, the hard-math gradient's signed cosine with this direction averaged about +0.010 (per run −0.003 to
+0.028), and the puzzle gradient's about +0.002 (−0.002 to +0.008). The puzzle gradients therefore lean slightly toward
this hard-math direction, about a quarter as much as the hard-math gradients themselves. The likelihood of stored
solutions is not a reliable measure of progress in these runs (Section 3.3), so we use this only as a rough reference: it
suggests mild help between the tasks, not conflict.

**Puzzle training alone.** The two puzzle-only runs (seed 2) evaluated hard math only on the 32 held-out problems at
round 48, with 8 attempts per problem. Hard-math pass@1 was 3.5% after easy puzzles and 5.1% after hard puzzles,
against 2.3% for the base model and 4.7% for hard math alone in the same seed. Hard-math answers grew from 2,060 tokens
(base model) to 2,370 after easy puzzles and 3,210 after hard puzzles. Puzzle training did not lower hard-math success,
but it did change how the model answers hard-math problems.

The script `reports/build/cosine_check.py` computes Table C.1 from the per-step records.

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

**Adam's first step.** Table G.4 shows how the first step inflates the first block's ratio, for example from 0.19 to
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

## Appendix G. Per-seed results

**Table G.1. Core comparison: hard-math training success (%) per seed.** Recovery is (separate − shared) / (alone −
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

**Table G.2. Hard-math training success in the test window and per-gradient ratio, single-task and mechanism runs.**

| Run | Seed | Success (%) | Per-gradient ratio |
|---|---|---|---|
| Hard math alone | 2 | 9.7 | 1 |
| Learning-rate cut, first run and rerun | 2 | 2.7 and 2.4 | 0.23 and 0.24 |
| Learning-rate cut | 3 | 5.3 | 0.34 |
| Halved learning rate | 2 | 3.8 | 0.50 |
| Doubled learning rate | 2 | 8.1 | 2.09 |
| Skip empty steps | 2 | 8.5 | 0.95 |
| Short memory: hard math alone | 2 | 12.2 | — |
| Short memory: shared state | 2 | 6.3 | 0.25 |
| Hard-puzzle companion: alone / shared / separate | 2 | 9.7 / 5.8 / 9.5 | — / 0.36 / 0.95 |
| Hard-puzzle companion: alone / shared / separate | 3 | 14.5 / 8.7 / 12.5 | — / 0.29 / 1.00 |

**Table G.3. Per-gradient ratio with easy puzzles, rounds 1–48, per seed.**

| Setup | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Seed 6 |
|---|---|---|---|---|---|
| Shared state | 0.24 | 0.26 | 0.25 | 0.26 | 0.21 |
| Separate states | 1.03 | 0.86 | 1.04 | 1.07 | 0.93 |

**Table G.4. How Adam's first step inflates the block ratio of the first block.**

| Run | With the first step | Without it |
|---|---|---|
| Shared state, seed 3 | 0.79 | 0.19 |
| Shared state, seed 4 | 0.44 | 0.13 |
| Shared state, seed 6 | 1.13 | 0.27 |
| Earlier study, related math | 1.80 | 0.40 |

## Appendix H. Reproducibility

All figures and tables are built from the logged per-round and per-step records by the scripts in `reports/build/`:
`paper_figs.py` and `appx_figs.py` for the figures, `appx_f_recovery.py` for Table A.2, `cosine_check.py` for Table C.1
and `skip_toy.py` for the toy calculation of Appendix B.5. An independent audit recomputed the reported numbers from the
raw logs, for the 64-round experiments and for the extension's held-out, training-gap and rescue results, and found
agreement. Table A.2, the direction measurements of Section 4.4 and Appendix C, and the toy calculation were added later
and were not part of that recomputation.

Runs used two variants of the same GPU (A100-80GB, PCIe and SXM4), sometimes within one seed's comparison. At identical
weights and seeds, the two variants produced bit-identical samples in 10 of 10 test pairs, so the variant did not change
the computation.
