# One Adam State, Two Tasks: How a Shared Optimizer Slows Hard-Math Learning in GRPO, and What Separate States Repair

## Abstract

When a language model is post-trained with reinforcement learning on several tasks at once, one task can learn more
slowly than it would alone, even when the tasks' gradients do not conflict. We test one explanation: the tasks share
Adam's running average of squared gradients, so the task with smaller gradients takes a smaller step. We trained
Qwen3-1.7B with GRPO on hard competition math, alone and mixed with word puzzles, using either one shared Adam state or
a separate Adam state per task. With a shared state, easy puzzles cut the hard-math step to between an eighth and two
fifths of its size alone. A simple law predicts the cut: the step shrinks by about the square root of hard math's share
of the squared gradient. Hard-math success on the training problems stalled in all five seeds over 48 rounds, and the
gap widened to round 64 in the three seeds run that long. Hard math trained alone with its learning rate cut to the
same small step stalled in the same way, so the cut alone is enough to cause the stall. Separate states restored the
step in every seed and, averaged over five seeds, restored learning on the training problems; the pre-registered test
of this repair is undecided because two of its conditions failed. On held-out problems the slowdown was not clearly
measurable, so the repair could not be tested there. An extension to 128 rounds showed that the cut persists, yet the
shared-state run caught up on the training problems: fully in one seed and partly in the other. Whether the slowdown
is reversible remains open.

## 1. Introduction

Reinforcement-learning post-training of language models now usually mixes many tasks in one run: mathematics, code,
puzzles and other problems with checkable answers. Sometimes one task learns more slowly in the mix than it would
alone. The usual explanations are conflicting gradients, unequal sampling of tasks, or interference through the shared
data.

An earlier study in this project found a slowdown that gradient conflict cannot explain. It trained Qwen3-1.7B with
GRPO on 32 hard competition-math problems for 128 rounds, in two seeds, either alone or together with one of two
companion tasks: easy word puzzles or related competition math. The easy puzzles slowed hard-math learning by 9.8 and
4.0 points of training success in the two seeds, measured over rounds 33–48. Yet the gradients of the two tasks were nearly perpendicular, and
perpendicular gradients cannot interfere through their sum. Something else had to couple the tasks.

This report tests one candidate: the optimizer. For every weight, Adam keeps a running average of squared gradients and
divides each update by its square root. If two tasks share this average, a task with large and frequent gradients fills
it, and the other task's step shrinks. The natural repair is to give each task its own Adam state. This repair was
first proposed for supervised multi-task learning as AdaTask (Section 6.1).

We ask four questions.

1. **Does a shared Adam state cut the step of the task with smaller gradients, by the amount simple arithmetic
   predicts?** Yes. With easy puzzles, the hard-math step fell to 0.13–0.38 of its size alone. A square-root law
   predicted the cut within a factor of two in 87 of 90 blocks of training.
2. **Is the cut, on its own, enough to slow learning?** Yes, within the first 64 rounds. Hard math trained alone, with
   its learning rate cut to give the same small step, stalled like the shared-state run. After round 64, the
   shared-state run caught up, fully in one seed and partly in the other, although its step stayed cut. So the step
   does not alone set the pace of learning.
3. **Do separate Adam states remove the slowdown?** On the training problems, on average, yes. Separate states
   restored the step in every seed and, over five seeds, restored hard-math learning. One seed lagged, and the
   pre-registered test is undecided.
4. **Does any of this show on unseen problems?** Not clearly. On held-out problems the slowdown itself was not clearly
   measurable, so there was no clear deficit for separate states to repair.

**Key terms.** A *round* samples 4 hard-math problems (and, in joint training, 4 puzzles), draws 16 answers for each,
and then takes 4 optimizer steps. Eight rounds form a *block*. *Training success* is the fraction of correct answers
among those sampled during training on the training problems; *held-out pass@1* is the fraction of correct attempts on
unseen problems. The *hard-math step* is the size of the weight change caused by hard-math gradients, reported relative
to hard math trained alone (Section 3.3 gives the three ways we measure it). The *hard-math share* is hard math's share of the squared gradient
that Adam stores. The three main setups are *hard math alone*, *shared state* (hard math and puzzles with one Adam
state) and *separate states* (one Adam state per task).

Section 2 explains the mechanism and the predictions we made before training. Section 3 describes the experiments.
Section 4 reports the results in the order of the argument: the slowdown, the step cut, the law, the causal test, the
repair, the conditions the mechanism needs, held-out results, and what happens beyond 64 rounds. Section 5 discusses
what the results mean and where they stop. Section 6 relates them to prior work. Appendix A reports the extension to
128 rounds.

## 2. The mechanism

### 2.1 How a shared second moment cuts one task's step

Adam updates each weight by

> Δw = −lr · m̂ / (√v̂ + ε),

where *m* is a running mean of the gradient, *v* is a running mean of the squared gradient, and the hats mark Adam's
bias correction. With the standard settings, *m* remembers about the last 10 optimizer steps (β1 = 0.9) and *v* about
the last 1,000 (β2 = 0.999). Dividing by √v normalizes the update. A task with large gradients has a large *m* and a
large √v, so its step is about the same size as that of a task with small gradients.

Now let two tasks share one Adam state. The momentum is a sum, *m* = *m*_hard + *m*_puzzle, so the hard-math part of the
update is lr · *m̂*_hard / √v̂. The second moment is not a sum in general, because it squares the combined gradient. But
when the two gradients are nearly perpendicular and unrelated, their cross term averages out over many optimizer steps,
and *v* ≈ *v*_hard + *v*_puzzle. The hard-math step is then divided by √(*v*_hard + *v*_puzzle) instead of √*v*_hard.
This gives a simple law:

> **hard-math step with a shared state ≈ hard-math step alone × √(hard-math share)**

The hard-math share is the fraction of all squared gradient entering the optimizer that comes from hard math. We
measure it after gradient clipping, accumulated from the first optimizer step. The law rests on four assumptions:

- the two tasks' gradients are nearly perpendicular;
- both tasks spread their squared gradients over the weights in similar proportions, so the share is about the same in
  every weight;
- ε is negligible;
- the hard-math gradients of the joint run and the solo run are of similar size.

The joint run and the solo run follow different policies, so the last assumption holds only on average. We therefore
test the law on eight-round blocks, not on single optimizer steps.

A worked example shows the scale. Suppose a hard-math gradient of norm 0.5 arrives on one optimizer step in three, and
a puzzle gradient of norm 2.5 arrives on every optimizer step. Over three steps, hard math adds 0.25 to the squared
gradient and the puzzles add 18.75. The hard-math share is 0.25 / 19 ≈ 0.013, and its square root is 0.11. The
hard-math step falls to about one ninth of its size alone.

<img src="figures/paper/fig01_mechanism.png" alt="Figure 1" width="85%">

*Figure 1. A shared second moment shrinks the step of the task with smaller gradients (schematic, no data). Left: with
one shared Adam state, the puzzles' larger and more frequent gradients fill the running average of squared gradients,
and dividing by its square root shrinks the hard-math step. Right: with one state per task, each task is divided only by
its own squared gradients and takes the step it would take alone.*

Three properties of the mechanism matter for what follows. First, it needs no gradient conflict: perpendicular
gradients still interact through the shared divisor, so methods that detect or remove conflicting gradients cannot see
it. Second, it is lopsided: the task with the smaller summed squared gradient loses most of its step, while the other
task's step barely changes. Third, if the share is about the same in every weight, the cut shrinks the hard-math step
without turning it: hard math still moves the right way, only more slowly.

### 2.2 Predictions made before training

Before training any model, we ran the arithmetic on synthetic gradients: 4,096 weights, 192 optimizer steps and 12
random seeds. A "hard" task had a gradient on 40% of optimizer steps. A companion task had gradients four times larger,
on every optimizer step until step 64 and on 30% of them after that. The two tasks' expected gradients were
perpendicular, and success had no effect on which gradients arrived. We measured how far the weights moved along the
hard task's true direction, relative to the hard task trained alone.

With one shared state, the hard task progressed at a quarter of its solo rate (Figure 2). The simulation also gave five
predictions for the real experiments:

- removing gradient clipping makes the cut stronger (0.17 of the solo rate), because unclipped companion gradients
  enter the average at full size;
- giving each optimizer step only one task ("one task per step") barely helps (0.26);
- a shorter second-moment memory (β2 = 0.95) barely helps (0.32);
- separate states restore the solo rate exactly (1.00), and so does rescaling both tasks to equal gradient size (1.01);
- separate states that step only when their task has a gradient recover less (0.64), because they lose Adam's momentum
  steps between gradients.

The simulation is arithmetic, not evidence about language models. Its role was to fix these predictions in advance;
Section 4.7 checks them against the experiments.

<img src="figures/paper/fig02_simulation.png" alt="Figure 2" width="85%">

*Figure 2. In a simulation, a shared state cuts the hard task's progress to a quarter of its solo rate; separate
states, or equal gradient sizes, restore it. Progress along the hard task's direction relative to the hard task alone
(12 seeds; error bars are standard deviations over seeds).*

### 2.3 First evidence from the earlier study's logs

The earlier study had logged, for one seed over 128 rounds, the split of every Adam update into its hard-math part and
its companion part. We reanalyzed these logs. With easy puzzles as the companion, the hard-math step was about a fifth
of its solo size early in training and rose slowly to about two fifths. It tracked √(share) within a factor of two in
all 16 blocks.

With related math as the companion, the step was cut to about 0.45, as the law predicts. Yet in that run hard math
learned at least as well as alone (26.3% against 24.0% training success over rounds 49–128). So a step cut does not
always cause a slowdown. This observation comes from one seed and is exploratory. It is the reason we designed a direct
causal test (Section 4.4).

## 3. Experimental design

### 3.1 Model, algorithm and tasks

We trained Qwen3-1.7B with GRPO (group relative policy optimization). For each problem, the model samples a *group* of
16 answers. Each answer earns a reward of 1 if correct and 0 otherwise. Its *advantage* is its reward minus the group
mean, divided by the group's standard deviation. A group in which every answer is right, or every answer is wrong, has
zero advantage and gives no gradient. Only *mixed* groups carry a learning signal. This matters for the mechanism: on
hard problems, most groups are all wrong.

The loss follows PPO. Each token's term is weighted by its advantage and by its *importance ratio*: the token's
probability under the current weights divided by its probability when the answer was sampled. A *ratio clip* stops the
gradient once this ratio has moved more than 0.2 away from 1 in the direction the update favors. It does not stop a
ratio that grows on a token of a wrong answer, so one such token can produce a very large gradient. The loss averages
the token terms within each answer and is divided by a fixed constant, so that a group's gradient has the same scale
whether one task or two are trained.

Each optimizer step trains on one hard-math group and, in joint training, one puzzle group. The optimizer is AdamW with
learning rate 2×10⁻⁶, β1 = 0.9, β2 = 0.999, ε = 10⁻⁸ and no weight decay. A *gradient clip* rescales the gradient
whenever its norm exceeds 1.0. Adam's state is kept in 32-bit precision. Answers are capped at 8,192 tokens, and a
truncated answer earns no reward. Runs last 48 rounds; the core setups of seeds 2–4 and the learning-rate-cut runs
continue to round 64.

The tasks are:

- **Hard math:** 32 training problems from Omni-MATH, a set of olympiad-level problems, which the base model solves
  2.3% of the time. The model revisits each problem every 8 rounds. A disjoint set of 32 held-out problems has the same
  difficulty.
- **Easy word puzzles:** 64 training puzzles (word sorting, letter jumbles and spelling words backward), which the base
  model solves 41% of the time, and 64 held-out puzzles.
- **Hard word puzzles:** made for this study from the same generators at harder settings. From 2,611 candidates we kept
  those the base model solved 3 to 5 times in 64 attempts (about 6%). This gave 64 training and 64 held-out puzzles. We
  checked the grader by hand on 24 answers per puzzle type.
- **A MATH-500 subset:** 100 problems of ordinary difficulty, which the base model solves 76.0% of the time. It checks
  that general math is not damaged.

### 3.2 Training setups

Each setup answers one question. Within a seed, every setup sees the same hard-math problems in the same order, with
the same sampling seeds.

| Setup | What changes | Question it answers | Seeds |
|---|---|---|---|
| Hard math alone | hard math only, one Adam state | the reference: how fast does hard math learn alone? | 2–6 |
| Shared state | hard math and easy puzzles, one Adam state | do the puzzles slow hard math and cut its step? | 2–6 |
| Separate states | hard math and easy puzzles, one Adam state and one gradient clip per task | does removing the shared state repair the slowdown? | 2–6 |
| Learning-rate cut | hard math only; learning rate cut each round to match the shared-state run's hard-math step | is the step cut alone enough to slow learning? | 2, 3 |
| Halved or doubled learning rate | hard math only; learning rate × ½ or × 2 | how does learning depend on step size? | 2 |
| Skip empty steps | hard math only; no optimizer step without a hard-math gradient | do Adam's momentum steps between gradients matter? | 2 |
| Short memory | β2 = 0.95, for hard math alone and for the shared state | does a shorter memory lift the cut? | 2 |
| No clipping | shared state without a gradient clip (12 rounds) | is clipping needed for the cut? | 2 |
| One task per step | shared state; each optimizer step sees one task (8 steps per round at half the learning rate; 12 rounds) | is sharing an optimizer step needed for the cut? | 2 |
| Hard-puzzle companion | shared state and separate states, with hard puzzles | does a companion that stays hard cut more? | 2, 3 |
| Puzzles alone | easy or hard puzzles only | the reference for puzzle learning | 2 |

The first three rows are the *core setups*.

### 3.3 Measurements

**The hard-math step.** We measure the size (L2 norm over all 1.72 billion weights) of the part of each update that
comes from hard-math gradients. With a shared state, we keep a separate running momentum of the hard-math gradients
alone and divide it by Adam's √v̂ + ε; the puzzle part is the rest of the update. With separate states, each task's part
is simply the update of its own state. We report the step relative to hard math alone in the same seed and rounds, in
three forms:

- the **block ratio** sums the hard-math step over all 32 optimizer steps of a block. It counts both how far each
  optimizer step moves and how many steps move. The law predicts this quantity.
- the **per-gradient ratio** averages the hard-math step only over optimizer steps that carry a hard-math gradient. It
  measures how far each learning signal moves the weights, regardless of how many signals a run happens to receive.
- **movement per gradient** divides the hard-math step summed over a block by the number of optimizer steps in the
  block that carried a hard-math gradient. Unlike the per-gradient ratio, it credits each gradient with the
  momentum-only optimizer steps that follow it. Like it, it removes the effect of how many gradients a run receives.

**Adam's first step.** At the first optimizer step, v̂ equals the squared gradient exactly, so every weight moves by
±lr. Where the two tasks' gradients nearly cancel in a weight, the split gives both parts large and opposite values.
This inflates the measured ratio in the first block. We therefore exclude the first optimizer step from all ratios,
except in two pre-registered tests that kept it (Sections 4.2 and 4.8).

**Other measurements.** Each round also records success per task, each task's gradient norm before and after clipping,
the hard-math share, and answer lengths. Held-out sets are evaluated every 8 rounds with 8 attempts per problem. At the
end, the final weights were re-evaluated with 64 attempts per held-out problem and 32 per training problem.

**Two kinds of interval.** Held-out comparisons use two 95% intervals. The *same-runs interval* resamples problems and
holds the seeds fixed; it asks whether these particular runs differ on these problems. The *general interval* also
accounts for the spread between seeds; it asks whether other training runs of the same setups would show the gap.

**What we do not use.** We also logged the model's log-likelihood of stored correct solutions. This likelihood falls as
the model's answer style moves away from the base model's, even while the model learns: it fell by 0.04 to 0.18 over 48
rounds for hard math alone. We therefore do not use it as evidence of learning.

### 3.4 Pre-registration and how results are judged

Before the runs, we wrote down seven hypotheses. Each had a decisive test on step size and a condition that would
refute it; all but the last also had a supporting test on training success:

1. **Step law:** with a shared state, the hard-math step equals its solo step times √(hard-math share).
2. **Sufficiency:** the step cut alone produces the slowdown.
3. **Repair:** separate states remove the slowdown.
4. **Memory:** the cut persists after the puzzles are mostly solved, because the second moment has a long memory.
5. **Hard companion:** a companion that is never solved suppresses hard math for the whole run.
6. **Momentum boost:** alone, Adam gives a rarely rewarded task extra movement by stepping on its momentum between
   gradients.
7. **Neither clipping nor shared steps:** neither the gradient clip nor sharing an optimizer step between tasks is
   needed for the cut.

A hypothesis is *supported* when its test is met, *refuted* when its refutation condition is met, and *undecided* in
between. A run is *invalid* for a test when it fails a validity check that the test requires before success may be
judged. Where a test was applied to both the pre-registered and the added seeds (the step law), we call it *confirmed*
in the pre-registered seeds and *supported* in the added ones. *Exploratory* marks a result from one seed or from an analysis chosen after seeing the data. We report every
verdict as the rule gives it, even where the success numbers agree with our account.

The tests use seeds 2–4 and the *test window*, rounds 33–48. During the study we added a second window (rounds 49–64),
seeds 5 and 6 of the core setups, the halved- and doubled-learning-rate runs, the held-out re-evaluation of the final
weights, an analysis of seed 4, and diagnostics from an independent audit. Seeds 5 and 6 were analyzed with a rule
written before they ran: report each seed and the mean difference, with no pooled test. They are reported beside the
pre-registered tests, not inside them.

Seed-to-seed spread is large in this regime. Within each core setup, two seeds differed by up to 9.3 points of
hard-math training success in the test window. Some tests compare a difference against this *noise floor*. Our own
claim that the easy-puzzle slowdown is real rests instead on its consistency across seeds.

## 4. Results

### 4.1 With a shared state, easy puzzles stall hard-math learning

In the test window, hard-math training success with a shared state was 3.6–5.9% across the five seeds. This is close to
the base model's 2.3%. Hard math alone reached 9.7–14.5%. The gap was 6.1 to 8.6 points in every seed (Figure 3). In
seeds 2–4, which continued to round 64, the gap widened to 9.2–14.8 points in rounds 49–64. Within 64 rounds, the
slowdown is therefore a stall, not a short delay. Section 4.10 describes what happens after round 64.

<img src="figures/paper/fig05_core_success.png" alt="Figure 3" width="59%">

*Figure 3. With a shared state, hard math stays near the base model; with separate states, it learns like hard math
alone. Hard-math training success over 48 rounds (bold: mean of seeds 2–6; thin: individual seeds; 8-round moving
average). The shaded test window, rounds 33–48, is where the pre-registered tests are evaluated.*

### 4.2 The shared state cuts the hard-math step

With a shared state, the block ratio was 0.13–0.38 in every block of every seed (Figure 4). The per-gradient ratio was
about a quarter (0.21–0.26). With separate states, the per-gradient ratio was 0.86–1.07 in every seed: the step was
restored.

<img src="figures/paper/fig07_hard_step.png" alt="Figure 4" width="59%">

*Figure 4. The shared state cuts the hard-math step to a fraction of its size alone; separate states restore it. Size
of the hard-math part of the update per round (bold: mean of seeds 2–6; thin: seeds; 4-round moving average; round 1
omitted because of Adam's first step).*

The hard-math share explains the size of the cut. With easy puzzles, hard math contributed less than 1% of the squared
gradient in the first rounds and about 4% by round 48, so √(share) was about 0.05–0.2. Two things keep the share small:

- **Smaller gradients.** Before clipping, hard-math gradients were five to seven times smaller than puzzle gradients
  (median norm 0.44–0.49 against 2.63–3.26). Puzzle gradients were above the clipping threshold; hard-math gradients
  were below it.
- **Fewer gradients.** Hard math had a gradient on only 36–41% of optimizer steps, the puzzles on 82–84%, because most
  groups of 16 hard-math answers are all wrong.

Why hard-math gradients are smaller is not established. Hard-math answers are about ten times longer than puzzle answers
(2,300–3,500 tokens against 210–420), and the loss averages token terms within each answer. If the token terms of a
long answer point in different directions, averaging them shrinks the gradient. But a study of multi-task GRPO found no
relation between answer length and gradient size (Section 6.2), so this explanation remains a hypothesis.

*Verdict on the step law.* The pre-registered test kept Adam's first step. In each seed, the block ratio had to stay at
or below 0.5 in every block and within a factor of two of √(share) in at least five of six blocks. The test was met,
and the hypothesis **confirmed**, in the pre-registered seeds 2 and 4; it was also met in the added seed 5
(**supported**). In seeds 3 and 6, one block failed only because of the first-step artifact, so those seeds are
**undecided**.

### 4.3 How well the square-root law holds

We tested the law against every run that logged the update split, in this study and the earlier one. This gives 90
shared-state blocks and 48 separate-state blocks; blocks have 8 rounds, except the last block of each 12-round run,
which has 4. The shared-state blocks cover three companions: easy puzzles (the five
core seeds, the short-memory, no-clipping and one-task-per-step runs, and the earlier study's run), hard puzzles (two
seeds) and related math (the earlier study).

The predicted ratio spans a tenfold range, from 0.05 to 0.55, and the measured block ratios follow it: 0.11–0.51 with
easy puzzles, 0.21–0.47 with hard puzzles and 0.39–0.57 with related math. The measured step was within a factor of two
of the prediction in 87 of the 90 shared-state blocks, or 85 of 90 if Adam's first step is included (Figure 5). All 48
separate-state blocks lay between 0.72 and 1.34, against a prediction of 1. The law therefore captures the scale of the
cut across companions. Four observations show where it is less exact.

- **It overstates the cut with easy puzzles.** With easy puzzles the measured step is about a third larger than
  predicted (median ratio of measured to predicted 1.27–1.60 per run). With hard puzzles and related math the
  prediction is close (1.06–1.15 and 0.94). Computing the prediction layer by layer changes it by only 1–6%, so the gap
  does not come from differences between layers. It may come from differences within layers, for example if puzzle
  gradients concentrate in weights that hard math barely uses. This is untested.
- **The three misses are where the prediction is smallest.** Two are the first blocks of the shared state in seeds 4
  and 6, where the measured step is 2.46 and 2.47 times the prediction. The third is rounds 9–12 of the short run
  without clipping (2.03 times). Excluding the first four optimizer steps instead of only the first brings the two first
  blocks within a factor of two; we made that choice after seeing the data.
- **The evidence is strongest across runs.** Within a run, the step and the prediction correlate across blocks at
  0.58–0.98 in nine of ten runs. Part of this comes only from both rising during training: correlating the changes from
  block to block gives −0.19 to 0.91. The tenfold spread of predictions between runs is the stronger test.
- **A short memory calls for a recent share.** Our share weighs all past optimizer steps equally. With β2 = 0.95, the
  second moment remembers only about 20 steps, so a *memory-weighted share*, which weighs each step's squared gradient
  by how much of it the second moment still holds, should fit better. It does, slightly: the measured step exceeds it by 9–55%, against 14–72% for the standard share.

The law also assumes nearly perpendicular, unrelated gradients. On optimizer steps where both tasks had a gradient, the
cosine between the two gradients had a median magnitude of 0.014–0.020 and a 90th percentile of at most 0.046. This is
far from conflict, although 600–800 times larger than the cosine between two random directions in 1.7 billion
dimensions. So the gradients are not fully unrelated. But their signed cosine averages near zero, so the cross term
still averages out over many optimizer steps, as the law requires.

<img src="figures/paper/fig21_law.png" alt="Figure 5" width="59%">

*Figure 5. Across a tenfold range, the measured step follows the square-root law, mostly from above. Measured block
ratio against the predicted √(share), for every run that logged the update split, with Adam's first step excluded.
Separate-state runs are plotted at a prediction of 1. Dashed line: equality; grey band: a factor of two either way.*

### 4.4 The step cut alone is enough to stall learning

In the shared-state runs, a smaller step and slower learning occur together. But the puzzles might slow hard math in
other ways too. To test whether the smaller step is *sufficient*, we trained hard math alone, with no puzzles, and cut
its learning rate round by round so that its hard-math step matched the shared-state run of the same seed. The
multiplier for each round was the shared-state run's hard-math update divided by that of hard math alone, averaged over
five rounds and bounded between 0.05 and 1.5.

The pre-registered rule had a validity check and a success test. The run was *valid* if its hard-math step stayed
within 15% of the shared-state run's in every block. The hypothesis was *supported* if its success then fell within the
noise floor of the shared-state run's success, and *refuted* if it was above or below by more than the floor in every
seed.

In both seeds tested, the learning-rate cut stalled like the shared-state run, within 1.2 points in all three runs
(Figure 6). It also wrote short answers like the shared-state run (2,200–2,500 tokens, against 2,100–2,600, in seed 2,
rounds 41–64), although it never saw a puzzle. The short answers come from the small step, not from the puzzles.

<img src="figures/paper/fig10_lr_cut.png" alt="Figure 6" width="85%">

*Figure 6. Hard math alone, with its learning rate cut to the shared-state step, stalls like the shared-state run
without any puzzles. Hard-math training success (left: seed 2, with the rerun; right: seed 3; 8-round moving average).*

Seed 3 passed the validity check, and in the test window its cut run averaged 0.6 points below the shared-state run, so
the hypothesis is **supported**. Seed 2 is formally **invalid**. Its first run fell outside the 15% band in one block
(ratio 0.72), because by chance only 7 of its optimizer steps in that block carried a hard-math gradient, against 9 in
the shared-state run. The one rerun the protocol allowed corrected the multipliers but overshot in the same block
(1.21): it could fix the learning rate, but not how many optimizer steps happened to carry a gradient. Both seed-2 runs
nonetheless tracked the shared-state run.

One limit applies. Success in all these runs stays near the base model's level, so the test shows that the cut is enough
to produce a stall. It does not show that nothing else contributes.

### 4.5 Learning depends on the step taken when a gradient arrives

How large a cut stalls learning? In one seed, we placed the standard learning rate on a dose-response curve (Figure 7).
Halving the learning rate stalled hard math: 3.8% training success in the test window, against 9.7% at the standard
rate and 2.7% for the learning-rate cut. Doubling it gained nothing (8.1%) and cost 9 points on MATH-500 at round 48
(69.8% against 78.8%). The standard rate was the best of the three.

<img src="figures/paper/fig12_dose_response.png" alt="Figure 7" width="59%">

*Figure 7. Cutting the per-gradient step to a half or less stalls learning, and doubling it gains nothing (seed 2).
Hard-math training success in the test window against the per-gradient ratio (log scale). The run that skips empty
optimizer steps keeps its per-gradient step (0.95) and learns.*

The run that skipped empty optimizer steps separates two meanings of "how much the weights move". Even alone, Adam moves
the weights on optimizer steps without a gradient, through its momentum. Skipping those steps roughly halved the summed
hard-math update over 48 rounds (1.81 against 3.45) and moved the weights about 30% less far from the base model
(distance 0.75 against 1.07). Yet the per-gradient ratio stayed at 0.95, and learning barely changed (8.5% against
9.7%). What matters for learning is the size of the step when a gradient arrives, not the total distance the weights
travel.

This run also tested the momentum-boost hypothesis. Its measure is the movement per gradient (Section 3.3), which
credits each gradient with the momentum-only optimizer steps that follow it. Skipping empty steps lowered this measure
in all six blocks, so the hypothesis is **supported** on
step size: Adam's momentum steps do give a rarely rewarded task extra movement. The extra movement did not, however,
produce clearly more learning; that supporting result is exploratory.

The threshold is not sharp. The earlier study's related-math run had its step cut to about 0.45 without a slowdown,
while a halved learning rate stalled hard math here. The two runs differ in seed, in length (128 against 48 rounds) and
in companion, and related math may itself help hard math. The tension is unresolved. All results in this section come
from one seed and are exploratory.

### 4.6 Separate states restore the step and, on average, the learning

Separate states restored the hard-math step in every seed (Figure 4). Over the five seeds, hard-math training success in
the test window averaged 13.1% with separate states, 11.9% for hard math alone and 4.6% with a shared state (Figure 3).
Every shared-state run was below every run of the other two setups.

We measure the repair by *recovery*: the fraction of the gap between hard math alone and the shared state that separate
states closed. A recovery of 1 means separate states matched hard math alone; above 1, they beat it. Because the gap is
only 6–9 points, recovery swings widely with seed noise. It was 2.19, 1.02, 0.33, 1.33 and 1.13 in seeds 2 to 6. In
seed 2, separate states beat hard math alone by 7.2 points. A doubled learning rate gained nothing (Section 4.5), so a
larger step cannot explain this; we read it as seed-to-seed variation. Seed 4 lagged. The logs trace part of its lag to
chance: learning in every run is carried by a few problems that take off at unpredictable times, and in seed 4 a
gradient spike knocked back the problem that separate states were beginning to learn. Appendix B gives the details;
that account is exploratory.

Compared with the shared state, separate states cost neither the puzzles nor general math. Easy-puzzle training success
was at the level of the shared state (80.6–86.5% against 80.7–86.4% in seeds 2–4), below easy puzzles
trained alone (88.8%, seed 2 only; see the puzzle condition below). On MATH-500 at round 48, separate states scored 81.8% in seed 2 and 78.8% in seed 3.
The shared state scored 77.0% and 74.8%, and hard math alone 78.8% and 76.3%.

*Verdict on the repair.* The rule had three conditions, and the verdict is **undecided** in both windows:

- **Success:** at least two of three seeds recover at least 0.8 of the gap. Met, in seeds 2 and 3.
- **Validity:** the separate-state block ratio stays within 0.8–1.25 in at least five of six blocks. Failed: only four
  of six blocks were in the band in seed 2, and three of six in seed 3. The misses follow how many optimizer steps
  happened to carry a hard-math gradient, not the movement per gradient. In seed 3, block 5, separate states had 15
  gradient-carrying steps against 22 for hard math alone, while their movement per gradient was 1.10 times that of
  hard math alone.
- **Puzzles:** easy-puzzle training success within 5 points of easy puzzles alone. Failed in seed 2 (8.2 points below)
  and seed 3 (7.0 below); met in seed 4 (2.2 below). Puzzles alone ran only in seed 2, so for seeds 3 and 4 this
  comparison crosses seeds. On held-out easy puzzles at round 48, separate states were within 5 points of puzzles alone
  or above them in all three seeds (−0.4, +5.1 and +7.0 points).

In the second window, recovery was 1.32, 0.67 and −0.16 in seeds 2–4, again undecided.

We checked two other explanations of the repair:

- **Answer length.** Shared-state answers stay short (2,300–2,700 tokens) and are almost never truncated. The setups
  that learn write longer answers and lose up to a fifth of them to the token cap. Counting only answers that were not
  truncated raises their success (separate states in seed 2, for example, from 16.9% to 19.9%) but does not change the
  order of the setup means. The cap penalizes the setups that learn; it does not create the gap.
- **Total step size.** Separate states take a total step about 1.4 times larger than the shared state: the summed update
  over 48 rounds is 4.7–5.0 against 3.3–3.9. The puzzle part is nearly the same in both (3.13–3.24 against 3.15–3.69),
  so the extra total step is the restored hard-math step itself.

One confound remains. Separate states also clip each task's gradient separately, and these runs cannot separate the
effect of the clip from the effect of the state.

### 4.7 What the mechanism needs, and what it does not

Three planned runs, each in one seed, tested which parts of the setup the cut depends on.

**A shorter memory does not lift the cut.** If the cut persisted only because *v* remembers old puzzle gradients, a
shorter memory should lift it once the puzzles are learned. With β2 = 0.95, which forgets within about 20 optimizer
steps, the hard-math step stayed at 0.15–0.35 of its solo size, as with the standard setting. The slowdown was also
unchanged: the gap to hard math alone was 5.96 points with β2 = 0.95 and 6.06 with the standard setting. The reason is
that easy puzzles keep producing mixed groups until about 90% success, and so keep sending gradients: in seed 2 they had
a gradient on 22 to 32 of the 32 optimizer steps of every block. The memory hypothesis is **undecided**. Its test needs
blocks in which easy-puzzle success exceeds 85%, and within 48 rounds the highest block reached 84.8%.

**Neither clipping nor shared steps are needed.** Without gradient clipping, the cut was stronger: the block ratio was
0.11 in rounds 1–8 and 0.22 in rounds 9–12, against 0.15 and 0.24 with clipping. With one task per optimizer step, the
cut was weaker but still large (0.20 and 0.37). The shared second moment carries the puzzles' squared gradients into the
hard-math steps even when the two tasks never share an optimizer step. This hypothesis is **supported** (it had no
success test).

**How the simulation's predictions fared.** The predictions of Section 2.2 mostly held:

- the shared state cut the per-gradient step to about a quarter, in line with the simulation's quarter of the solo rate;
- removing the clip made the cut stronger, as predicted;
- one task per step weakened the cut more than predicted, but the cut stayed large;
- a shorter memory did not help, as predicted;
- separate states restored the step, as predicted;
- equal gradient sizes, and separate states that step only on gradients, were not tested. The nearest real test, hard
  math alone with empty optimizer steps skipped, halved the summed update but barely changed learning.

### 4.8 A harder companion cuts less

Would a companion that stays hard keep cutting the step for the whole run? The hard puzzles were meant to stay
unsolved, so that their gradients would stay large. That premise failed. Trained alone, the hard puzzles went from 9%
training success in the first block to 58% in the last (55.1% in the test window), and their gradients shrank as they
were learned.

With hard puzzles as the companion, hard math held a larger share of the squared gradient (7–10%), and the per-gradient
cut was milder (0.29–0.36). Hard math slowed by 3.9 and 5.8 points in the two seeds. Separate states again restored the
step (per-gradient ratio 0.95–1.00) and most of the learning. The same mechanism therefore acts, more weakly.

The hard-companion hypothesis is **undecided**, with a different condition failing in each seed. In seed 2, the first
block's ratio with Adam's first step included (0.57) was above the limit of 0.5, and the slowdown of 3.9 points was
below the noise floor of 9.3. In seed 3, hard-puzzle training success was 6.4 points below hard puzzles alone, beyond
the limit of 5; this comparison crosses seeds, because puzzles alone ran only in seed 2.

### 4.9 Held-out problems show no clear effect

All the effects above are on the training problems. Training success measures how well the model fits 32 problems that
it revisits every 8 rounds. Held-out pass@1 measures whether the gains carry over to unseen problems of the same kind.
The pre-registered tests were defined on step size and training success, so held-out results neither confirm nor refute
the mechanism. A separate rule, written before the final re-evaluation, classified each held-out difference in one of
three ways:

- a **gain**: a mean of at least 1.5 points, a same-runs interval that excludes zero, and at least four of five seeds
  positive;
- **no measurable difference**: a same-runs interval that includes zero;
- **unresolved**: anything else.

At the final weights (round 64 for seeds 2–4, round 48 for seeds 5–6), the differences on the training problems were
large and clear. Hard math alone beat the shared state by 9.7 points, and separate states beat it by 9.6 points; both
same-runs intervals run from about +5 to about +15 points. On the 32 held-out problems, the differences nearly vanished
(Figure 8):

- **The slowdown** (hard math alone minus shared state) averaged +1.3 points but was positive in only two of five seeds.
  Its same-runs interval excludes zero (+0.6 to +2.1), but its general interval does not (−0.3 to +3.1). The rule calls
  this **unresolved**: the slowdown is not clearly measurable on unseen problems.
- **The repair** (separate states minus shared state) averaged +0.7 points; its same-runs interval is −0.02 to +1.50 and
  its general interval −1.0 to +2.6. The rule calls this **no measurable difference**. With no clear held-out deficit,
  this is neither a repair nor a failure to repair.

The routine evaluations every 8 rounds tell the same story: all setups stay within a few points of the base model. The
hard-puzzle runs show the same pattern. Separate states led the shared state by 8.6 points on the training problems
(same-runs interval +4.0 to +14.1) and by 0.3 points on held-out problems (−0.9 to +1.7).

<img src="figures/paper/fig22_final_weights.png" alt="Figure 8" width="85%">

*Figure 8. Large gaps on the training problems almost vanish on held-out problems. Final weights of the core setups,
re-evaluated (seeds 2–6). Left: the 32 training problems, 32 attempts each. Right: the 32 held-out problems, 64 attempts
each. Faint points: seeds; large points: means with same-runs 95% intervals.*

**Power.** With 32 problems, 64 attempts each and five seeds, the smallest difference this design detects with 80%
power is about 1.1 points for the same runs, and 2.5–3.4 points in general. Effects as large as the training-set gaps,
about 10 points, would have been obvious. Effects of 1–2 points, the size observed, cannot be told apart from zero. Most
of the uncertainty comes from problems and seeds, not from the number of attempts. The extension in Appendix A used ten
times more held-out problems but only two seeds, so it could detect only gaps of about 3.7 points or more. It found
none.

### 4.10 Beyond 64 rounds

The extension in Appendix A continued seeds 2 and 3 of the core setups to round 128. The shared state kept the
hard-math step cut throughout, to less than half of its size alone on average. Yet the training-set slowdown shrank
instead of growing: the shared-state run overtook hard math alone in seed 2 and closed about a third of the gap in seed
3. The stall of Section 4.1 therefore holds for the first 64 rounds only. A rescue run that switched the shared-state
run to separate states at round 64 could not test whether the slowdown is reversible, because its new states copied the
puzzles' large second moment.

### 4.11 Summary of the pre-registered verdicts

| Hypothesis | Verdict | Seeds | Main evidence |
|---|---|---|---|
| Step law | confirmed in seeds 2 and 4; supported in added seed 5; undecided in seeds 3 and 6 (first-step artifact) | 3, plus 2 added | block ratio 0.13–0.38; within 2× of the law in 87 of 90 blocks |
| Sufficiency | supported in seed 3; seed 2 consistent but invalid | 2 | learning-rate cut within 1.2 points of the shared state |
| Repair | undecided in both windows (validity check and puzzle condition fail) | 3, plus 2 added | step restored in all seeds; success 13.1% (separate) vs 11.9% (alone) vs 4.6% (shared) over five seeds |
| Memory | undecided (puzzle success never passed 85%) | 1 | β2 = 0.95 gives the same cut |
| Hard companion | undecided (seed 2: first-block ratio and noise floor; seed 3: puzzle condition) | 2 | per-gradient cut to about 0.3; slowdown of 3.9 and 5.8 points |
| Momentum boost | supported on step size | 1 | half the summed update, similar learning |
| Neither clipping nor shared steps | supported | 1 | cut 0.11–0.22 without clipping; 0.20–0.37 with one task per step |

## 5. Discussion

### 5.1 What the study establishes

Under Adam, two tasks with nearly perpendicular gradients are coupled through the shared per-weight divisor. The task
with the smaller summed squared gradient takes a step cut by about the square root of its share. In sparse-reward GRPO
on hard problems, both inputs to the share work against the hard task. Its gradients are smaller, and it receives them
less often, because most of its groups are all wrong. A companion with larger and more frequent gradients therefore cuts
the hard-math step to about a quarter.

Within the first 64 rounds, that cut was enough to stall learning: an equally small step, with no puzzles present,
stalled in the same way. Within 48 rounds the cut did not fade as the easy puzzles were learned, because a companion
below about 90% success still produces mixed groups on most optimizer steps. It persisted even after round 64, when
the puzzles had reached 95–96% success. Separate states removed the cut in every seed and, on
average over five seeds, restored learning on the training problems.

The size of the cut does not, however, fix the size of the learning loss. A cut to about 0.45 with related math as the
companion did not slow learning at all. And after round 64 the shared-state run caught up, fully in one seed and partly in the other, although its step
stayed cut.
The logs suggest, without showing cause, two things that changed together: as the shared-state run solved more hard
problems, more of its optimizer steps carried a hard-math gradient, while hard math alone levelled off.

Learning in this regime is carried by a few problems that take off at unpredictable times, so seed-to-seed spread is
large and single-seed comparisons mislead. Finally, every clear effect here is on the training problems. On unseen
problems the slowdown was not clearly measurable.

### 5.2 Practical implications for multi-task GRPO

The evidence ranks the optimizer choices as follows.

1. **Separate second moments per task, or per reward source.** Tested: this restores the hard-math step in every seed
   and training-set learning on average. It costs one extra pair of Adam moments, 13.8 GB in 32-bit precision for this
   model.
2. **Monitor the per-gradient step, not the summed update.** Tested in one seed. Halving the learning rate stalled
   learning, while skipping empty optimizer steps halved the summed update without harm. A mechanism that shrinks one
   task's per-gradient step by half or more risks a stall, although the related-math run shows that such a cut does not
   always cause one.
3. **Clip each task's gradient separately, not with one global clip.** Tested only as part of separate states. The
   global clip does not cause the cut, and removing it makes the cut stronger.
4. **A shorter second-moment memory.** Tested in one seed: no benefit while the companion keeps producing gradients.
5. **Stepping only when a gradient arrives.** Tested in one seed: halves the summed update with learning about
   unchanged.
6. **Equal gradient sizes across tasks, or a different loss average.** Predicted only. In the simulation, equal
   gradient sizes removed the cut under one shared state. Averaging the loss over all tokens instead of within each
   answer gives long answers more weight and should raise hard math's share; this was not tested.

### 5.3 Limitations

- **Scope.** One model (Qwen3-1.7B) and one optimizer setting, apart from one short-memory run. Two puzzle companions,
  plus related math from the earlier study.
- **Seeds and length.** Five seeds for the core comparison, of which three entered the pre-registered tests; one or two
  seeds elsewhere; no pooled tests. Runs lasted 48–64 rounds, and two seeds per core setup were extended to 128.
- **Strict validity checks.** The validity checks were stricter than the natural variation in how many optimizer steps
  carry a hard-math gradient. That is why the learning-rate cut in seed 2 is invalid; the repair test failed this check
  and also its puzzle condition, in two seeds. The success numbers agree with the account, but we keep the rules'
  verdicts.
- **Training fit, not general ability.** Training success measures fit to 32 revisited problems. The held-out
  comparison measures ability, but it is underpowered.
- **Truncation.** Answers longer than 8,192 tokens earn nothing, which penalizes the setups that learn. By round 128, up
  to 40% of one run's held-out answers were truncated.
- **Floor effect.** In the stalled runs, success stays near the base model's level. The sufficiency test therefore shows
  that the cut produces a stall, not that nothing else contributes.
- **Exploratory analyses.** The law's offset, the dose response, the seed-4 account, the audit's diagnostics and the
  analysis of the late catch-up were chosen after seeing the data.

### 5.4 Open questions

1. **Does the coupling affect generalization?** About nine seeds per setup would detect a 2-point held-out gap.
2. **Is the slowdown reversible?** A rescue that starts the hard-math second moment from hard-math gradients only, not
   from a copy of the shared state, would test it.
3. **Why is the step about a third larger than the law predicts with easy puzzles?**
4. **When does a step cut cause a slowdown?** A cut to about 0.45 did not stall the related-math run, a halved learning
   rate stalled hard math alone, and the shared-state run caught up after round 64 (fully in one seed, partly in the other) with its step still cut.
5. **How much of the repair comes from the separate second moment, and how much from the separate clip?** A run with
   separate states and one global clip would tell.
6. **Would a loss that also bounds the importance ratio of wrong-answer tokens** prevent gradient spikes like the one
   in seed 4?

## 6. Related work

This study touches four lines of work: adaptive optimizers in multi-task learning; gradient imbalance and interference
in multi-task reinforcement learning of language models; the slowing of hard problems by easy ones; and the way GRPO
averages its loss. We read each paper in part, from its arXiv full text, and report only what we read.

### 6.1 A shared adaptive optimizer in supervised multi-task learning

**AdaTask** (Yang et al., AAAI 2023) identifies the same mechanism in supervised multi-task learning. When tasks share
parameters and an adaptive optimizer such as AdaGrad, RMSProp or Adam, they also share its accumulated squared
gradients. The authors argue that a task with larger accumulated squared gradients "would dominate both the overall
accumulative gradients and the learning rate", so that another task trained jointly receives a much smaller learning
rate than alone and "may be optimized much slower". Their fix keeps a separate accumulator per task for every shared
parameter. For Adam it also keeps a separate first moment per task, and the update is the sum of the per-task updates.
Their evidence comes from a synthetic two-task regression, depth estimation and segmentation on CityScapes, and two
recommendation datasets, with three seeds each. On CityScapes, for example, the dominated depth task's absolute error
fell from 0.0152 to 0.0128.

Our separate-state setup is AdaTask's Adam variant with a per-task gradient clip added; the fix is theirs. AdaTask gives
no quantitative law for how much a task's step shrinks, and it has no reinforcement-learning or language-model
experiments. This study adds the measurement of the mechanism in GRPO on a language model, a square-root law tested
block by block, and a causal test showing that the step cut alone reproduces the stall.

### 6.2 Gradient imbalance and interference in multi-task RL post-training

**Imbalanced gradients** (Wu et al.) measures how gradient sizes differ between tasks in multi-task GRPO. With
Qwen2.5-3B, Qwen2.5-7B and Llama-3.2-3B trained on math, code, Countdown, FinQA and arithmetic tasks, sampled
uniformly, the average squared gradient norm differs between tasks by up to 33 times. The authors show that these
differences "cannot be attributed to differences in learning gains", and that sampling tasks in proportion to gradient
size does not help on average. Within a task, the gradient norm tracks the advantage. Across tasks, they find no
meaningful relation with prompt or answer length, and conclude that the imbalance likely comes from inherent
differences between tasks. They read the imbalance in plain-gradient terms: a task with larger gradients is
"effectively trained as if its learning rate were 5.7× higher". The text we read does not discuss Adam's state.

Under a shared Adam state, our law gives the converse reading. The large-gradient task does not mainly gain a larger
learning rate; it shrinks the other tasks' steps. A task with 33 times smaller squared gradients, arriving as often,
would keep about √(1/34) ≈ 0.17 of its step. Their finding on length also weakens our length explanation of why
hard-math gradients are small (Section 4.2).

**SFT conflicts, RL coexists** (Zhu et al.) compares how tasks interfere under supervised fine-tuning and under
reinforcement learning. With GRPO on DeepSeek-R1-Distill-Qwen-1.5B and math, science, logic and code tasks, the cosine
between task gradients averages about 10⁻⁵ under RL, against 10⁻¹ to 1 under supervised fine-tuning. The authors also
prove that the interference between two tasks under RL is bounded by the product of their within-group reward
variances: "interference in RL is variance-limited". Their conclusion, as the title says, is that RL tasks largely
coexist where supervised tasks conflict. Their remedy for the remaining interference trains tasks separately and merges
the weight changes.

Our results qualify that conclusion. Their measure of interference uses raw gradients, and the parts we read never
mention Adam. Our task gradients are also nearly perpendicular (median cosine magnitude about 0.02), yet the tasks
couple strongly through the shared second moment, which a cosine-based measure cannot see. Training tasks separately and
merging also separates their optimizer states, a confound the parts we read do not discuss.

**Multi-Task GRPO** (Ramesh et al.) reports that joint GRPO "often leads to imbalanced outcomes, with some tasks
dominating optimization while others stagnate". The authors explain the imbalance by unequal rates of zero-gradient
prompts: the task that produces informative gradients more often "will contribute disproportionately to parameter
updates". Their method reweights tasks toward the worst-performing one and uses a sampler that keeps the intended task
ratio after zero-gradient groups are filtered out. With Qwen-2.5-3B on Countdown, Zebra and ARC puzzles, they report
that worst-task accuracy rises by 16% over GRPO and by 6% over DAPO in a nine-task setting.

Their explanation is one of the two inputs to our hard-math share: how often a task's gradients arrive. Our mechanism
adds the second input, gradient size, and acts even when tasks have equal loss weights. It also predicts a limit on
reweighting: multiplying a task's loss by *z* multiplies its squared gradients by *z*², so under a shared Adam state
reweighting acts on the step only through the square root of the share. We did not test this prediction.

### 6.3 Easy problems that slow hard ones

**Ray interference** (Schaul et al., 2019) explains learning plateaus in deep reinforcement learning by two ingredients
acting together. First, the components of the objective interfere negatively. Second, performance is coupled to
learning progress, as in on-policy learning, where "improvement in one component forces learning to stall or regress
for the other components". The evidence is analytical and comes from small contextual bandits; plateaus in deep RL, such
as on Atari games, are proposed as a hypothesis. Interference is defined as a negative cosine between raw gradients, and
the optimizer is not analyzed.

Our mechanism needs no negative cosine. The two mechanisms can act together, however. The on-policy coupling is present
in our runs too: a stalled task produces fewer mixed groups, and so fewer gradients, which in turn lowers its share of
the second moment.

**POPE** (Qu et al., 2026) studies the same phenomenon within one domain. On Qwen3-4B-Instruct with GRPO, adding easy
problems to hard ones lowers pass@1 on the hard set from 13.55% to 8.22% and pass@16 from 32.89% to 23.81%. The authors
attribute this to ray interference: "optimization focuses on already-solvable problems in a way that actively inhibits
progress on harder ones". Their fix guides exploration on hard problems with prefixes of reference solutions. The paper
does not discuss the optimizer or per-task gradient sizes. Whether part of its effect is a shared-state step cut is not
known. Its easy problems are math, which resembles our related-math companion, where the cut was milder and did not slow
learning.

### 6.4 Loss aggregation and gradient size

GRPO averages the token terms within each answer, so every answer carries the same total weight regardless of its
length; each token of a long answer counts less. **Dr. GRPO** (Liu et al.) points out that this division by answer
length favors short correct answers and penalizes long wrong answers less, which can encourage long wrong answers. It
removes the length normalization. **DAPO** (Yu et al.) instead averages over all tokens of a group, so that every token
counts equally and longer answers carry more weight; in its ablation this token-level loss adds about one point on AIME
2024. **λ-GRPO** (Wang et al.) shows that the three methods differ only in how they weight an answer according to its
length, and makes that weighting a learnable parameter. None of the three discusses gradient size per task or the
optimizer's state.

These choices matter here because aggregation may set the gradient-size ratio between tasks, and so the hard-math
share. Under token-level averaging, the long hard-math answers would carry more weight and, by the law, take a larger
step. We did not test this prediction.

### 6.5 Classic multi-task balancing methods

**PopArt** (Hessel et al.) observes that in multi-task deep RL the update size scales with each task's scale of returns
("both updates depend linearly on the scale of returns"), so games with large rewards dominate training. It normalizes
the value targets of each task, so that every task contributes updates of similar size. This is the value-function
counterpart of equalizing gradient sizes across tasks, which removed the cut in our simulation.

**PCGrad** (Yu et al.) projects one task's gradient away from another's only when the two conflict: "when gradients do
not conflict, we do not change the gradients". For nearly perpendicular gradients, as here, it does nothing, and the
shared Adam state then acts as before.

**GradNorm** (Chen et al.) tunes the loss weights during training so that the gradient norms of all tasks move toward a
common target; it trains with Adam and reports that it is insensitive to the optimizer chosen. Balancing gradient norms
would also balance the Adam share, so GradNorm should act on our mechanism indirectly. We did not test this prediction.

### 6.6 What is and is not new

Several pieces are already in prior work. That a shared adaptive optimizer lets the task with larger gradients shrink
the other tasks' learning rate, and that per-task states fix it, is AdaTask's argument and method. Large differences in
gradient size between tasks in multi-task GRPO are documented by Wu et al., the role of zero-gradient groups by
Multi-Task GRPO, the slowing of hard problems by easy ones by POPE, and nearly perpendicular task gradients under RL by
Zhu et al.

We did not find the following in the papers we read:

- an attribution of a slowdown in RL post-training of language models to Adam's shared second moment;
- a quantitative law for the size of the step cut;
- a test of separate optimizer states in RL post-training of a language model;
- a causal test showing that a step cut alone reproduces the slowdown;
- a statement that perpendicular task gradients still interfere through the optimizer in GRPO.

The search covered nine papers and three classic multi-task methods, read in part, without a systematic literature
search. A paper we did not read could contain any of these points.

## 7. Conclusion

When hard math and easy word puzzles share one Adam state under GRPO, the puzzles' larger and more frequent gradients
fill the optimizer's divisor. The hard-math step shrinks to about the square root of hard math's share of the squared
gradient: to between an eighth and two fifths of its size alone. For the first 64 rounds, that cut alone was enough to
stall hard-math learning on the training problems; hard math trained alone with the same small step stalled the same
way. A separate Adam state per task gave the full step back in every seed and, averaged over five seeds, restored
training-set learning. One seed lagged after a chance event, and the pre-registered test of the repair is undecided
because two of its conditions failed. With hard puzzles, the same mechanism acted more weakly.

The size of the step cut does not fully determine the pace of learning. Training to 128 rounds showed that the cut
persists, yet the shared-state run caught up on the training problems, fully in one seed and partly in the other. On
unseen problems, the slowdown was not clearly measurable, so the repair could not be tested there. Whether the coupling
matters for generalization, and whether the slowdown is reversible, remain the main open questions. More seeds, not
more problems, are now the main requirement.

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

The experiments above left two questions open: whether the slowdown and the repair show on unseen problems with a
larger held-out set and longer training, and whether the slowdown can be reversed. To address them, we continued seeds 2
and 3 of the three core setups from round 64 to round 128. Each continuation resumed exactly from the round-64
checkpoint, including Adam's state; a check at the first new round of every continuation confirmed this. We evaluated
all runs on 301 held-out problems at rounds 64, 96 and 128. We also ran a *rescue*: the shared-state run, switched to
separate Adam states at round 64.

In this appendix the hard-math step is measured as *movement per gradient* (Section 3.3), relative to hard math alone:
the hard-math update summed over a block, divided by the number of optimizer steps in the block that carried a
hard-math gradient. The block ratio equals this measure multiplied by the run's relative number of gradient-carrying
steps. Hard math's share of *v* is given as the memory-weighted share of Section 4.3: the share of the second moment
that Adam actually holds at that time.

### A.1 Summary

- **No effect on unseen problems.** At rounds 64, 96 and 128, no held-out difference between the setups was found.
  With two seeds, this design could only find a gap of about 3.7 points or more.
- **The cut itself held to round 128.** The step stayed at about 0.4–0.5 of its size alone, because the puzzles kept
  85% or more of *v*.
- **The mechanism is not the whole story of training speed.** The shared-state run caught up on the training problems
  after round 64, fully in seed 2 and partly in seed 3, while its step stayed cut. A smaller step slows learning, but
  other factors set the pace too.
- **Why the rescue failed.** The rescue split the states at round 64, but each new state was copied from the shared
  one. So the hard-math state began with a *v* full of puzzle gradients. With a memory of about 1,000 steps, that *v*
  takes far longer than the remaining 256 steps to fall to hard math's own level. This explanation is likely but was not
  tested.
- **Late held-out scores partly measure answer length.** At round 128, up to 40% of one run's held-out answers were cut
  at the token limit, and a cut answer counts as wrong.

### A.2 The larger held-out set and the decision rule

The held-out set has 301 problems from Omni-MATH, the source of the training problems. Before training, the base model
solved each of them in 1 to 8 of 128 attempts. The set includes the original 32 held-out problems. It excludes the
training problems and any problem whose wording largely repeats a training problem or a MATH-500 problem. The base model
scored 2.34% on the original 32 and 2.28% on the new problems, so the larger set is neither easier nor harder. A hand
check of 20 graded answers found no grading error. Each problem gets 8 attempts per evaluation.

The rule was written before any run on this set. The general interval combines the spread over problems, from 10,000
resamples, with a spread between seeds fixed in advance at 1.75 points from the five seeds of Section 4. A gap counts
as **found** if its mean is at least 1.5 points, its general interval excludes zero, and both seeds are positive. It
counts as **evidence against** if the whole general interval is below zero. Otherwise the design cannot tell the gap
from zero. With two seeds, the smallest gap found with 80% probability is about 3.7 points. A check with a larger seed
spread of 3 points gave the same verdicts everywhere.

### A.3 Held-out results at rounds 64, 96 and 128

**Table A.1. Held-out pass@1 (%). Each cell gives seed 2, then seed 3. The base model scores 2.28%.**

| Setup | Round 64 | Round 96 | Round 128 |
|---|---|---|---|
| Hard math alone | 4.19, 5.36 | 4.69, 5.07 | 3.49, 7.35 |
| Shared state | 3.03, 3.95 | 7.35, 5.07 | 8.14, 5.52 |
| Separate states | 4.57, 5.69 | 4.11, 6.19 | 4.73, 8.43 |
| Rescue | — | — | 7.35, 3.90 |

**Table A.2. The slowdown and the repair on held-out problems (pass@1 points): seed 2, seed 3, mean and general 95%
interval.**

| Comparison | Round 64 | Round 96 | Round 128 |
|---|---|---|---|
| Slowdown: hard math alone minus shared state | +1.16, +1.41; mean +1.29 (−1.29 to +3.86) | −2.66, +0.00; mean −1.33 (−3.95 to +1.29) | −4.65, +1.83; mean −1.41 (−4.08 to +1.26) |
| Repair: separate states minus shared state | +1.54, +1.74; mean +1.64 (−0.94 to +4.22) | −3.24, +1.12; mean −1.06 (−3.68 to +1.56) | −3.41, +2.91; mean −0.25 (−2.95 to +2.45) |

Every general interval includes zero, so no gap was found at any round. Separate states and hard math alone never
differed either: their mean difference was +0.35, +0.27 and +1.16 points at the three rounds, and even the same-runs
intervals included zero.

At round 64, both seeds point the way Section 4 expected. Hard math alone led the shared state by 1.3 points and
separate states led it by 1.6 points. The same-runs intervals of both comparisons exclude zero (+0.42 to +2.14 and +0.75
to +2.53), so these particular runs do differ, by 1 to 2 points. That is a statement about these runs only.

After round 64 the seeds disagree (Figure A.1). In seed 2 the shared state scored highest at both later rounds; in seed
3 it scored lowest at round 128. The same-runs intervals of the slowdown lie below zero at both later rounds (−2.29 to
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

<img src="figures/appx-f-heldout-slowdown.png" alt="Figure A.1" width="100%">

*Figure A.1. On unseen problems, the slowdown turns negative in seed 2 after round 64, and every general interval
includes zero. Grey square: seed 2; grey triangle: seed 3; black dot and bar: mean of the two seeds with its general 95%
interval.*

### A.4 Training problems after round 64

The question whether the training-set slowdown grows after round 64 was set before the runs, but without a numeric
rule, so we report the answer as a description. It did not grow; it shrank (Figure A.2). The gap between hard math alone
and the shared state, averaged over two blocks, fell from +10.8 points in rounds 49–64 to −3.8 points in rounds 113–128
in seed 2, and from +14.8 to +9.8 points in seed 3. In seed 2 the shared-state run overtook hard math alone after round
88; in seed 3 the gap fell by about a third. The lead of separate states over the shared state disappeared in seed 2
(+14.4 to −0.5 points) but not in seed 3 (+10.0 to +11.8).

**Table A.3. Hard-math training success (%), first and last block of the extension.**

| Setup | Rounds 57–64, seed 2 | Rounds 57–64, seed 3 | Rounds 121–128, seed 2 | Rounds 121–128, seed 3 |
|---|---|---|---|---|
| Hard math alone | 15.0 | 26.0 | 18.4 | 31.4 |
| Shared state | 5.7 | 7.8 | 24.6 | 24.2 |
| Separate states | 17.0 | 17.8 | 26.0 | 33.4 |

<img src="figures/appx-f-train-gap.png" alt="Figure A.2" width="100%">

*Figure A.2. The training-set slowdown falls below zero in seed 2 after round 88 and shrinks in seed 3 after round 96.
Each line is hard math alone minus the shared state, per block. The dotted line marks round 64.*

Throughout, the shared state kept the hard-math step cut (Figure A.3). Over rounds 65–128, its movement per gradient
averaged 0.41 of hard math alone in seed 2 (range over blocks 0.33–0.50) and 0.47 in seed 3 (0.38–0.58). Separate states
stayed near full size: 1.03 and 1.15 on average. The cut stayed below 0.6 in every block, yet the run caught up in seed
2 and gained in seed 3. So the step size does not by itself set the pace of learning late in training.

<img src="figures/appx-f-step.png" alt="Figure A.3" width="100%">

*Figure A.3. The shared state keeps the hard-math step cut through round 128, while separate states keep it near full
size. The "hard-math step" on the vertical axis is the movement per gradient, relative to hard math alone, per block;
the solid horizontal line marks full size. The first block includes Adam's first step and is inflated by it
(Section 3.3), for example to 0.79 for the shared state in seed 3.*

*Why the slowdown shrinks (exploratory).* The cause is not known, but the logs show what changed between the first and
the last block of the extension (Table A.4).

**Table A.4. What changed from rounds 57–64 to rounds 121–128 (block means). Each cell gives seed 2, then seed 3.**

| Quantity | Rounds 57–64 | Rounds 121–128 |
|---|---|---|
| Easy-puzzle training success, shared state (%) | 94.7, 89.6 | 95.3, 96.1 |
| Hard-math share of *v* (memory-weighted), shared state | 0.052, 0.069 | 0.142, 0.147 |
| Movement per gradient, shared state relative to hard math alone | 0.39, 0.36 | 0.50, 0.56 |
| Optimizer steps per round with a hard-math gradient (of 4), shared state | 2.00, 2.12 | 2.50, 3.00 |
| Optimizer steps per round with a hard-math gradient (of 4), hard math alone | 2.38, 2.75 | 2.25, 2.25 |
| Block ratio, shared state relative to hard math alone | 0.33, 0.28 | 0.56, 0.74 |

The easy puzzles kept their hold on the second moment. Their success stayed at about 90 to 96%, and their update per
round did not fall in seed 2 and fell by about a quarter in seed 3. Hard math's share of *v* stayed below 15%, so the step
stayed cut. In the shared-state run, three things rose together with its hard-math success. More of its optimizer steps
carried a hard-math gradient. Hard math's share of *v* nearly tripled in seed 2 and about doubled in seed 3. Its movement per
gradient rose from about 0.4 to 0.50–0.56. Together, its own summed hard-math update per round grew by a factor of 1.4
in seed 2 and 1.8 in seed 3.

At the same time, hard math alone slowed down. Its summed update per round fell to 0.83 of its earlier value in seed 2
and to 0.69 in seed 3. On a log scale, this fall accounts for about a third of the rise in the block ratio. Its success
also levelled off: in seed 2 it stayed between 13 and 20% after round 49, and in seed 3 it levelled off near 31 to 34%
after round 97, which may be a ceiling.

These changes happened together, and the logs cannot show which caused which. More success does not by itself bring
more gradient-carrying steps: in hard math alone, success rose while such steps became less frequent. Because learning
is carried by a few problems that take off at random times (Appendix B), two seeds cannot separate a general effect from
these runs' histories.

### A.5 The rescue

**Question.** Can a shared-state run recover if it switches to separate Adam states? The rescue took the shared-state
run at round 64 and continued it to round 128 with separate states. The question was whether it would then learn as
fast as hard math alone had learned from the same level of success.

**Design fault.** Both new states started as copies of the shared Adam state. So the hard-math state inherited the easy
puzzles' large second moment, and the switch did not restore the step (Figure A.4). In seed 2 the rescue's movement per
gradient stayed at 0.44–0.53 of hard math alone throughout. In seed 3 it was 0.49–0.69 until round 104 and then rose to
0.78–0.92.

<img src="figures/appx-g-rescue-step.png" alt="Figure A.4" width="100%">

*Figure A.4. The rescue's step stays below full size in both seeds; in seed 2 it stays near one half, just above the
shared state. Movement per gradient, relative to hard math alone, per block. The dashed line at 0.7 is the smallest step
that counts as restored; the dotted line marks the switch at round 64.*

**Why the step stayed small.** With β2 = 0.999, the second moment forgets with a time constant of about 1,000 optimizer
steps. Both states take an optimizer step every time, with a zero gradient when their task has none, so the copied
second moment decays on all 256 optimizer steps of rounds 65–128. About three quarters of it (0.999²⁵⁶ ≈ 0.77) still
remains at round 128. This fits seed 2 well. It fits seed 3 less well, whose step rose to 0.78–0.92 of full size after
round 104 although most of the copied second moment should remain. Smaller hard-math gradients at low success may also
play a part. The data cannot separate these causes.

**Decision rule.** The rule, written before the rescue ran, compared the rescue's gain in success over 64 rounds with two
references: the gain of hard math alone over 64 rounds, starting from the round where it first reached the rescue's
starting level, and the gain of the shared state continued from round 64. It applied only if the switch restored the
step: the rescue's movement per gradient over rounds 73–128 had to reach at least 0.7 of that of hard math alone over
the matching 56 rounds. If it did, the rescue would count as a *pure step-size effect* if its gain came within 4 points
of the gain of hard math alone or above it; as *low success being its own obstacle* if its gain was lower than that and
at most 4 points above the shared state's; and as *partial recovery* otherwise.

**Table A.5. The rescue against its references.**

| Quantity | Seed 2 | Seed 3 |
|---|---|---|
| Starting success, rounds 57–64 (%) | 5.66 | 7.81 |
| Round at which hard math alone reached that level | 29.8 | 24.5 |
| Gain over 64 rounds: rescue (points) | +14.06 | +13.09 |
| Gain over 64 rounds: hard math alone, from the same level (points) | +9.96 | +21.20 |
| Gain over 64 rounds: shared state continued (points) | +18.95 | +16.41 |
| Rescue minus shared state, mean over rounds 65–128 (points) | −0.81 | −0.66 |
| Rescue's movement per gradient relative to hard math alone, matched rounds | 0.47 | 0.61 |

Both values are below 0.7, so the rule does not judge the gains. Measured against hard math alone over the rescue's
own rounds instead, seed 3's ratio is 0.68; the conclusion is the same. On the training problems, the rescue stayed
level with the shared state on average, within 1 point, but ended 3 to 5 points below it. In seed 2 it gained more than
hard math alone from the same level, but with the step not restored this says nothing about reversibility.

In the first block after the switch (rounds 65–72), the rescue showed no sudden change. Its hard-math success was 10.6%
and 9.2%, against 8.0% and 11.1% for the shared state: about 2 points apart, one seed each way. The standard error of a
difference between two blocks is about 1.4 points, so this check cannot show a small change. In that block the rescue's
movement per gradient was 1.04 times the shared state's in seed 2 and 1.82 times in seed 3.

On unseen problems at round 128, the rescue did not differ measurably from any setup. It scored 1.20 points below the
shared state on average (general interval −3.80 to +1.39), 0.21 above hard math alone and 0.96 below separate states;
every general interval includes zero. It truncated 16.2% of its held-out answers in seed 2 and 1.6% in seed 3.

Whether the slowdown is reversible is therefore still open. A rescue that starts the hard-math second moment from
hard-math gradients only would test it.

## Appendix B. Why seed 4 lagged

In seed 4, separate states restored the step but recovered only a third of the gap. Using the logs alone, we asked
whether something specific to separate states held hard math back. The answer appears to be chance plus one
identifiable event. This analysis is exploratory.

Learning in every run is carried by a few problems that "take off" at unpredictable times. The three most-learned
problems supply 40–47% of the correct answers of hard math alone in the test window. Which problems take off differs
between setups of the same seed (Figure B.1). In seed 4, before it fell behind, the separate-state run had as large a
per-gradient step as hard math alone and as many mixed hard-math groups per round (2.00 against 1.69 in rounds 17–32).

<img src="figures/paper/fig15_per_problem.png" alt="Figure B.1" width="85%">

*Figure B.1. Learning is carried by a few problems that take off, and which problems take off differs between setups of
the same seed. Correct answers out of 16 at each visit, for the six problems learned most in seed 3, under hard math
alone, separate states and a shared state.*

Then the problem that the separate-state run was beginning to learn produced a gradient spike in round 29 (Figure B.2).
One token of a wrong answer reached an importance ratio of 457; as Section 3.1 explains, the ratio clip does not cap
such tokens. The gradient norm before clipping reached 26.4. The gradient clip, which in this setup acts on the
hard-math gradient alone, then scaled that group's gradient down 26-fold. A second spike followed in round 47 (norm
28.3). At every later visit, the problem stayed at 0 or 1 correct answers out of 16, down from 5, while hard math alone
went on to solve it 15 of 16 times. The logs do not show exactly how the spike caused the regression.

<img src="figures/paper/fig16_seed4.png" alt="Figure B.2" width="85%">

*Figure B.2. In seed 4, a gradient spike precedes the collapse of the problem the separate-state run was learning. Left:
correct answers out of 16 on that problem under three setups; dotted lines mark the two spikes. Right: the
separate-state run's hard-math gradient norm before clipping, one point per optimizer step (log scale).*

Such spikes come from the loss, not from separate states. Of the 11 spikes in the whole study with a gradient norm above
5 before clipping, 8 came from this one problem, in several setups. Hard math alone in seed 2 also regressed on it after
a spike, from 10 of 16 correct answers at round 41 to 1 and then 0.

This event explains 16 of the 51 correct answers by which the separate-state run trailed hard math alone in the test
window. Removing the problem from all setups raises seed 4's recovery only from 0.33 to 0.44; removing each seed's three
most-learned problems raises it to 0.61. The account rests on one event and on a rule chosen after seeing the data.

## Appendix C. Per-seed results

**Table C.1. Core comparison: hard-math training success (%) per seed.** Recovery is (separate − shared) / (alone −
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

**Table C.2. Final weights re-evaluated: pass@1 (%), and held-out differences (points).** The differences are computed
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

**Table C.3. Hard-math training success in the test window and per-gradient ratio, single-task and mechanism runs.**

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

**Table C.4. Per-gradient ratio with easy puzzles, rounds 1–48, per seed.**

| Setup | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Seed 6 |
|---|---|---|---|---|---|
| Shared state | 0.24 | 0.26 | 0.25 | 0.26 | 0.21 |
| Separate states | 1.03 | 0.86 | 1.04 | 1.07 | 0.93 |

**Table C.5. How Adam's first step inflates the block ratio of the first block.**

| Run | With the first step | Without it |
|---|---|---|
| Shared state, seed 3 | 0.79 | 0.19 |
| Shared state, seed 4 | 0.44 | 0.13 |
| Shared state, seed 6 | 1.13 | 0.27 |
| Earlier study, related math | 1.80 | 0.40 |

## Appendix D. Reproducibility

All figures and tables are built from the logged per-round records by the scripts in `reports/build/`
(`paper_figs.py`, `appx_figs.py` and `appx_f_recovery.py`). An independent audit recomputed the reported numbers from
the raw logs, for the 64-round experiments and for the extension's held-out, training-gap and rescue results, and found
agreement. The exploratory Table A.4 was added later. A reviewer checked it against the output of `appx_f_recovery.py`,
but it was not part of the independent recomputation.

Runs used two variants of the same GPU (A100-80GB, PCIe and SXM4), sometimes within one seed's comparison. At identical
weights and seeds, the two variants produced bit-identical samples in 10 of 10 test pairs, so the variant did not change
the computation.
