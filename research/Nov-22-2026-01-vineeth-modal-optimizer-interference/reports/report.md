# One Adam State, Two Tasks: How a Shared Optimizer Slows Hard-Math Learning in GRPO, and What Separate States Repair

## Abstract

In multi-task reinforcement-learning post-training of language models, a task can learn more slowly than alone even
when its gradients do not conflict with the other tasks'. We test one explanation: when
two tasks share Adam's running average of squared gradients, the task with smaller gradients takes a smaller step. We trained Qwen3-1.7B with GRPO (group relative policy
optimization) on hard math, alone and together with word puzzles, using either one shared Adam state or a separate Adam state
per task. With one shared state, easy puzzles cut hard math's update to between an eighth and two fifths of its
size alone, close to the square root of hard math's share of the squared gradient, and hard-math success on the
training problems stalled in all five seeds. Cutting the learning rate of hard math trained alone by the same amount
reproduced the stall in both seeds tested. Separate states restored the update in every seed and, averaged over five
seeds, restored learning on the training problems. On held-out problems the slowdown was not clearly
measurable after 48–64 rounds, so the repair could not be tested there. The pre-set test of the repair is
undecided because two of its conditions failed.

**Addendum (2026-11-25): what the follow-up changes.** A follow-up continued two seeds of each core setup from round
64 to round 128. It scored them on 301 held-out problems. It also ran a rescue run: the shared-state run switched to
separate Adam states at round 64 (Appendices E–H). Two claims stand to round 128: the shared state cuts the hard-math
step, and separate states restore it. One claim is weakened: that with one shared state, hard-math success on the
training problems stalled. It holds for the first 64 rounds. After round 64 the shared-state run caught up while its
step stayed cut to less than half of its size alone, so the step size does not by itself set the pace of learning late in
training. Past round 64, the stall is not supported in seed 2 and is weaker in seed 3. Still open: any effect on
unseen problems, and whether the slowdown is reversible.

## 1. Introduction

Multi-task reinforcement learning is now the usual way to post-train language models for reasoning: one policy is
trained on mathematics, code, puzzles and other verifiable tasks in the same run. When one task learns more slowly
in this mixture than alone, the usual suspects are conflicting gradients, unequal sampling, or interference through
the shared data distribution. A previous study on this model and these tasks (the "main study" below; "earlier study" in the figures) found that
mixing easy word puzzles into hard-math training slowed hard-math learning substantially (by 9.8 and 4.0 points of
training success in rounds 33–48, in two seeds), although the gradients of the two tasks were nearly perpendicular. Perpendicular gradients cannot interfere through the gradient sum alone, so
something else had to couple the tasks.

This report tests a specific candidate: the optimizer. Adam keeps, for every weight, a running average of squared
gradients and divides the step by its square root. If two tasks share this average, a task whose gradients are large
and frequent fills the denominator, and the other task's step shrinks. The fix this suggests is to keep a separate
Adam state for each task, an idea first proposed for supervised multi-task learning as AdaTask (Section 9).

The study asks four questions:

1. **Does a shared Adam state cut the step of the task with smaller gradients, by the amount the arithmetic
   predicts?** Yes. With easy puzzles, hard math's update shrank to 0.13–0.38 of its size alone, and the measured
   step stayed within a factor of two of the square-root-of-share prediction in 87 of 90 blocks across old and new
   runs (Sections 4.2 and 5).
2. **Is that cut enough, on its own, to slow hard-math learning?** Yes, as far as this design can show. Hard math
   trained alone, with its learning rate cut to the same size, stalled like joint training in both seeds tested
   (Section 4.3).
3. **Do separate states remove the slowdown?** On the problems the model trains on, on average, yes. Separate states
   restored the step in every seed, and over five seeds hard-math training success averaged 13.1%, against 11.9% for
   hard math alone and 4.6% with a shared state. One seed lagged, and the pre-set test is undecided because two of its
   conditions failed (Section 4.5).
4. **Does any of this carry over to unseen problems?** Not measurably at 48–64 rounds. On held-out problems the
   slowdown itself was too small to detect, so there was no deficit for separate states to repair (Section 6).

*Follow-up (added 2026-11-24, rewritten 2026-11-25).* A follow-up study continued two seeds of each core setup to
round 128. It also used 301 held-out problems and a rescue run (Appendices E–H, summarised on the page before them).
On unseen problems it found no effect at any round. On the training problems the shared-state run caught up after
round 64 although its step stayed cut, so the stall of question 2 holds for the first 64 rounds only. The rescue
could not test whether the damage is reversible, because it copied the shared Adam state.

## 2. Background and hypothesis

### 2.1 The mechanism

<img src="figures/paper/fig01_mechanism.png" alt="Figure 1" width="85%">

*Figure 1. The mechanism, schematically (no data). Left: with one shared Adam state, the running average of squared
gradients is filled mostly by the puzzle task, whose gradients are larger and arrive more often; dividing the hard-math
momentum by its square root shrinks the hard-math step. Right: with a separate Adam state per task, each task is
divided only by its own squared gradients, and each step has the size it would have if that task were trained alone.*

Adam updates weight *i* by −lr · m̂ᵢ / (√v̂ᵢ + ε), where m is a running mean of the gradient (its memory set by β1 =
0.9) and v a running mean of its square (its memory set by β2 = 0.999); the hats denote Adam's bias correction. When two tasks contribute gradients g_hard and g_puzzle, the momentum is a sum of the two tasks' momenta,
so the hard-math part of the update is −lr · m̂_hard / √v̂. The second moment is not a sum in general, but if the two
gradients are close to perpendicular and unrelated, their cross term averages out and v ≈ v_hard + v_puzzle. The
hard-math step is then divided by √(v_hard + v_puzzle) instead of √v_hard, that is, multiplied by the square root of
hard math's share of the squared gradient. The *hard-math share* is the fraction of all squared gradient norms that
entered the optimizer, after clipping and accumulated from the first step, that came from hard math; the prediction for
a block uses the share at the block's end. If both tasks spread their squared gradients over the weights in similar
proportions, this share is the same in every weight, which gives a simple law:

> **hard-math step in joint training ≈ hard-math step alone × √(hard-math share of the squared gradient).**

Section 5 derives the law in more detail and tests it against every run that logged the necessary quantities.

### 2.2 The simulation

Before any language-model training, we ran the arithmetic on synthetic gradients: 4,096 weights, 192 steps, 12 random
seeds, a "hard" task that has a gradient on 40% of steps, and a companion task whose gradients are four times larger
and arrive on every step until step 64 and on 30% of steps after it. The two tasks' expected gradients are perpendicular, and there
is no feedback from success to data. The measure is how far the weights move along the hard task's true direction,
relative to the hard task trained alone.

<img src="figures/paper/fig02_simulation.png" alt="Figure 2" width="85%">

*Figure 2. Simulation of two perpendicular gradient streams (12 seeds; error bars are standard deviations over seeds).
With one shared Adam state the hard task progresses at a quarter of its solo rate; without gradient clipping the cut is
stronger (0.17); taking turns between tasks (0.26) or a shorter second-moment memory (β2 = 0.95, 0.32) barely helps.
Separate Adam states restore the solo rate exactly (1.00).*

The simulation shows that the coupling needs neither gradient conflict nor clipping (Figure 2). It also predicts that
removing the clip makes the cut stronger, because unclipped companion gradients enter the average at full size. It
predicts that rescaling the two tasks to equal gradient size removes the cut as well as separate states do (1.01).
Separate states that step only when their task has a gradient recover less (0.64, against 1.00 for separate states that
step every time), because they remove Adam's momentum steps between gradients. The simulation is arithmetic, not evidence about language models. Its role was to
fix predictions before the experiments.

### 2.3 Evidence in the main study's logs

The main study had logged, for one seed, the exact split of each Adam update into its hard-math part and its companion
part. We reanalysed these logs (128 rounds, seed 1) for two companions: easy word puzzles, and "related math" (other
competition problems).

<img src="figures/paper/fig03_main_study_logs.png" alt="Figure 3" width="59%">

*Figure 3. Main-study logs, seed 1, 128 rounds: the hard-math step in joint training relative to hard math alone
(solid lines, per 8-round block, first round excluded), against the prediction √(hard-math share) (dashed). With easy
puzzles the measured step is 0.15–0.51 of the solo step and follows the prediction from above; with related math it
is 0.39–0.57 and follows the prediction closely.*

With easy puzzles, the hard-math step was about a fifth of its solo size early on and rose slowly to about two fifths,
tracking √(share) within a factor of two in all 16 blocks (Figure 3). With related math, the step was cut to about
0.45, as predicted, yet hard-math success in that run equalled or exceeded hard math alone (26.3% against 24.0% over
rounds 49–128). That observation already showed that a step cut does not by itself imply a slowdown, and it motivated
the causal test of Section 4.3. One seed, exploratory.

### 2.4 Hypotheses

Seven hypotheses were fixed before the runs, each with a decisive test on update size, a supporting test on
training success, and a refutation condition. In words:

| | Hypothesis |
|---|---|
| H1 | With one shared Adam state, the hard-math step is its solo step times √(hard-math share). |
| H2 | That step cut alone is sufficient to produce the slowdown. |
| H3 | Separate Adam states per task remove the slowdown. |
| H4 | The cut persists after the puzzles are mostly solved because the second-moment average has a long memory. |
| H5 | A companion that is never solved suppresses hard math for the whole run; the task with smaller gradients pays. |
| H6 | Alone, Adam boosts a task that rarely gets a gradient, by stepping on its momentum in between. |
| H7 | Neither gradient clipping nor sharing a step between tasks is needed for the cut. |

Verdicts use the pre-set rules. *Supported* (or *confirmed*) means the pre-set test was met; *refuted* means the
refutation condition was met; *undecided* means the result fell between the two; *invalid* means a run failed the
validity check that the rule requires before its success test may be judged. *Confirmed* is used for the planned
seeds 2–4 and *supported* for the same test applied to the added seeds 5–6. Held-out comparisons have their own rule
(Section 6), with three outcomes: *gain*, *no measurable difference* and *unresolved*. *Exploratory* marks a result from
one seed or from an analysis chosen after seeing the data. "Pre-set" means written down before the runs it judges.

## 3. Setup

**Model and algorithm.** Qwen3-1.7B at a pinned revision, trained with GRPO (group relative policy optimization): for
each problem the model samples a *group* of 16 answers, each answer's reward (1 if correct, else 0) is compared with
the group's mean and divided by the group's standard deviation, and this *advantage* weights a policy-gradient loss. A
*round* samples 4 hard-math problems and, in joint training, 4 puzzles, then takes 4 optimizer steps; step *k* trains
on the k-th hard-math group and the k-th puzzle group. A group gives a gradient only if its 16 answers are *mixed*
(some right, some wrong); a group with all answers wrong or all right has zero advantage. The loss averages token
terms within each answer, with a PPO-style ratio clip of 0.2, and is divided by a fixed constant (32) rather than by the
number of answers, so that runs with one and with two tasks scale each group's gradient identically. The
optimizer is AdamW (learning rate 2e-6, β1 0.9, β2 0.999, ε 1e-8, no weight decay) with a global gradient-norm clip at
1.0. All Adam state is kept in 32-bit precision. Answers are capped at 8,192 tokens; a truncated answer earns no
reward. Runs last 48 rounds; the three core setups of seeds 2–4 and the learning-rate-cut runs continue to 64.

**Tasks and evaluation sets.**
- *Hard math*: 32 training problems from Omni-MATH (a set of olympiad-level competition problems) that the base model solves about 2% of the time, revisited every
  8 rounds; 32 disjoint held-out problems of the same difficulty.
- *Easy word puzzles*: 64 training problems (word sorting, letter jumble, spell backward) that the base model solves
  about 41% of the time, and 64 disjoint held-out easy puzzles for evaluation.
- *Hard word puzzles*: built for this study from the same generators at harder levels. We screened 2,611 candidates
  with 16 answers each, gave 48 more answers to every candidate with 0–3 correct, and kept those with 3–5 correct of
  64 (about 6%). This gave 64 training and 64 held-out puzzles; the grader was checked by hand on 24 answers per puzzle
  type.
- *MATH-500 subset*: 100 problems of ordinary difficulty, evaluated with 4 attempts each as a check that general math
  is not damaged.

*pass@1* is the fraction of attempts that are correct, averaged over problems; *training success* is the same fraction
over the answers sampled during training.

<img src="figures/paper/fig04_base_model.png" alt="Figure 4" width="59%">

*Figure 4. The base model before any training, on every evaluation set (pass@1; problems × attempts in brackets).
Hard math is solved 2.3% of the time on both the training and the held-out problems; easy puzzles 41.2%, hard puzzles
5.9%, and the MATH-500 subset 76.0%. Every later number is read against these levels.*

**The training setups.** Every setup has its own name, used throughout:

| Name in this report | What is trained | Optimizer |
|---|---|---|
| hard math alone | hard math only | one Adam state |
| shared state (easy or hard puzzles) | hard math + puzzles in every round | one Adam state for both tasks |
| separate states (easy or hard puzzles) | hard math + puzzles in every round | one Adam state per task; each task's gradient clipped separately |
| learning-rate cut | hard math only | learning rate cut each round to the size of the shared-state run's hard-math step (same seed) |
| learning rate halved / doubled | hard math only | constant learning rate × ½ or × 2 |
| no step without a hard gradient | hard math only | the optimizer is skipped on steps without a hard-math gradient |
| β2 = 0.95 pair | hard math alone and shared state with easy puzzles | β2 = 0.95 instead of 0.999 |
| no clipping | shared state with easy puzzles | no gradient-norm clip (12 rounds) |
| one task per step | shared state with easy puzzles | each optimizer step sees one task only (8 steps per round, learning rate 1e-6, 12 rounds) |
| puzzles alone (easy or hard) | puzzles only | one Adam state |

Within a seed, all setups see the same hard-math problems in the same rounds and use the same sampling seeds.

**What was measured.** Every round records success per task and the exact split of the applied update into a
hard-math part and a puzzle part. The split keeps a running momentum of the hard-math gradients alone, alongside
Adam's; the hard-math part of the update is that momentum divided by Adam's √v̂ + ε, and the puzzle part is the rest.
With separate states each task's part is simply the update of its own Adam state. Sizes of updates are L2 norms over
all 1.72 billion weights. It also records each task's gradient norm before and after clipping, the cumulative
hard-math share of the squared gradient, and answer lengths. Evaluations run every 8 rounds on held-out sets with
8 attempts per problem. At the end, the final weights were re-evaluated with 64 attempts per held-out problem and 32 per
training problem.

**Measures of update size.** In this report an *optimizer step* is one update of the weights (4 per round), and the
*hard-math step* is the size of the hard-math part of an update. Blocks are 8 rounds: block *b* covers rounds 8b − 7 to
8b. All measures below are relative to hard math alone with the same seed unless stated.

| Measure | Definition | Used for |
|---|---|---|
| block step ratio | hard-math update norms summed over a block (32 optimizer steps), divided by the same sum alone; Adam's first step excluded unless stated | the law (Section 5); Figures 7, 18, 20, 21 |
| block step ratio with the first step | the same, including Adam's first step | the pre-set H1 and H5 tests |
| per-gradient step ratio | mean hard-math update norm on the optimizer steps that carry a hard-math gradient, divided by the same mean alone | dose response (Section 4.4), Figure 12 |
| update per gradient-carrying step | summed hard-math update norm in a block divided by the number of its steps that carry a hard-math gradient; counts the momentum-only steps in between | the pre-set H6 test |
| summed update | update norms summed over rounds 1–48 (no ratio) | total step (Section 4.5), H6 (Section 4.9) |
| distance from the base model | L2 norm of the difference between current and base weights | Figure 19 |

**Noise floor.** Take each of the three core setups, and within it the largest difference in hard-math training success
(rounds 33–48) between any two of seeds 2–6; the largest of these is 9.3 points (separate states, seeds 2 and 4). Some
pre-set success tests (H2, H5) compare a difference against this floor, as the pre-set rules prescribe. Our own claim
that the easy-puzzle slowdown is real rests instead on its consistency: it appears in every seed, in both windows.

**Probes.** The study also logged the mean per-token log-likelihood of stored correct solutions ("probes"). Because this likelihood falls
as the model's answer style moves away from the base model's, even while it learns, it is not used as evidence of
learning (Section 8).

**Planned and added experiments.** The 22 runs fixed in advance were:
- hard math alone, shared state and separate states with easy puzzles, seeds 2, 3 and 4;
- the learning-rate cut, seeds 2 and 3;
- shared and separate states with hard puzzles, seeds 2 and 3;
- easy and hard puzzles alone;
- the β2 = 0.95 pair;
- no step without a hard gradient;
- no clipping;
- one task per step.

A rerun of the learning-rate cut was pre-set as the remedy if its validity check failed. Added later were:
- the extension of the core setups to round 64;
- the learning-rate sweep;
- seeds 5 and 6 of the core setups;
- the held-out re-evaluation of the final weights;
- the analysis of seed 4;
- the re-evaluation of the hard-puzzle runs;
- the diagnostics of an independent final audit, which recomputed the report's numbers from the raw logs.

Section 4 states for each experiment whether it was planned. The hypotheses' tests use seeds 2–4. The core seeds
5 and 6 were run with an analysis rule written before they started: report each seed and the mean over seeds 2–6 of the
differences, with their ranges, and no pooled test. They are reported beside the pre-set tests, not inside them.

## 4. Results

Hard-math success is reported as training success: the fraction of correct answers on the 32 training problems. It
measures how well the model fits the problems it trains on, and Section 6 compares it with held-out problems. The
pre-set tests use rounds 33–48; rounds 49–64 are a second window added during the study. "Stalled" means that success
stays within a few points of the base model's 2.3% (for example 3.6–5.9% against 9.7–14.5%).

### 4.1 With one shared Adam state, easy puzzles slow hard math in every seed

*Planned (seeds 2–4); seeds 5–6 added.*

<img src="figures/paper/fig05_core_success.png" alt="Figure 5" width="59%">

*Figure 5. Hard-math training success over 48 rounds for hard math alone, joint training with easy puzzles and one
shared Adam state, and joint training with separate Adam states (bold: mean of seeds 2–6; thin: individual seeds;
8-round moving average). The shaded window is where the pre-set tests are evaluated. With one shared state hard math
stays near the base model; with separate states it learns like hard math alone.*

With one shared Adam state, hard-math training success in rounds 33–48 was 3.6–5.9% in the five seeds, against
9.7–14.5% for hard math alone. The gap was 6.1–8.6 points in every seed (Figure 5).

<img src="figures/paper/fig06_core_success_64.png" alt="Figure 6" width="59%">

*Figure 6. The same three setups continued to round 64 (seeds 2–4; bold: mean; thin: seeds; 8-round moving average).
The gap between hard math alone and the shared state widens in the second window (rounds 49–64).*

The gap widened in rounds 49–64 to 9.2–14.8 points in each of seeds 2–4 (Figure 6). The slowdown is therefore not a
transient delay within this horizon.

### 4.2 The shared state cuts the hard-math step, as predicted

*Planned.*

<img src="figures/paper/fig07_hard_step.png" alt="Figure 7" width="59%">

*Figure 7. Size of the hard-math part of the applied update per round for the three core setups (bold: mean of seeds
2–6; thin: seeds; 4-round moving average; round 1 omitted, where Adam's first step makes the split unreliable). With one
shared state the hard-math step is a fraction of its size alone; with separate states it is the same as alone.*

In joint training with one shared state, the block step ratio was 0.13–0.38 in every block of every seed (Figure 7).
The per-gradient step ratio was 0.21–0.26, about a quarter. With separate states the per-gradient step ratio was
0.86–1.07, in every seed.

<img src="figures/paper/fig08_hard_share.png" alt="Figure 8" width="59%">

*Figure 8. Hard math's share of all squared gradient that entered the shared Adam state, cumulative from the first
step (log scale), with easy puzzles (5 seeds) and hard puzzles (2 seeds); bold: mean, thin: seeds. With easy puzzles
hard math contributes 1–4%; with hard puzzles about 7–10%.*

<img src="figures/paper/fig09_gradient_size.png" alt="Figure 9" width="59%">

*Figure 9. Gradient norm of each task before clipping (median over the steps on which the task has a gradient; bold:
mean over seeds, thin: seeds; 8-round moving average). Puzzle gradients are 3.5 to 7 times larger than hard-math
gradients, and above the clipping threshold, while hard-math gradients stay below it.*

The share explains the size of the cut. With easy puzzles, hard math contributed only a small share of the squared gradient,
from below 1% in the first rounds to about 4% by round 48, so √(share) is about 0.05–0.2 (Figure 8). Two things make
the share small. In the shared-state runs with easy puzzles
(seeds 2–6), hard-math gradients are five to seven times smaller before clipping (median 0.44–0.49 against
2.63–3.26; Figure 9). And in these runs hard math has a gradient on fewer steps (36–41% of
steps against 82–84%), because most groups of 16 hard-math answers are all wrong and carry no signal.

**Verdict for H1.** The pre-set test asks that, in every seed, the block step ratio (here with Adam's first step
included) stay at or below 0.5 in all blocks and within a factor of two of √(share) in at least five of six blocks. It
is **confirmed in seeds 2 and 4**. In seed 3 one block fails only through an artifact of Adam's first step
(Section 5.4), so seed 3 is **undecided**. Of the follow-up seeds, seed 5 is **supported** and seed 6 is
**undecided** for the same reason as seed 3.

### 4.3 The step cut alone reproduces the slowdown

*Planned; one corrective rerun as pre-set.*

To test whether the smaller step is sufficient, we trained hard math alone and cut its learning rate, round by round,
so that its hard-math step matched the shared-state run of the same seed. Each round's multiplier was the shared-state
run's hard-math update divided by hard math alone's, averaged over a window of ±2 rounds and bounded between 0.05 and
1.5. No puzzles were present. The pre-set rule: the run is valid if its hard-math update is within 15% of the
shared-state run's in every block; H2 is supported if its success is within the noise floor of the shared-state run,
and refuted if it is above or below the shared-state run by more than the floor in every seed.

<img src="figures/paper/fig10_lr_cut.png" alt="Figure 10" width="85%">

*Figure 10. Hard-math training success for hard math alone, joint training with a shared Adam state, and hard math
alone with its learning rate cut to the shared-state step size (left: seed 2, with the corrected rerun; right: seed 3,
which needed no rerun; 8-round moving average). Without any puzzles, the learning-rate cut stalls
like the shared-state run, within 1.2 points.*

In both seeds the learning-rate-cut run stalled like the shared-state run, within 1.2 points in all three runs
(Figure 10). Without puzzles, it also kept the short answers of the shared-state run (2.2–2.5k tokens, against
2.1–2.6k with the shared state in seed 2; Appendix A.5). The puzzles do not teach short answers; the small step does.

<img src="figures/paper/fig11_lr_cut_validity.png" alt="Figure 11" width="59%">

*Figure 11. Why the learning-rate cut was rerun in seed 2. The pre-set validity check requires the cut run's hard-math
step to match the shared-state run's within ±15% in every 8-round block (green band). In seed 2 the first run missed
in block 5 (0.72, from 7 instead of 9 steps with a hard gradient); the corrected rerun overshot in the same block
(1.21). Seed 3 passed in blocks 1–6.*

The pre-set protocol required the cut run's step to match the shared-state run's within 15% in every block, and
allowed one corrected rerun. In seed 2 the first run fell outside the band in one block, because it happened to draw
fewer steps with a hard-math gradient. The rerun corrected the multiplier for each block and overshot in the same block
(Figure 11), because it fixed the multipliers but not the number of gradient-carrying steps a run happens to draw.
Its trajectory again matched the shared-state run (within 1.2 points). Under the rule, seed 2 is
therefore **invalid**, although both of its trajectories agree. Seed 3 passed the check in the pre-set window, with
the cut run 0.6 points below the shared-state run.

**Verdict for H2.** **Supported**: the pre-set test is met in seed 3. Seed 2 agrees in two trajectories but is formally invalid.
Hard-math success sits near the base model's level in all these runs, so this test shows that the cut is sufficient
to produce a stall. It does not show that nothing else contributes.

### 4.4 Learning depends steeply on the step taken when a gradient arrives

*Added after the planned runs (one seed).*

The learning-rate-cut result raised the question of how hard-math learning depends on step size. We trained hard math
alone at half and at twice the learning rate. Together with the other single-task runs, these runs place the standard
learning rate (2e-6) on a dose–response curve.

<img src="figures/paper/fig12_dose_response.png" alt="Figure 12" width="59%">

*Figure 12. Dose response, seed 2: hard-math training success in rounds 33–48 against the hard-math step on steps that
carry a hard gradient, relative to hard math alone (log scale). Cuts to 0.23–0.50 of the solo step stall learning near
the base model; keeping the step on gradient-carrying steps (0.95) while skipping the empty steps does not; doubling
the step gains nothing.*

Halving the learning rate stalled hard learning (3.8% in rounds 33–48, against 9.7% for hard math alone), close to
the learning-rate-cut run (2.7%). Doubling it gained nothing (8.1%) and cost 9 points on MATH-500 (69.8% against
78.8% at round 48). What matters is the size of the update on the
optimizer steps that carry a hard-math gradient, not total movement (Figure 12). The run that skipped empty steps kept that step
at 0.95 of the solo step and learned nearly as well (8.5%). The main study's related-math run had its step cut to
about 0.45 without a slowdown, so the threshold is not sharp. All of this is one seed and exploratory.

### 4.5 Separate Adam states restore the step, and training-set learning on average

*Planned (seeds 2–4); seeds 5–6 added with a rule written in advance.*

Figures 5 and 7 already show the main result. Separate states restore the hard-math step in every seed, and over
seeds 2–6 hard-math training success in rounds 33–48 averaged 13.1% with separate states, 11.9% for hard math alone
and 4.6% with one shared state. As a fraction of the gap between hard math alone and the shared state, separate states
recovered 2.19, 1.02, 0.33, 1.33 and 1.13 in seeds 2–6. In rounds 33–48 every shared-state run lies below every run of
the other two setups.

<img src="figures/paper/fig13_puzzle_success.png" alt="Figure 13" width="85%">

*Figure 13. Puzzle training success when puzzles are trained together with hard math (one shared state or separate
states) and when they are trained alone (left: easy puzzles, 5 seeds joint and 1 seed alone; right: hard puzzles, 2
seeds joint and 1 seed alone; bold: mean, thin: seeds; 8-round moving average). The puzzles learn in every setup;
in joint training they end a few points below puzzles trained alone.*

The puzzles keep learning with separate states, at the level of the shared-state run (Figure 13): easy-puzzle training
success in rounds 33–48 was 80.6, 81.7 and 86.5% with separate states against 84.5, 80.7 and 86.4% with the shared
state (seeds 2–4) and 88.8% for easy puzzles alone (seed 2). General math was not damaged: MATH-500 pass@1 at round
48 was 81.8% with separate states, 77.0% with the shared state and 78.8% alone in seed 2 (in seed 3: 78.8% separate, 74.8%
shared, 76.3% alone).

**Verdict for H3.** The pre-set rule has three parts:
- *Success component* (≥ 2 of 3 seeds recover ≥ 0.8 of the gap): met in seeds 2 and 3.
- *Validity check* (the separate-state step within 0.8–1.25 of the solo step in ≥ 5 of 6 blocks): fails in seeds 2
  (4 of 6 blocks) and 3 (3 of 6). The deviations follow how many optimizer steps happened to carry a hard-math
  gradient, not the update per gradient: in seed 3, block 5 had 15 gradient-carrying steps against 22 for hard math
  alone (ratio 0.75), while the update per gradient-carrying step was 1.10 times hard math alone's.
- *Puzzle condition* (easy-puzzle training success within 5 points of puzzles alone): fails in seeds 2 (−8.2 points)
  and 3 (−7.0); seed 4 passes (−2.2). On held-out easy puzzles at round 48 it is met or exceeded (−0.4, +5.1, +7.0).

In seed 2 separate states even exceeded hard math alone by 7.2 points; a doubled learning rate did not raise success
(Section 4.4), so a larger step does not explain it, and we read it as seed-to-seed variation. H3 is therefore
**undecided** in the pre-set window. In the second window it is also **undecided**: recovery was 1.32,
0.67 and −0.16 in seeds 2–4. We report the rule's verdict and do not override it.

<img src="figures/paper/fig14_length_truncation.png" alt="Figure 14" width="85%">

*Figure 14. Hard-math answers in rounds 33–48 for the three core setups (bars: mean of seeds 2–6; points: seeds).
Left: mean answer length. Right: share of answers cut off at the 8,192-token limit. Shared-state answers are short and
almost never truncated; the setups that learn produce longer answers and lose up to a fifth of them to truncation.*

Two competing explanations were checked:
- *Behaviour.* Shared-state answers stay short (2.3–2.7k tokens) and are almost never truncated (Figure 14). The
  learning-rate-cut runs show the same short answers without puzzles, so the puzzles do not teach this behaviour.
  The setups that learn write longer answers, and the token cap removes part of their success: counted only over
  answers that were not truncated, separate-state success becomes 19.9, 16.0, 7.8, 17.6 and 12.1% in seeds 2–6
  (raw 16.9, 14.6, 7.6, 14.6, 11.5), and hard-math-alone success becomes 10.6, 14.5, 12.9, 15.4 and 11.2% (raw 9.7,
  14.5, 12.6, 12.1, 10.6). The cap penalises the setups that learn; the order of the setup means does not change.
- *Total step size.* Separate states take a total step about 1.4 times larger than the shared state (summed update
  over rounds 1–48: 4.7–5.0 against 3.3–3.9). The puzzle part of the update is nearly the same in both (3.13–3.24
  against 3.15–3.69), so the extra total step is the restored hard-math step itself.
  Separate states also clip each task separately, and these runs cannot separate the effect of the clip from that
  of the state.

### 4.6 Seed 4: a chance event, not a second mechanism

*Added (analysis of existing logs, no new training).*

In seed 4, separate states restored the hard-math step but recovered only a third of the gap (0.33). We asked from
the logs alone whether something specific to separate states held hard math back.

<img src="figures/paper/fig15_per_problem.png" alt="Figure 15" width="85%">

*Figure 15. Correct answers out of 16 at each visit, for the six hard-math problems learned most in seed 3, under hard
math alone, separate states and one shared state. Learning is carried by a few problems that "take off", and which
problems take off differs between setups of the same seed.*

Learning in every run is carried by a few problems that take off: the three most-learned problems of hard math alone
supply 40–47% of its correct answers in rounds 33–48. Which problems take off differs between setups of the same seed
(Figure 15 shows this for seed 3). In seed 4, the separate-state run had a per-gradient step as large as hard math
alone's, and in rounds 17–32, before its success fell behind, as many mixed (informative) hard-math groups per round
(2.00 against 1.69).

<img src="figures/paper/fig16_seed4.png" alt="Figure 16" width="85%">

*Figure 16. Seed 4. Left: correct answers out of 16 on the problem the separate-state run was starting to learn,
under three setups; dotted lines mark two gradient spikes. Right: the separate-state run's hard-math gradient norm
before clipping, one point per step (log scale). After the spike in round 29 the problem collapsed from 5 of 16 to
0–1, while hard math alone went on to 15 of 16.*

The problem it was starting to learn produced a gradient spike in round 29 (pre-clip norm 26.4, from one wrong
answer's token whose importance ratio reached 457) and another in round 47 (28.3). The gradient clip, which in this run
acts on the hard-math gradient alone, then scaled that group's gradient down 26-fold, and the problem regressed to 0–1 correct out of 16 at every later visit (Figure 16).
Such spikes are a property of the loss: its ratio clip does not bound wrong-answer tokens whose ratio grows. They are
not specific to separate states. 8 of the 11 spikes with a pre-clip gradient norm above 5 in the whole study came from
this one problem (problem 2215), in several setups, and hard math alone in seed 2 regressed on it after a spike too
(from 10 of 16 correct at round 41 to 1 and then 0).

The event explains 16 of the 51 correct answers by which the separate-state run trailed hard math alone in rounds
33–48. Removing that problem from all setups raises seed 4's recovery only from 0.33 to 0.44; removing each seed's
three most-learned problems raises it to 0.61. The reading that seed 4 is chance plus one identifiable event is
exploratory: it rests on one event, and the rule was chosen after seeing the data.

### 4.7 Hard puzzles: the same mechanism, weaker

*Planned; the re-evaluation was added.*

The hard-puzzle companion was designed to be "never solved", so that its gradients would be large for the whole run.
That premise turned out false. Trained alone, the hard puzzles went from 9% training success in the first 8 rounds
(base model 5.9%) to 58% in the last 8 (55.1% over rounds 33–48),
and their gradients shrank as they were learned (Figure 13, right; Figure 9).

<img src="figures/paper/fig17_hard_puzzles.png" alt="Figure 17" width="59%">

*Figure 17. Hard-math training success with hard puzzles as the companion (seeds 2–3; bold: mean, thin: seeds; 8-round
moving average) for hard math alone, one shared state and separate states. The shared state slows hard math less
than with easy puzzles, and separate states recover most of the gap.*

With hard puzzles, hard math held a larger share of the squared gradient (about 7–10%; Figure 8). The shared state cut
the hard-math step less: per-gradient step ratio 0.29–0.36. Hard math slowed by 3.9 and 5.8 points in
rounds 33–48. Separate states restored the step (0.95–1.00) and most of the learning (Figure 17).

**Verdict for H5.** **Undecided.** Each seed fails a different condition of the pre-set rule:
- seed 2: the first block's step ratio, with Adam's first step included, is 0.57, above 0.5; and the slowdown of
  3.9 points is below the noise floor of 9.3;
- seed 3: hard-puzzle training success is 6.4 points below puzzles alone (limit 5), a comparison across seeds
  because puzzles alone ran only in seed 2.

The never-solved premise behind H5 did not hold for this pool.

### 4.8 A shorter second-moment memory does not lift the cut

*Planned (one seed).*

<img src="figures/paper/fig18_beta2.png" alt="Figure 18" width="59%">

*Figure 18. Hard-math step in joint training with easy puzzles and one shared state, relative to hard math alone with
the same β2, per 8-round block (seed 2). With β2 = 0.95 the cut is the same as with the standard 0.999.*

If the cut persisted only because the second moment remembers old puzzle gradients, a shorter memory should lift it
once the puzzles are mostly solved. With β2 = 0.95 the hard-math step stayed at 0.15–0.35 of its solo size, as with
0.999 (Figure 18). Hard-math success gained nothing: the gap between the shared state and hard math alone was
5.96 points with β2 = 0.95 (6.25% against 12.21%) and 6.06 with the standard β2 (3.61% against 9.67%), a difference of
+0.1 points. The reason is that the easy puzzles keep producing mixed groups until about
90% success, so their gradients keep arriving: in seed 2 the easy puzzles had a gradient on 32, 30, 27, 28, 22 and 23
of the 32 steps of blocks 1–6. **H4 is undecided**: its pre-set test needs blocks in which the easy puzzles have passed
85% success, and in seed 2 the highest block mean within 48 rounds was 84.8% (block 5).

### 4.9 Skipping steps without a hard gradient halves the update but not learning

*Planned (one seed).*

<img src="figures/paper/fig19_skip_zero_gradient.png" alt="Figure 19" width="85%">

*Figure 19. Hard math alone with the standard optimizer and with no optimizer step on steps that have no hard-math
gradient (seed 2). Left: distance of the weights from the base model. Right: hard-math training success (8-round moving
average). Skipping empty steps reduces the distance from the base model by about 30%, while learning
is similar by round 48.*

Even alone, Adam moves the weights on steps without a gradient, through its momentum. Skipping those steps roughly
halved the summed hard-math update over rounds 1–48 (1.81 against 3.45) and reduced the weights' distance from the
base model by about 30% (0.75 against 1.07; Figure 19). H6 predicts that Adam, by stepping on its momentum between gradients, gives a rarely-rewarded task extra update. Its
pre-set test therefore asks whether removing those steps lowers the update per gradient-carrying step (the summed update
divided by the number of gradient-carrying steps, which credits the momentum steps to the gradients before them). It
did, in all six blocks: **H6, supported** on update size (one seed). Its supporting test, lower success and likelihood
gain without the extra steps, is exploratory: success was 8.5% against 9.7%. The update on the gradient-carrying steps themselves stayed at 0.95 of
hard math alone (Section 4.4). Learning barely
changed (8.5% against 9.7% in rounds 33–48). This result is the basis of the distinction in Section 4.4 between total
movement and the step on gradient-carrying steps.

### 4.10 Neither clipping nor sharing a step is needed for the cut

*Planned (one seed, 12 rounds).*

<img src="figures/paper/fig20_clip_and_alternation.png" alt="Figure 20" width="59%">

*Figure 20. Hard-math step relative to hard math alone in the first 12 rounds (seed 2) for joint training with easy
puzzles and one shared state: standard, without gradient clipping, and with one task per optimizer step. Every variant
cuts the step well below the pre-set limit of 0.5; without clipping the cut is strongest.*

Without gradient clipping the cut was stronger: block step ratio 0.11 in rounds 1–8 and 0.22 in rounds 9–12, against
0.15 and 0.24 for the standard shared state in the same rounds. Unclipped puzzle gradients enter the average at full size, as the simulation predicted. With one
task per optimizer step (8 steps per round at half the learning rate, the same total per round) the cut was weaker
but still large: 0.20 and 0.37 (Figure 20). H7 has no success test. The shared second moment
carries the puzzles' squared gradients into the hard-math steps even when the two tasks never share a step. **H7 is
supported** (one seed).

### 4.11 Summary of verdicts

| Hypothesis | Pre-set verdict | Seeds | What carries it |
|---|---|---|---|
| H1, the step follows √(share) | **confirmed** in seeds 2 and 4; undecided in seed 3 (first-step artifact); follow-up: seed 5 supported, seed 6 undecided | 3 (+2) | block step ratio 0.13–0.38; across all runs with a split, within 2× of the prediction in 87 of 90 blocks |
| H2, the cut is sufficient | **supported** in seed 3 (pre-set test met); seed 2 consistent but invalid | 2 (3 runs) | learning-rate cut within 1.2 points of the shared state |
| H3, separate states remove the slowdown | **undecided** in both windows (validity and puzzle condition fail in seeds 2–3) | 3 (+2) | step restored in all seeds; training-set success 13.1 vs 11.9 vs 4.6% over five seeds |
| H4, memory keeps the cut | **undecided** (no late block) | 1 | β2 = 0.95 gives the same cut |
| H5, hard companion | **undecided** | 2 | cut to ≈ 0.3; slowdown 3.9 and 5.8 points |
| H6, Adam boosts a rare task alone | **supported** on update size | 1 | half the movement, similar learning |
| H7, clip and step sharing not needed | **supported** | 1 | 0.11 / 0.22 without clip; 0.20 / 0.37 one task per step |

## 5. The quantitative law

### 5.1 Statement and derivation

The law says: *the hard-math step in joint training ≈ the hard-math step alone × √(hard-math share)*. The hard-math step
is the size of the hard-math part of the applied update, summed over the 32 optimizer steps of an 8-round block. The
hard-math share is the fraction of all squared gradient norms entering the optimizer, after clipping and from the first
step, that came from hard math. Section 2.1 gives the derivation. It needs four assumptions:
- the two tasks' gradients are near-perpendicular;
- both tasks spread their squared gradients over the weights in similar proportions;
- ε is negligible;
- the hard-math gradients in the two runs are comparable in size (they come from different policies, so the law is
  tested per block, not per step).

The cosine between the two tasks' gradients, on steps where both arrive, had a median magnitude of 0.014–0.020 and a
90th percentile of at most 0.046, with a signed mean near zero. That is far from conflict, though 600–800 times larger
than the cosine of two random directions in 1.7 billion weights. The gradients are near-perpendicular, not unrelated.

*A worked example with round numbers.* A hard-math gradient of norm 0.5 arrives on one step in three; a puzzle gradient
of norm 2.5 arrives on every step. Over three steps the squared norms are 0.25 and 3 × 6.25 = 18.75. The hard share is
0.25 / 19 = 0.013, and √0.013 = 0.11: the hard-math step is about one ninth of its solo size. In this example clipping
changes little: clipping a step that carries both gradients scales both by the same factor. Clipping matters when the
puzzle gradient is large on steps without a hard-math gradient, which is why removing it strengthens the cut
(Section 4.10).

### 5.2 Test against every run with an update split

<img src="figures/paper/fig21_law.png" alt="Figure 21" width="59%">

*Figure 21. The law tested: measured hard-math step relative to hard math alone (per 8-round block, first Adam step
excluded) against the prediction √(hard-math share), for every run that logged the update split. Main-study runs:
seed 1, 128 rounds. This study's runs: seeds 2–6. Separate-state runs are plotted at a prediction of 1. The dashed line
is equality; the grey band is a factor of two either way. Across a tenfold range of predicted values, the measured
step follows the prediction, mostly from above.*

The test covers 90 shared-state blocks:
- main-study easy puzzles and related math;
- this study's easy puzzles: the shared state in five seeds, β2 = 0.95, no clipping, one task per step;
- hard puzzles in two seeds.

It also covers 48 separate-state blocks, where the predicted step is 1. The measured step was within a factor of two
of the prediction in 87 of the 90 shared-state blocks with the first Adam step excluded, and in 85 of 90 with it
(Figure 21). All 48 separate-state blocks lay within 0.72–1.34 of the predicted 1. The predicted values span a tenfold
range (0.05–0.55), and the measured block step ratios follow them: easy puzzles 0.11–0.51 (all runs, including the
earlier study's), hard puzzles 0.21–0.47, related math 0.39–0.57.

### 5.3 How well it holds, and where it does not

- **Misses.** The three blocks outside a factor of two are the first blocks of the shared state in seeds 4 and 6
  (ratios 2.46 and 2.47, where the prediction is smallest) and rounds 9–12 of the 12-round run without clipping (2.03).
  Excluding the first four optimizer steps instead of one — the convention of the earlier study's analysis — brings
  the two first blocks within a factor of two, so that every block of the 48–64-round runs of this study is within it;
  the 12-round run without clipping is unaffected. That choice was made after seeing the data.
- **Offset.** With easy puzzles the measured step is above the prediction in almost every block: the median ratio
  of measured to predicted is 1.27–1.60 per run, so the law overstates the cut by about a third. With hard puzzles
  the offset is small (1.06–1.15); with related math the step is slightly below the prediction (0.94). A prediction
  resolved by layer changes the predicted step by only 1–6%, so the uneven spread is not between layers. It may lie
  within layers, for example if puzzle gradients concentrate in weights that hard math barely uses. This is untested.
- **The β2 = 0.95 run.** With β2 = 0.95 the second moment forgets old gradients within about 20 steps, so the relevant
  share is a recent one, each step's squared gradient weighted by how much of it the second moment still remembers.
  Against that share, the measured-to-predicted ratio is 1.09–1.55 instead of 1.14–1.72.
- **Within-run correlation.** Within a run, the step and the prediction correlate across blocks at 0.58–0.98 in nine
  of ten runs with at least six blocks. Part of this is only that both rise over training: when we correlate the
  change from one block to the next instead, the correlations range from −0.19 to 0.91. The stronger evidence is
  across runs, where the prediction differs tenfold.

### 5.4 The first-step artifact

At Adam's first step the second moment equals the squared gradient exactly, so every weight moves by ±lr and the
split of the update into two tasks is ill-conditioned: where the two gradients nearly cancel in a weight, both parts
become large and opposite. In blocks that contain this step it inflates the measured ratio:
- main-study related math, first block: 1.80 with the step, 0.40 without;
- shared state, seed 3: 0.79 against 0.19;
- shared state, seed 4: 0.44 against 0.13;
- shared state, seed 6: 1.13 against 0.27.

The pre-set H1 verdicts keep the first step; this section shows both.

### 5.5 What the law does not claim, and who pays

The law predicts the size of the step, not the amount of learning. A cut to about 0.2 stalled learning in the shared
state and in the learning-rate-cut runs; a halved learning rate stalled it too; and a cut to about 0.45 in the main
study's related-math run did not. The related-math case does not contradict the law, since the step was cut as
predicted. It shows that a step cut need not cause a slowdown. It sits uneasily with the halved-learning-rate run: a
cut to about 0.45 did not stall learning in the earlier study's related-math run, while a cut to 0.5 did stall hard
math alone in this study. The two differ in seed, horizon (128
against 48 rounds) and companion (related math may itself move hard math forward), and the tension is unresolved.

In a shared state the task whose squared gradients sum to less loses most of its step, while the other task's step is
barely touched. Here hard math pays for two reasons (ranges over the shared- and separate-state runs with easy and
hard puzzles, seeds 2–3):
- its gradient per step is 3.5 to 7 times smaller than the puzzles' (median 0.41–0.53 against 1.84–2.83 before clipping);
- it carries a gradient on fewer steps (36–54% against 72–86%).

Why the hard-math gradient is smaller is not established. Hard-math answers are about ten times longer (2,300–3,500
tokens against 210–420), and the loss averages token terms within each answer, which would shrink the gradient of long
answers if their token terms point in different directions. But a related study (Section 9) found no relation between
answer length and gradient size across its tasks, so this explanation is a hypothesis.

## 6. What the held-out results show and do not show

Every pre-set hypothesis test was defined on update size and on training success. Held-out performance was supporting
evidence with no pass or fail rule within those tests, so the held-out result neither confirms nor refutes the
mechanism. A separate analysis rule, written before the re-evaluation ran, classifies each held-out difference as a
*gain* (mean ≥ 1.5 points, interval over problems excluding zero, ≥ 4 of 5 seeds positive), *no measurable difference*
(interval including zero) or *unresolved* (anything else).

<img src="figures/paper/fig22_final_weights.png" alt="Figure 22" width="85%">

*Figure 22. Final weights of the three core setups re-evaluated with many attempts (seeds 2–6; final round 64 for seeds
2–4 and 48 for seeds 5–6). Left: on the 32 problems trained on (32 attempts each). Right: on the 32 held-out problems
(64 attempts each). Faint points are seeds; large points are means with 95% intervals from resampling problems. On the
training problems both differences are about +10 points; on held-out problems they are +1.3 and +0.7.*

<img src="figures/paper/fig23_heldout_over_training.png" alt="Figure 23" width="59%">

*Figure 23. Held-out hard-math pass@1 at the routine evaluations every 8 rounds (32 problems × 8 attempts; bold: mean
over seeds 2–6 up to round 48 and seeds 2–4 after; thin: seeds). All setups stay within a few points of the base
model, and single evaluations are noisy.*

On the training problems, hard math alone beat the shared state by +9.69 points at the final weights (95% interval
over problems [+5.31, +14.61]), and separate states beat the shared state by +9.63 ([+5.47, +14.12]). On held-out problems the
differences were:

| Comparison (held-out, pass@1 points) | Seeds 2, 3, 4, 5, 6 | Mean | 95% interval, problems resampled | 95% interval, seeds then problems |
|---|---|---|---|---|
| hard math alone minus shared state (the slowdown) | −0.2, −0.0, +3.4, +3.5, −0.1 | +1.30 | [+0.58, +2.08] | [−0.30, +3.13] |
| separate states minus shared state (the repair) | +0.7, +0.1, −2.0, +3.7, +1.1 | +0.72 | [−0.02, +1.50] | [−1.02, +2.57] |

The slowdown itself is not clearly measurable on held-out problems at 48–64 rounds. Hard math alone exceeds the
shared state by 1.3 points on average, but in only two of five seeds (Figure 22); the rule calls this *unresolved*. The
interval that resamples problems excludes zero only because it holds the five seeds fixed; when seeds are also
resampled, it includes zero. There was therefore no clear held-out deficit for separate states to repair, and their
+0.7 points (pre-set verdict: no measurable difference) is neither a repair nor a failure to repair. (Per-seed
differences are computed before rounding, so they can differ by 0.1 from differences of the rounded values in
Appendix A.2.) The in-training evaluations tell
the same story (Figure 23).

**Power.** We take the standard error of the mean difference and multiply it by 2.8, which gives the smallest
difference detected with 80% power at two-sided α = 0.05. With 32 problems, 64 attempts per problem and five seeds,
that is about 1.1 points when only problems are resampled, which holds these five seeds fixed. It is 2.5–3.4 points
when seeds are resampled too, which is the relevant figure for a claim about training runs in general. The observed
1.3 points exceeds the first but not the second. Effects the size of the training-set gaps, about 10 points, would have been seen
clearly; effects of 1–2 points, the size observed, cannot be told apart from none. Sampling of attempts contributes a
standard error of 0.28–0.30 of the total 0.39–0.40. More attempts would therefore help little, and more problems and
more seeds would help more.

<img src="figures/paper/fig24_hard_puzzles_final_weights.png" alt="Figure 24" width="85%">

*Figure 24. The same re-evaluation for the hard-puzzle companion (round-48 weights, seeds 2–3): separate states minus
one shared state. Faint points: seeds; large point: mean with a 95% interval over problems. On the training problems
separate states lead by 8.6 points; on held-out problems by 0.3.*

The hard-puzzle runs show the same pattern (Figure 24). Re-evaluated with many attempts, separate states scored 8.6
points above the shared state on the training problems (mean of two seeds, interval [+4.0, +14.1]). On held-out
problems they scored 0.3 points above it ([−0.9, +1.7]).

**The limit this sets.** The interference and its repair are established on the problems the model trains on. Whether
they matter for generalization to unseen problems is open. Three changes would settle it:
- a longer horizon (the main study saw held-out differences after 128 rounds, against 48–64 here);
- hundreds of held-out problems, so that a 1-point difference becomes detectable;
- more seeds, since the seed-to-seed spread dominates the uncertainty.

*Note added 2026-11-24, rewritten 2026-11-25 (Appendices E and F).* The first two changes were made: 301 held-out
problems and 128 rounds, with two seeds. No held-out gap was found at round 64, 96 or 128. After round 64 the two
seeds disagree, and in seed 2 the shared state scored highest. More seeds are now the clear limit: about 9 per setup
would find a 2-point gap.

## 7. Discussion

**What the study establishes.** Under Adam, two tasks with near-perpendicular gradients are coupled through the
shared per-weight divisor. The task with the smaller summed squared gradient takes a step reduced by about the square
root of its share. In sparse-reward GRPO on hard problems, the step on gradient-carrying steps sits near a threshold:
cuts to a quarter or a half stall learning in 48 rounds. A companion with larger, more frequent gradients is therefore
enough to stop the hard task. Within 48 rounds the cut did not fade as the easy puzzles were learned, because a
companion below about 90% success still produces mixed groups on most steps. Removing the shared divisor restores the step in every seed and,
over five seeds, training-set learning on average. The one seed that lagged is explained, with the caveats of Section
4.6, by a chance event. Learning in this regime is carried by a few problems that take off at random times, so
seed-to-seed spread is large and single-seed comparisons mislead: the noise floor among the three core setups was
9.3 points.

*Note added 2026-11-24, rewritten 2026-11-25 (Appendices F and G).* After round 64 the shared state's step stayed
cut to less than half on average, but the shared-state run caught up on the training problems: fully in seed 2, partly in seed
3. So the stall described here holds for the first 64 rounds; late in training the step size does not by itself set
the pace of learning. A rescue that switched the shared-state run to separate states at round 64 did not restore the
step, because its new states copied the easy puzzles' large divisor. Whether the damage is reversible is therefore
still open.

**Optimizer choices for GRPO, ranked by the evidence here.**
1. *Separate second moments per task (or per reward source)* — tested. Restores the hard-math step in every seed and
   training-set learning on average over five seeds. Costs one extra pair of Adam moments (1.72 billion weights × 2
   moments × 4 bytes = 13.8 GB for this model).
2. *Watch the step on gradient-carrying steps, not total movement* — tested, one seed. A halved learning rate stalls
   hard learning; a doubled one gains nothing and costs general math; skipping empty steps halves the summed update
   without stalling. The standard learning rate was the best of the three tested, and halving it stalled learning, so
   a mechanism that shrinks one task's update by a similar factor risks a stall (the earlier study's related-math run,
   cut to 0.45 without a stall, is the exception noted in Section 5.5).
3. *Clip each task's gradient separately, not one global clip* — tested only as part of separate states. A global clip
   is not the cause of the cut, and removing it makes the cut stronger.
4. *A shorter second-moment memory* — tested, one seed: no benefit while the companion keeps producing gradients.
5. *Stepping only when a gradient arrives* — tested, one seed: halves the summed update; learning about unchanged.
6. *Rescale the tasks to equal gradient size, or change loss averaging* — predicted only. The simulation shows that
   equal gradient size removes the cut under one shared state. Token-level loss averaging, which weights long answers
   more, should raise hard math's share; it was not tested.

## 8. Limitations

- **Scope of models and tasks.** One model (Qwen3-1.7B) and one optimizer setting (one run at β2 = 0.95). Two puzzle
  companions here, plus one math companion from the main study.
- **Seeds and horizon.** 48–64 rounds. Five seeds for the core comparison, of which three for the pre-set tests; one
  or two seeds elsewhere; no pooled tests.
- **Pre-set checks stricter than the variation.** The validity checks were stricter than the run-to-run variation in
  how many steps carry a hard-math gradient. H2 in seed 2 is therefore "invalid", and H3 "undecided" (H3 also fails its
  puzzle condition in two seeds), while the success numbers agree with the account; we report both and keep the rule's
  verdict.
- **Training fit, not held-out ability.** Training success measures fit to 32 problems revisited every 8 rounds. The
  held-out re-evaluation is the measure of ability, and its power is limited (Section 6).
- **Probe likelihoods.** The likelihood of stored reference solutions falls when hard math is learned (−0.04 to −0.18
  over 48 rounds for hard math alone), so it measures distance from the base model's answer style, not skill. It is
  not used as evidence of learning here.
- **Truncation.** Answers longer than 8,192 tokens earn nothing, which penalises the setups that learn most.
- **Floor effect.** Hard-math success sits near the base model's level in the stalled runs, so the sufficiency test
  shows that the cut produces a stall, not that nothing else contributes.
- **Exploratory analyses.** Most analyses beyond the pre-set tests were chosen after seeing the data and are
  exploratory: the law's offset, the dose response, the seed-4 account, and the audit's diagnostics.
- **One deviation.** Runs were placed on two variants of the A100-80GB card (PCIe and SXM4), sometimes within one
  seed's comparison. At identical weights and sampling seeds the two variants produced bit-identical samples in 10 of
  10 pairs, so the variant did not change the computation.

**Open questions.**
1. Does the coupling matter for generalization? This needs a longer horizon, hundreds of held-out problems and more
   seeds (Section 6).
2. Why does the measured step exceed √(share) by about a third with easy puzzles (Section 5.3)?
3. Why did a cut to about 0.45 not stall the earlier study's related-math run, while halving the learning rate stalled
   hard math alone (Section 5.5)?
4. How much of the repair comes from the separate second moment and how much from the separate clip? A run with
   separate states and one global clip would tell (Section 4.5).
5. Would a loss that also bounds the ratio of wrong-answer tokens (a "dual clip") remove the gradient spikes of
   Section 4.6?

## 9. Related work

Each paper was read through its arXiv HTML full text, in part. We cite only what we read verbatim; the reading coverage
of each paper is recorded with the study's records (see Appendix B).

**AdaTask** (Yang et al., AAAI 2023) argues that with a shared adaptive optimizer, a task with larger accumulated
squared gradients "would dominate both the overall accumulative gradients and the learning rate", so that a task
trained jointly may be "optimized much slower" than alone. Its fix keeps a separate squared-gradient accumulator per
task for every shared parameter, and for Adam also a separate first moment, summing the per-task updates. The evidence
is supervised multi-task learning: synthetic regression, CityScapes depth and segmentation, and two recommendation
datasets. It gives no quantitative law and has no reinforcement-learning or language-model experiments. Our
separate-state setup is AdaTask's Adam variant, with a per-task gradient clip added.

**Imbalanced gradients in multi-task RL post-training** (Wu et al.). With GRPO on Qwen2.5-3B/7B and Llama-3.2-3B over
several task families, squared gradient norms differ between tasks by up to 33 times, and this is "not attributable"
to differences in learning gains. Sampling tasks in proportion to gradient size does not help on average. The text we
read does not discuss the optimizer's state; its reading that a large-gradient task is "effectively trained as if its
learning rate were 5.7× higher" is the plain-gradient view. Under a shared Adam state our law gives the converse: a task
with 33 times smaller squared gradients, arriving as often, would keep about √(1/34) ≈ 0.17 of its step. The paper also
finds no relation between response length and gradient size, which weakens our length explanation (Section 5.5).

**SFT conflicts, RL coexists** (Zhu et al.). Under GRPO on DeepSeek-R1-Distill-Qwen-1.5B, cross-task gradient cosines
average around 10⁻⁵, against 10⁻¹–1 under supervised fine-tuning, and RL interference is bounded by within-group
variance. Their interference measure is built on raw gradients, and the parts we read never mention Adam. Our runs
show that near-perpendicular gradients still couple through the shared second moment, which a cosine-based measure
cannot see. Their remedy, training tasks separately and merging the weight changes, also separates the optimizer
states; the parts we read do not discuss this.

**Multi-Task GRPO** (Ramesh et al.) reports that joint GRPO "often leads to imbalanced outcomes" and reweights tasks
toward the worst one, with a sampler that keeps the intended task ratio after zero-gradient groups are filtered (Qwen-2.5-3B
on Countdown, Zebra and ARC). Its explanation, that tasks with more zero-gradient groups contribute fewer updates, is one
of the two inputs of our hard-math share. It does not analyse Adam's state.

**Loss aggregation** (λ-GRPO, Dr. GRPO, DAPO). GRPO averages token terms within each answer, so every answer carries
the same total weight regardless of length. Dr. GRPO argues this favours short correct answers and penalises long wrong
ones less. DAPO averages over all tokens of a group, so long answers carry more weight. λ-GRPO writes all three as one
weighting and learns a length preference. None of the three discusses gradient size per task or the optimizer's state.
Under token-level averaging the long hard-math answers would carry more weight and, by the law, take a larger step
(predicted only).

**Ray interference** (Schaul et al., 2019) explains learning plateaus by negative interference between objective
components combined with on-policy coupling, in which progress on one component starves another of data. Interference
there is defined on raw gradient cosines, and the optimizer is not analysed. Our mechanism needs no negative cosine. The
two can act together: a stalled task produces fewer mixed groups and therefore fewer gradients.

**POPE** (Qu et al., 2026) reports that mixing easy problems into hard-math GRPO lowers hard-set pass@1 from 13.55 to 8.22
on Qwen3-4B-Instruct, attributes this to ray interference, and guides exploration with prefixes of reference solutions.
It does not discuss the optimizer. Whether part of its effect is the shared-state step cut is not known; its easy
problems are math, closer to our related-math case, where the cut was milder.

**PopArt, PCGrad and GradNorm.** PopArt normalises value targets per task because update size scales with each task's
return scale. PCGrad projects gradients only when they conflict, so it leaves near-perpendicular gradients, our case,
unchanged. GradNorm tunes loss weights so that task gradient norms move toward a common target. Balancing gradient norms
would also equalise the Adam share, so GradNorm would act on our mechanism indirectly (predicted).

| Paper | What it shows | What we add, or where we differ |
|---|---|---|
| AdaTask | A shared adaptive state lets the large-gradient task shrink the others' learning rate; separate per-task states fix it (supervised) | The same mechanism measured in GRPO on a language model; a quantitative law tested per block; a causal test; the fix is theirs |
| Wu et al. | Up to 33× squared-gradient imbalance across tasks in GRPO | How a shared Adam state turns an imbalance into a step cut for the smaller task |
| Zhu et al. | RL task gradients nearly orthogonal; interference variance-limited | Orthogonal gradients still interfere through the optimizer's second moment |
| Multi-Task GRPO | Tasks with more zero-gradient groups get under-trained | Arrival rate enters the share; the cut also needs gradient size and acts at equal task weights |
| λ-GRPO, Dr. GRPO, DAPO | Loss aggregation sets how answers of different length are weighted | Aggregation may set the gradient-size ratio between tasks, and so the share (untested) |
| Ray interference | Plateaus from negative interference plus on-policy coupling | A coupling that needs no negative cosine |
| POPE | Easy problems mixed in stall hard problems in GRPO | One candidate mechanism, the step cut through the shared state |
| PopArt, PCGrad, GradNorm | Scale-driven dominance; conflict-driven interference | PCGrad cannot help perpendicular gradients; per-task normalisation of the optimizer state is the direct fix |

**What is and is not new.**
- *Already in prior work.* That a shared adaptive state lets the larger-gradient task shrink the others' learning rate,
  and that per-task states fix it, is AdaTask's argument and method; separate optimizer states are AdaTask's idea, not
  ours. Large gradient imbalances in multi-task GRPO, the role of zero-gradient groups, the slowing of hard problems by
  easy ones, and near-orthogonal RL task gradients are each documented in the papers above.
- *Not found in the papers we read.* We found:
  - no attribution of a slowdown in RL post-training to Adam's shared second moment;
  - no quantitative law for the step;
  - no test of separate optimizer states in RL post-training of a language model;
  - no causal test that a step cut alone reproduces the slowdown;
  - no prior statement that perpendicular task gradients still interfere through the optimizer in GRPO.

  The search was limited to nine papers and three classic multi-task methods, read in part. A paper we did not read
  could contain any of these.

## 10. Conclusion

When hard math and easy word puzzles share one Adam state under GRPO, the puzzles' larger and more frequent gradients
fill the optimizer's divisor. The hard-math step shrinks to about the square root of hard math's share, to between an
eighth and two fifths of its size alone. That cut alone is enough to stall hard-math learning on the training problems: hard math trained
alone with the same small step stalls in the same way. Keeping a separate Adam state per task gives the full step back
in every seed and, averaged over five seeds, brings training-set learning to the level of hard math trained alone; one
seed lagged after a chance event. The pre-set test of this repair is undecided, because two of its pre-registered conditions
failed. With hard puzzles the same mechanism acts more weakly. On unseen problems, neither the slowdown nor the repair
is clearly measurable after 48–64 training rounds with 32 held-out problems. Whether this optimizer coupling matters for generalization
is the main open question, and a longer horizon with many more held-out problems and seeds would settle it.

*Note added 2026-11-24, rewritten 2026-11-25 (Appendices E–H).* A longer horizon and 301 held-out problems did not
settle the held-out question: with two seeds, no gap was found at any round up to 128. The follow-up also limits this
conclusion's claim that the cut alone is enough to stall hard-math learning on the training problems. The cut lasts
to round 128, but the stall holds for the first 64 rounds only. Past round 64, the stall is not supported in seed 2
and is weaker in seed 3. Whether the slowdown is reversible is still open, and more seeds are the main remaining
requirement.

---

## Appendix A. Full tables

F-numbers and D-numbers in the tables refer to the study's findings and decision logs (Appendix B).

**A.1 Core comparison, hard-math training success (%), per seed.** Recovery is (separate − shared) / (alone − shared).

| Seed | Rounds | Hard math alone | Shared state | Separate states | Alone − shared | Separate − alone | Recovery |
|---|---|---|---|---|---|---|---|
| 2 | 33–48 | 9.7 | 3.6 | 16.9 | +6.1 | +7.2 | 2.19 |
| 3 | 33–48 | 14.5 | 5.9 | 14.6 | +8.6 | +0.2 | 1.02 |
| 4 | 33–48 | 12.6 | 5.2 | 7.6 | +7.4 | −5.0 | 0.33 |
| 5 | 33–48 | 12.1 | 4.4 | 14.6 | +7.7 | +2.5 | 1.33 |
| 6 | 33–48 | 10.6 | 3.8 | 11.5 | +6.8 | +0.9 | 1.13 |
| mean 2–6 | 33–48 | 11.9 | 4.6 | 13.1 | +7.3 | +1.2 | — |
| 2 | 49–64 | 15.0 | 4.2 | 18.6 | +10.8 | +3.5 | 1.32 |
| 3 | 49–64 | 22.7 | 7.8 | 17.8 | +14.8 | −4.9 | 0.67 |
| 4 | 49–64 | 19.1 | 10.0 | 8.5 | +9.2 | −10.6 | −0.16 |

**A.2 Final-weights re-evaluation, pass@1 (%).**

| Seed (final round) | Held-out: alone / shared / separate | Training problems: alone / shared / separate |
|---|---|---|
| 2 (64) | 3.5 / 3.7 / 4.4 | 14.8 / 8.7 / 21.6 |
| 3 (64) | 4.7 / 4.7 / 4.9 | 25.9 / 10.4 / 19.1 |
| 4 (64) | 9.1 / 5.7 / 3.7 | 21.9 / 12.4 / 10.1 |
| 5 (48) | 6.9 / 3.5 / 7.1 | 15.3 / 6.2 / 22.0 |
| 6 (48) | 3.0 / 3.1 / 4.2 | 12.6 / 4.5 / 17.5 |
| hard puzzles, seed 2 (48), shared / separate | 4.1 / 5.7 | 5.8 / 13.8 |
| hard puzzles, seed 3 (48), shared / separate | 7.0 / 6.1 | 10.8 / 20.1 |

**A.3 Single-task and mechanism runs, seed 2, hard-math training success in rounds 33–48 (%).** Hard math alone 9.7;
learning-rate cut 2.7 (first run), 2.4 (rerun); halved learning rate 3.8; doubled 8.1; no step without a hard gradient
8.5; hard math alone with β2 = 0.95 12.2; shared state with β2 = 0.95 6.3. Seed 3: learning-rate cut 5.3 (shared state
5.9, alone 14.5).

**A.4 Step per gradient-carrying step, relative to hard math alone (rounds 1–48, first step excluded).**
- Shared state with easy puzzles: 0.24, 0.26, 0.25, 0.26, 0.21 (seeds 2–6).
- Separate states: 1.03, 0.86, 1.04, 1.07, 0.93.
- Shared state with hard puzzles: 0.36, 0.29; separate states with hard puzzles: 0.95, 1.00.
- Shared state with β2 = 0.95: 0.25.
- Learning-rate cut: 0.23 (seed 2), 0.34 (seed 3); its rerun: 0.24.
- Halved learning rate: 0.50; doubled: 2.09.
- No step without a hard gradient: 0.95.

The per-block law table (138 rows: run, seed, block, measured, predicted) and its per-run summary are in
`reports/tables/law.md`.

**A.5 Other quantities quoted in the text.**

| Quantity | Value | Finding |
|---|---|---|
| Earlier study, related math vs hard math alone, hard-math success, rounds 49–128 (seed 1) | 26.3% vs 24.0% | F6 |
| Hard-math answer length, learning-rate cut vs shared state (seed 2, blocks 6–8) | 2.2–2.5k vs 2.1–2.6k tokens | F26 |
| MATH-500 pass@1 at round 48, learning rate doubled vs hard math alone (400 attempts) | 69.8% vs 78.8% | F28 |
| MATH-500 pass@1 at round 48, alone / shared / separate | seed 2: 78.8 / 77.0 / 81.8%; seed 3: 76.3 / 74.8 / 78.8% | F16, F18 |
| Easy-puzzle training success, rounds 33–48: shared / separate (seeds 2–4); puzzles alone (seed 2) | 84.5, 80.7, 86.4 / 80.6, 81.7, 86.5; 88.8% | `summary.md` |
| Main study, hard math alone minus easy-puzzle run, training success rounds 33–48 (seeds 0, 1) | 9.8, 4.0 points | F5 |
| Mixed hard-math groups per round, seed 4, rounds 17–32: separate states vs alone | 2.00 vs 1.69 | F31 |
| Seed 3, block 5, separate states: gradient-carrying steps vs alone; update per gradient-carrying step | 15 vs 22; 1.10× | F16 |
| Easy-puzzle steps with a gradient, seed 2 shared state, blocks 1–6 (of 32) | 32, 30, 27, 28, 22, 23 | F17 |
| Summed update, rounds 1–48: separate states vs shared state (total); puzzle part | 4.7–5.0 vs 3.3–3.9; 3.13–3.24 vs 3.15–3.69 | F32 |
| Separate-state step ratio in band 0.8–1.25, blocks 1–6 | seed 2: 4 of 6; seed 3: 3 of 6; seed 4: 6 of 6 | F18, F23 |
| Easy-puzzle training success, separate states minus puzzles alone, rounds 33–48 | −8.2, −7.0, −2.2 (seeds 2–4) | F32 |
| Hard-puzzle runs, hard-math success rounds 33–48: alone / shared / separate | seed 2: 9.7 / 5.8 / 9.5; seed 3: 14.5 / 8.7 / 12.5 | F22 |
| Hard-puzzle shared state, block step ratio per block (first step included) | seed 2: 0.57, 0.38, 0.36, 0.32, 0.30, 0.33; seed 3: 0.29–0.35 | F22 |
| Hard puzzles alone, training success per block | 0.09, 0.16, 0.38, 0.42, 0.52, 0.58 | F13 |
| Seed 4: correct answers by which separate states trailed alone, rounds 33–48; share from problem 2215 | 51; 16 | F31 |
| Spikes above 5 (pre-clip norm) in the study; from problem 2215 | 11; 8 | F31 |
| Seed-4 recovery: all problems / without problem 2215 / without each seed's top 3 | 0.33 / 0.44 / 0.61 | F32 (D6) |
| Top-3 problems' share of hard-math-alone correct answers, rounds 33–48 | 40–47% | F31 |
| Gradient cosine between tasks, steps with both: median |cos|, 90th percentile, signed mean | 0.014–0.020, ≤ 0.046, within ±0.008 | F32 (D9) |
| Layer-resolved prediction relative to the global one | 1.01–1.06 | `law.md` |
| Probe-likelihood change of hard math alone, rounds 1–48 | −0.04 to −0.18 | F32 (D10) |
| Round-1 samples identical across the two GPU variants | 10 of 10 pairs | D31 |
| Power: standard error of the held-out mean difference (problems / seeds and problems); attempt-sampling part | 0.39–0.40 / 0.88–1.20; 0.28–0.30 | `heldout.md` |

## Appendix B. Traceability

F-numbers are entries of the study's findings log (`artifacts/FINDINGS.md`), D-numbers entries of its decision log
(`artifacts/DECISIONS.md`). Run directories are named `s01-<setup code>-s<seed>`; the setup codes are listed in
Appendix C.

| Claim | Finding | Result files |
|---|---|---|
| Simulation (Figure 2) | F1 | `artifacts/sim/output.txt` |
| Main-study logs (Figure 3) | F4, F6 | `reports/old_runs/old_runs.json` |
| Pools, probes, base model (Figure 4) | F7, F9, F11 | `artifacts/results/s01-pools/`, `s01-base-eval/` |
| Protocol and precision | F8, F10 | `artifacts/results/s01-canary/` |
| Puzzles alone | F12, F13 | `artifacts/results/s01-peasy-s2/`, `s01-phard-s2/` |
| Slowdown and repair, seeds 2–4 (Figures 5, 6) | F14, F16, F18, F20, F23, F24 | `artifacts/results/s01-{h,u,usep}-s{2,3,4}[-x64]/` |
| Seeds 5–6 (Figure 5) | F30 | `artifacts/results/s01-{h,u,usep}-s{5,6}/` |
| No clipping, one task per step (Figure 20) | F15 | `s01-unoclip-s2/`, `s01-ualt-s2/` |
| β2 = 0.95 (Figure 18) | F17 | `s01-ub2-s2/`, `s01-hb2-s2/` |
| No step without a gradient (Figure 19) | F19 | `s01-hevent-s2/` |
| Learning-rate cut and rerun (Figures 10, 11) | F21, F26, F27 | `s01-hyoked-s2/`, `s01-hyoked2-s2/`, `s01-hyoked-s3/` |
| Hard puzzles (Figure 17) | F13, F22 | `s01-uh-s{2,3}/`, `s01-uhsep-s{2,3}/` |
| Dose response (Figure 12) | F25, F28 | `s01-hlr05-s2/`, `s01-hlr2-s2/`; `reports/tables/diagnostics.md` (D2) |
| Seed 4 (Figures 15, 16) | F31 | `reports/tables/seed4.md`, `diagnostics.md` (D6) |
| Held-out caveat and verified numbers | F29 | `artifacts/audits/2026-11-23-independent-review.md` |
| Audit corrections and diagnostics (Figure 14) | F32 | `artifacts/audits/2026-11-23-final-audit.md`, `reports/tables/diagnostics.md` |
| Held-out re-evaluation (Figures 22, 23) | F33 | `artifacts/results/s01-hx-*/`, `reports/tables/heldout.md` |
| Hard-puzzle re-evaluation (Figure 24) | F34 | `artifacts/results/s01-hx-hpz/` |
| The law (Figure 21) | F6, F14, F22, F32 | `reports/tables/law.md`, `law.json` |
| GPU variants | DECISIONS D31 | `artifacts/results/*/run.json` |
| Related work, reading coverage | — | `artifacts/project-instructions.md` §13; report v1 section 10 (`reports/archive/report-v1.md`) |

Every figure is rebuilt by `reports/build/paper_figs.py`, with colours and names from `reports/build/style.py`.

## Appendix C. Run inventory

Every job in the ledger: final state, rounds in its record, hours used, and estimated cost (run time × the list price
recorded at submission; the provider's metered total was $270.58). Training runs are named
`s01-<setup>-s<seed>`, with these setup codes:

| Code | Setup |
|---|---|
| h | hard math alone |
| u | shared state with easy puzzles |
| usep | separate states with easy puzzles |
| uh | shared state with hard puzzles |
| uhsep | separate states with hard puzzles |
| hyoked, hyoked2 | learning-rate cut, and its rerun |
| hlr05, hlr2 | halved and doubled learning rate |
| hevent | no step without a hard gradient |
| hb2, ub2 | β2 = 0.95 pair |
| unoclip | no clipping |
| ualt | one task per step |
| peasy, phard | puzzles alone |

A `-x64` suffix is the continuation to round 64. `hx` jobs are re-evaluations; `wbx`, `wbup`, `hashes`, `tests`,
`verify`, `canary`, `pools` and `mx-smoke` are exports, uploads, checks and harness tests. Three jobs produced nothing
usable and were rerun:
- the first `s01-pools` attempt (a generator parameter out of range);
- the first `s01-hlr2-s2` attempt (preempted before its first checkpoint);
- one `s01-tests` attempt (a non-idempotent test phase).

The `s01-hx-s4` and `s01-hx-s5` jobs timed out after two of their three models, and `s01-hx-tail` completed them.

| job | jobs submitted | final states | resource | rounds in the record | hours | estimated cost ($) |
|---|---|---|---|---|---|---|
| mx-smoke | 2 | COMPLETED | cpu | – | 0.00 | 0.00 |
| mx-smoke-dep | 2 | COMPLETED | cpu | – | 0.00 | 0.00 |
| mx-smoke-gpu | 2 | COMPLETED | T4 | – | 0.00 | 0.00 |
| mx-smoke-resume | 2 | COMPLETED | cpu | – | 0.02 | 0.00 |
| s01-base-eval | 1 | COMPLETED | A100-80GB | – | 0.15 | 0.46 |
| s01-canary | 1 | COMPLETED | A100-80GB | 3 | 0.43 | 1.44 |
| s01-h-s2 | 1 | COMPLETED | A100-80GB | 48 | 1.84 | 6.23 |
| s01-h-s2-x64 | 1 | COMPLETED | A100-80GB | 64 | 0.81 | 2.74 |
| s01-h-s3 | 1 | COMPLETED | A100-80GB | 48 | 1.46 | 4.95 |
| s01-h-s3-x64 | 1 | COMPLETED | A100-80GB | 64 | 0.60 | 2.03 |
| s01-h-s4 | 1 | COMPLETED | A100-80GB | 48 | 1.86 | 6.31 |
| s01-h-s4-x64 | 1 | COMPLETED | A100-80GB | 64 | 1.08 | 3.67 |
| s01-h-s5 | 1 | COMPLETED | A100-80GB | 48 | 2.51 | 8.51 |
| s01-h-s6 | 1 | COMPLETED | A100-80GB | 48 | 1.78 | 6.02 |
| s01-hashes | 1 | COMPLETED | cpu | – | 0.08 | 0.04 |
| s01-hb2-s2 | 1 | COMPLETED | A100-80GB | 48 | 1.55 | 5.26 |
| s01-hevent-s2 | 1 | COMPLETED | A100-80GB | 48 | 1.80 | 6.11 |
| s01-hlr05-s2 | 1 | COMPLETED | A100-80GB | 48 | 1.45 | 4.91 |
| s01-hlr2-s2 | 2 | COMPLETED, FAILED | A100-80GB | 48 | 1.80 | 6.09 |
| s01-hx-hpz | 1 | COMPLETED | A100-80GB | – | 2.64 | 8.94 |
| s01-hx-s2 | 1 | COMPLETED | A100-80GB | – | 1.90 | 6.44 |
| s01-hx-s3 | 1 | COMPLETED | A100-80GB | – | 1.81 | 6.13 |
| s01-hx-s4 | 1 | TIMEOUT | A100-80GB | – | 2.01 | 6.80 |
| s01-hx-s5 | 1 | TIMEOUT | A100-80GB | – | 2.01 | 6.80 |
| s01-hx-s6 | 1 | COMPLETED | A100-80GB | – | 1.46 | 4.96 |
| s01-hx-tail | 1 | COMPLETED | A100-80GB | – | 1.66 | 5.64 |
| s01-hyoked-s2 | 1 | COMPLETED | A100-80GB | 64 | 1.87 | 6.36 |
| s01-hyoked-s3 | 1 | COMPLETED | A100-80GB | 64 | 2.13 | 7.21 |
| s01-hyoked2-s2 | 1 | COMPLETED | A100-80GB | 64 | 1.88 | 6.38 |
| s01-peasy-s2 | 1 | COMPLETED | A100-80GB | 48 | 0.75 | 2.54 |
| s01-phard-s2 | 1 | COMPLETED | A100-80GB | 48 | 1.00 | 3.40 |
| s01-pools | 2 | COMPLETED, FAILED | A100-80GB | – | 1.45 | 4.55 |
| s01-tests | 6 | COMPLETED, FAILED | cpu | – | 0.55 | 0.28 |
| s01-u-s2 | 1 | COMPLETED | A100-80GB | 48 | 1.71 | 5.81 |
| s01-u-s2-x64 | 1 | COMPLETED | A100-80GB | 64 | 0.62 | 2.12 |
| s01-u-s3 | 1 | COMPLETED | A100-80GB | 48 | 1.83 | 6.20 |
| s01-u-s3-x64 | 1 | COMPLETED | A100-80GB | 64 | 0.65 | 2.20 |
| s01-u-s4 | 1 | COMPLETED | A100-80GB | 48 | 1.95 | 6.61 |
| s01-u-s4-x64 | 1 | COMPLETED | A100-80GB | 64 | 0.88 | 2.97 |
| s01-u-s5 | 1 | COMPLETED | A100-80GB | 48 | 1.85 | 6.27 |
| s01-u-s6 | 1 | COMPLETED | A100-80GB | 48 | 1.64 | 5.55 |
| s01-ualt-s2 | 1 | COMPLETED | A100-80GB | 12 | 0.40 | 1.36 |
| s01-ub2-s2 | 1 | COMPLETED | A100-80GB | 48 | 1.88 | 6.37 |
| s01-uh-s2 | 1 | COMPLETED | A100-80GB | 48 | 1.89 | 6.42 |
| s01-uh-s3 | 1 | COMPLETED | A100-80GB | 48 | 2.10 | 7.12 |
| s01-uhsep-s2 | 1 | COMPLETED | A100-80GB | 48 | 2.68 | 9.10 |
| s01-uhsep-s3 | 1 | COMPLETED | A100-80GB | 48 | 2.11 | 7.16 |
| s01-unoclip-s2 | 1 | COMPLETED | A100-80GB | 12 | 0.41 | 1.38 |
| s01-usep-s2 | 1 | COMPLETED | A100-80GB | 48 | 2.72 | 9.23 |
| s01-usep-s2-x64 | 1 | COMPLETED | A100-80GB | 64 | 1.17 | 3.97 |
| s01-usep-s3 | 1 | COMPLETED | A100-80GB | 48 | 2.61 | 8.87 |
| s01-usep-s3-x64 | 1 | COMPLETED | A100-80GB | 64 | 1.07 | 3.63 |
| s01-usep-s4 | 1 | COMPLETED | A100-80GB | 48 | 2.23 | 7.54 |
| s01-usep-s4-x64 | 1 | COMPLETED | A100-80GB | 64 | 1.02 | 3.47 |
| s01-usep-s5 | 1 | COMPLETED | A100-80GB | 48 | 2.54 | 8.61 |
| s01-usep-s6 | 1 | COMPLETED | A100-80GB | 48 | 2.01 | 6.83 |
| s01-verify-data | 1 | COMPLETED | cpu | – | 0.04 | 0.00 |
| s01-verify-wandb | 1 | COMPLETED | cpu | – | 0.00 | 0.00 |
| s01-wbup-01 | 1 | COMPLETED | cpu | – | 0.02 | 0.00 |
| s01-wbx-01 … s01-wbx-08 | 9 | COMPLETED, FAILED | cpu | – | 0.00 | 0.00 |
| **total** | | | | | | **270.01** |

## Appendix D. Figures not used in this report

All figures in `reports/figures/paper/` are used above. The other figures in `reports/figures/` were made for working
notes and are superseded by the paper figures, which follow the readability rules:

| File | Reason left out |
|---|---|
| J_hard.png, J_hard_panels.png | superseded by Figures 5, 6, 10, 17 (one message per figure) |
| J_puzzle.png | superseded by Figure 13 |
| U_hard.png, U_total.png | superseded by Figure 7; total step is stated in Section 4.5 |
| R_vs_S.png, law_R_vs_S.png | superseded by Figure 21 |
| hard_share.png | superseded by Figure 8 |
| gnorm_hard_pre.png, gnorm_comp_pre.png, gnorm_hard_post.png | superseded by Figure 9 |
| hard_tokens.png, hard_trunc.png | superseded by Figure 14 |
| heldout_pass1.png | superseded by Figures 23 and 22 |
| per_problem.png | superseded by Figure 15 |
| lik_hard_train.png, lik_hard_heldout.png, lik_easy.png, lik_hardpz.png, proj_dH.png | probe likelihoods measure distance from the base model's answer style, not skill (Section 8) |
| dist_base.png | weight distance is shown for the run where it matters (Figure 19) |
| diag_step_exclusion.png | the step-exclusion sensitivity is stated in Section 5.3 |
| wandb/round/*.png, wandb/step/*.png (168) | offline copies of every metric logged to Weights & Biases, kept as a backup of the online charts |

---

# What the follow-up found

A follow-up study continued two seeds of each core setup from round 64 to round 128. It scored them on 301
held-out problems. It also ran a "rescue": the shared-state run switched to separate Adam states at round 64. Appendices E to H give the details.

- **No effect found on unseen problems.** At rounds 64, 96 and 128, no difference between the setups was found on the
  held-out problems. With two seeds, this design could only have found a gap of about 3.7 points or more.
- **The shared-state run caught up late.** After round 64 the shared-state run caught up on the training problems,
  fully in seed 2 and partly in seed 3. Its hard-math step (the weight change caused by hard-math gradients) stayed cut to
  less than half of the step of hard math alone, on average, all the while. So late in training the step size does not by itself set the pace of learning.
- **The rescue did not test reversibility.** Copying the shared Adam state into the new separate states also copied
  the easy puzzles' large divisor (the running average of squared gradients that Adam divides by), so the
  hard-math step stayed small; this was a design fault of the experiment.
- **Late held-out scores partly measure answer length.** At round 128, up to 40% of held-out answers were cut at the
  token limit, and a cut answer counts as wrong.

**The follow-up's questions and answers.**

| Question | Plain answer | What it means for this report | How sure |
|---|---|---|---|
| Does the slowdown or the repair show on unseen problems by round 128? (E, F) | No gap was found at any round; after round 64 the two seeds disagree | Section 6 stands: no held-out effect is shown | Two seeds find only gaps of about 3.7 points or more |
| Does the training-set slowdown grow after round 64? (F) | No. It shrinks: to below zero in seed 2, by a third in seed 3 | The stall is shown for the first 64 rounds only | Clear in both seeds; why is not known |
| Does the shared state still cut the step after round 64? (F) | Yes, to less than half on average, in both seeds | Section 4.2 stands to round 128 | Clear: below 0.6 in every block |
| Can a shared-state run recover with separate states? (G) | Not answered: the copied state kept the step small | Reversibility stays open | The experiment could not test it |

The step cut and the late catch-up are clear; the held-out and rescue questions stay open.

---

## Appendix E. A larger held-out set, at round 64

**Question.** Section 6 could not detect a held-out slowdown or repair with 32 held-out problems. With 301 held-out
problems, does either show at round 64?

**Answer.** No. At round 64, hard math alone scored 1.3 points above the shared state on unseen problems, and
separate states scored 1.6 points above it. Both seeds point the same way. This design cannot tell gaps of that size
from zero: with two seeds it can only find a gap of about 3.7 points or more.

**What it means.** Section 6's conclusion stands with a set ten times larger. If the shared state costs anything on
unseen problems at round 64, the cost is too small for this design to find.

**Terms used in Appendices E to H.**
- *The three setups.* **Hard math alone** trains on hard math only. **Shared state** trains hard math together with
  easy word puzzles, with one Adam state for both tasks. **Separate states** trains the same two tasks with one Adam
  state per task.
- *Seed.* One training run of a setup, with its own random sampling. Seeds 2 and 3 are two independent repeats.
- *Pass@1.* The percentage of attempts that are correct, averaged over problems. Each held-out problem gets 8
  attempts. A difference in pass@1 is given in points.
- *Truncated answer.* An answer cut off at the limit of 8,192 tokens. It counts as wrong.
- *The two intervals.* The **general interval** asks: would other training runs of these setups show this gap? It
  includes the spread between seeds, and it is the one that counts. The **same-runs interval** asks only: do these
  two particular runs differ on these problems? It ignores the spread between seeds.
- *The rescue.* The shared-state run, continued from round 64 with separate states (Appendix G).

**Evidence.**

**Table E.1. Held-out pass@1 at round 64, per setup and seed (percent).**

| Setup | Seed 2 (%) | Seed 3 (%) |
|---|---|---|
| base model (before training) | 2.28 | 2.28 |
| hard math alone | 4.19 | 5.36 |
| shared state | 3.03 | 3.95 |
| separate states | 4.57 | 5.69 |

All three setups stay within about 3.5 points of the base model on unseen problems.

**Table E.2. Held-out differences at round 64 (pass@1 points).**

| Comparison | Seed 2 (points) | Seed 3 (points) | Mean (points) | General 95% interval (points) | Same-runs 95% interval (points) |
|---|---|---|---|---|---|
| hard math alone minus shared state (the slowdown) | +1.16 | +1.41 | +1.29 | −1.29 to +3.86 | +0.42 to +2.14 |
| separate states minus shared state (the repair) | +1.54 | +1.74 | +1.64 | −0.94 to +4.22 | +0.75 to +2.53 |
| separate states minus hard math alone | +0.37 | +0.33 | +0.35 | −2.27 to +2.98 | −0.66 to +1.35 |

Every general interval includes zero; the same-runs intervals show that these particular runs do differ.

The same-runs intervals of the slowdown and the repair exclude zero. So these two pairs of runs do differ on unseen
problems, by 1 to 2 points, in the direction the main study expected. That is a statement about these runs only.

<img src="figures/appx-e-heldout-r64.png" alt="Figure E.1" width="100%">

*Figure E.1. At round 64 every held-out difference is small, and every general interval includes zero. Each column is
one comparison. Grey square: seed 2; grey triangle: seed 3. Black dot and bar: the mean of the two seeds and its
general 95% interval. The horizontal line marks no difference.*

*The held-out set.* It has 301 problems from Omni-MATH, the same source as the 32 training problems. Before
training, the base model solved each of them in 1 to 8 of 128 attempts. It includes the main study's 32
held-out problems, 174 problems from an earlier screening and 95 from a new screening. It excludes the training problems and any problem whose wording largely repeats a training
problem or a MATH-500 problem (a set used for routine checks of general math). The base model scored 2.34% on the main study's held-out problems and 2.28% on
the others, so the larger set is no easier or harder. A hand check of 20 graded answers found no grading error.

### How it was judged

The rule was written before any run on this set (decision D3). For each seed, take the difference in pass@1. The
general interval combines two spreads. The first is the spread between seeds, fixed in advance at 1.75 points from
the main study's five seeds. The second is the spread over problems, from 10,000 resamples of the 301 problems. A gap
counts as **found** if the mean is at least 1.5 points, the general interval excludes zero, and both seeds are
positive. It counts as **evidence against** if the whole general interval is below zero. If the general interval
includes zero, the design cannot tell the gap from zero. With two seeds, the smallest gap found with 80% probability
is about 3.7 points. A check with a larger seed spread of 3 points gave the same results everywhere. The follow-up
would have stopped after round 64 only if both the slowdown and the repair had been found.

---

## Appendix F. Continuing to round 128

**Question.** Does a held-out gap appear at rounds 96 or 128? Does the training-set slowdown grow from rounds 49–64
to the last 16 rounds?

**Answer.** No held-out gap was found at round 96 or 128. After round 64 the two seeds disagree. In seed 2 the
shared state scored highest on unseen problems; in seed 3 it scored lowest at the last round. The training-set
slowdown did not grow; it shrank. In seed 2 the shared-state run overtook hard math alone after round 88. In seed 3
the gap fell by about a third. All the while, the shared state's hard-math step stayed cut to less than half, on average.

**What it means.** The main study's stall holds for the first 64 rounds. Past round 64 it is not supported in seed
2 and is weaker in seed 3. Because the step stayed cut while the shared-state run caught up, the step size does not
by itself set the pace of learning late in training. Section 4.2 (the shared state cuts the step) holds to round 128.
On unseen problems nothing is shown either way.

**More terms.**
- *Block.* Eight consecutive training rounds. In one block, every one of the 32 training problems is trained once.
  Training success is given as a mean over a block.
- *The hard-math step.* The size of the weight change that hard-math gradients cause in one optimizer step. It is
  measured on the steps that carry a hard-math gradient. It is given as a fraction of the step of hard math alone in
  the same rounds and seed.
- *A step that carries a hard-math gradient.* An optimizer step in which at least one hard problem got both right
  and wrong answers; a problem with all answers right or all wrong gives no gradient. About 2.4 of the 4 steps of a
  round carry one, both for hard math alone and for the shared state.
- *Round.* One cycle of sampling answers and training on them. A round has 4 optimizer steps.

Every continuation resumed exactly; see Records and checks (Appendix H).

**Evidence: unseen problems.**

**Table F.1. Held-out pass@1 at rounds 96 and 128, per setup and seed (percent).**

| Setup | Round 96, seed 2 (%) | Round 96, seed 3 (%) | Round 128, seed 2 (%) | Round 128, seed 3 (%) |
|---|---|---|---|---|
| hard math alone | 4.69 | 5.07 | 3.49 | 7.35 |
| shared state | 7.35 | 5.07 | 8.14 | 5.52 |
| separate states | 4.11 | 6.19 | 4.73 | 8.43 |

In seed 2 the shared state leads at both rounds; in seed 3 it trails at round 128.

**Table F.2. Held-out differences at rounds 96 and 128 (pass@1 points).**

| Comparison | Round | Seed 2 (points) | Seed 3 (points) | Mean (points) | General 95% interval (points) | Same-runs 95% interval (points) |
|---|---|---|---|---|---|---|
| hard math alone minus shared state | 96 | −2.66 | +0.00 | −1.33 | −3.95 to +1.29 | −2.29 to −0.35 |
| hard math alone minus shared state | 128 | −4.65 | +1.83 | −1.41 | −4.08 to +1.26 | −2.49 to −0.31 |
| separate states minus shared state | 96 | −3.24 | +1.12 | −1.06 | −3.68 to +1.56 | −2.04 to −0.06 |
| separate states minus shared state | 128 | −3.41 | +2.91 | −0.25 | −2.95 to +2.45 | −1.41 to +0.93 |
| separate states minus hard math alone | 96 | −0.58 | +1.12 | +0.27 | −2.38 to +2.92 | −0.79 to +1.33 |
| separate states minus hard math alone | 128 | +1.25 | +1.08 | +1.16 | −1.56 to +3.88 | −0.02 to +2.41 |

Every general interval includes zero; for the slowdown and the repair, seed 2 is negative at both rounds.

At round 96 the mean slowdown on unseen problems was −1.3 points. At round 128 it was −1.4 points. This design
cannot tell gaps of that size from zero. The same-runs intervals of the slowdown are below zero at both rounds. So these
particular runs favour the shared state. The seed-2 runs drive this; in seed 3 the slowdown is zero or positive.

<img src="figures/appx-f-heldout-slowdown.png" alt="Figure F.1" width="100%">

*Figure F.1. On unseen problems the slowdown turns negative in seed 2 after round 64, and every general interval
includes zero. Each column is one evaluation round. Grey square: seed 2; grey triangle: seed 3. Black dot and bar:
the mean of the two seeds and its general 95% interval.*

<img src="figures/appx-f-heldout-repair.png" alt="Figure F.2" width="100%">

*Figure F.2. On unseen problems the repair also turns negative in seed 2 after round 64, and every general interval
includes zero. Read it as Figure F.1.*

The seed-2 lead of the shared state is broad. An independent check found that, at round 128, 97 problems favour the
shared state and 35 favour hard math alone. Without the 10 problems that favour the shared state most, its lead is
still 3.2 points. Truncation does not explain the lead. The seed-2 shared-state run truncates 23.7% of its answers,
against 12.0% for hard math alone. Counting only answers within 4,096 tokens, it still scores 5.4 points against 2.7. The seed-2 run of hard math alone is weak. Its held-out pass@1 fell from 4.69 to 3.49 between the two
late rounds.

**Evidence: the training problems.**

<img src="figures/appx-f-train-success-s2.png" alt="Figure F.3" width="100%">

*Figure F.3. In seed 2 the shared-state run overtakes hard math alone after round 88. The lines show hard-math
success on the training problems, as a mean per block. The dotted line marks round 64, where the follow-up starts.*

<img src="figures/appx-f-train-success-s3.png" alt="Figure F.4" width="100%">

*Figure F.4. In seed 3 the shared-state run gains on hard math alone after round 64 but stays below it. Read it as
Figure F.3.*

**Table F.3. Hard-math training success, first and last block of the follow-up (percent).**

| Setup | Rounds 57–64, seed 2 (%) | Rounds 57–64, seed 3 (%) | Rounds 121–128, seed 2 (%) | Rounds 121–128, seed 3 (%) |
|---|---|---|---|---|
| hard math alone | 15.0 | 26.0 | 18.4 | 31.4 |
| shared state | 5.7 | 7.8 | 24.6 | 24.2 |
| separate states | 17.0 | 17.8 | 26.0 | 33.4 |

The shared state gains the most in both seeds.

**Table F.4. The training-set slowdown, as a mean over two blocks (points).**

| Comparison | Seed 2, rounds 49–64 (points) | Seed 2, rounds 113–128 (points) | Seed 2, change (points) | Seed 3, rounds 49–64 (points) | Seed 3, rounds 113–128 (points) | Seed 3, change (points) |
|---|---|---|---|---|---|---|
| hard math alone minus shared state | +10.84 | −3.81 | −14.65 | +14.84 | +9.77 | −5.08 |
| separate states minus shared state | +14.36 | −0.49 | −14.84 | +9.96 | +11.82 | +1.86 |

The slowdown shrinks in both seeds; the lead of separate states shrinks in seed 2 only.

<img src="figures/appx-f-train-gap.png" alt="Figure F.5" width="100%">

*Figure F.5. The training-set slowdown falls below zero in seed 2 after round 88. In seed 3 it shrinks after round 96.
Each line is hard math alone minus shared state, per block. The dotted line marks round 64.*

<img src="figures/appx-f-step.png" alt="Figure F.6" width="100%">

*Figure F.6. The shared state keeps the hard-math step cut through round 128, while separate states keep it near
full size. Each line is the hard-math step as a fraction of the step of hard math alone, per block. The solid
horizontal line marks full size.*

**Table F.5. The hard-math step in rounds 65–128, as a fraction of the step of hard math alone.**

| Setup | Seed 2, mean (fraction) | Seed 2, range over blocks (fraction) | Seed 3, mean (fraction) | Seed 3, range over blocks (fraction) |
|---|---|---|---|---|
| shared state | 0.41 | 0.33 to 0.50 | 0.47 | 0.38 to 0.58 |
| separate states | 1.03 | 0.83 to 1.18 | 1.15 | 0.83 to 1.60 |

The shared state stays below one half on average and below 0.6 in every block; separate states stay near full size.
Why the training-set slowdown shrinks while the step stays cut is examined, as an exploratory analysis, after the
truncation evidence (Table F.7).

**Evidence: truncated answers.**

<img src="figures/appx-f-truncation.png" alt="Figure F.7" width="100%">

*Figure F.7. Truncated held-out answers become more common with training, most of all with separate states. Each
line is one run; the value is the share of its held-out answers that were cut at 8,192 tokens.*

**Table F.6. Truncated held-out answers, lowest and highest of the six core runs at each round (percent).**

| Round | Lowest run (%) | Highest run (%) |
|---|---|---|
| 64 | 0.4 | 15.6 |
| 96 | 1.4 | 27.6 |
| 128 | 6.4 | 40.2 |

At round 128 up to 40% of the answers of one run are cut, so late held-out scores partly measure answer length.

A truncated answer counts as wrong. So late held-out pass@1 understates what the model could solve with a longer token limit. This
analysis was not planned in advance.

**Evidence: why the slowdown shrinks (exploratory, added 2026-11-26).**

The cause is not known. Table F.7 shows what changes in the logs between the first and the last block of the
follow-up. This analysis was not planned in advance. It describes two seeds and does not test a cause.

**Table F.7. What changes from rounds 57–64 to rounds 121–128 (mean per block).**

| Quantity | Seed 2, rounds 57–64 | Seed 2, rounds 121–128 | Seed 3, rounds 57–64 | Seed 3, rounds 121–128 |
|---|---|---|---|---|
| Easy-puzzle success, shared state (%) | 94.7 | 95.3 | 89.6 | 96.1 |
| Puzzle update per round, shared state (norm) | 0.047 | 0.049 | 0.059 | 0.043 |
| Hard math's share of Adam's divisor, shared state (fraction) | 0.052 | 0.142 | 0.069 | 0.147 |
| Hard-math step, shared state ÷ hard math alone (fraction) | 0.39 | 0.50 | 0.36 | 0.56 |
| Steps per round with a hard-math gradient, shared state (of 4) | 2.00 | 2.50 | 2.12 | 3.00 |
| Steps per round with a hard-math gradient, hard math alone (of 4) | 2.38 | 2.25 | 2.75 | 2.25 |
| Hard-math update per round, shared state (norm) | 0.027 | 0.038 | 0.024 | 0.043 |
| Hard-math update per round, hard math alone (norm) | 0.083 | 0.069 | 0.085 | 0.058 |
| Hard-math update per round, shared state ÷ hard math alone (fraction) | 0.33 | 0.56 | 0.28 | 0.74 |
| Hard-math training success, shared state (%) | 5.7 | 24.6 | 7.8 | 24.2 |
| Hard-math training success, hard math alone (%) | 15.0 | 18.4 | 26.0 | 31.4 |

The shared state's hard-math update per round, relative to hard math alone, rises from about 0.3 to 0.56–0.74.
Part of this rise is its own update growing; part is the update of hard math alone falling.

*Terms.*
- *Update per round (norm).* The size (L2 norm) of the weight change that one task's gradients cause, summed over
  the 4 optimizer steps of a round. It counts both the step size and the number of steps that carry a gradient.
- *Hard math's share of Adam's divisor.* The part of Adam's second moment that comes from hard-math gradients,
  summed over all weights, as a fraction of the whole second moment. The rest comes from the puzzles.
- *Hard-math step.* As in Table F.5, but for one block. Table F.5 gives the mean over rounds 65–128, which is below
  one half. In the last block the step is about one half.

*One possible reading.* The easy puzzles kept their hold on the divisor. Their success was at about 90 to 96% in both
blocks. Their update per round did not fall in seed 2 and fell by about a quarter in seed 3. Hard math's share of the
divisor stayed below 15%, and the step stayed cut. In the shared-state run, three things rose together with its
hard-math success. Its steps with a hard-math gradient became more frequent. Hard math's share of the divisor about
doubled in seed 3 and nearly tripled in seed 2. Its step rose from about 0.4 to 0.50–0.56 of full size. Its own
hard-math update per round grew by a factor of 1.4 in seed 2 and 1.8 in seed 3.

At the same time the run of hard math alone slowed. Its hard-math update per round fell, to 0.83 of its earlier value
in seed 2 and to 0.69 in seed 3. On a log scale, this fall gives about a third of the rise of the ratio in both
seeds. Its success also levelled off. In seed 2 it stayed between 13 and 20% after round 49. In seed 3 it levelled off
after round 97, near 31 to 34%, so part of the change there may be a ceiling.

These changes went together; the logs cannot show which came first or which caused which. More hard-math success
does not by itself mean more steps with a hard-math gradient: in the run of hard math alone, success rose while
such steps became less frequent. The main study found that learning here is carried by a few problems that take off
at random times (Section 4.6). Two seeds cannot separate a general effect from these runs' histories. Table F.7 is
built by `reports/build/appx_f_recovery.py` from the follow-up's per-round summaries.

### How it was judged

The held-out comparisons use the rule of Appendix E, unchanged, at rounds 96 and 128. The question on
the training-set slowdown was written before the runs, but without a numeric rule. It is reported as a description.
Table F.7 and its reading were added on 2026-11-26, after the results were known, at the owner's request.

---

## Appendix G. The rescue

**Question.** Can a shared-state run recover if it switches to separate Adam states? The **rescue** took the
shared-state run at round 64 and continued it to round 128 with separate states. The question was whether it would
then learn as fast as hard math alone did at the same success level.

**Answer.** The experiment cannot answer its question. Both new states started as copies of the shared Adam state,
so the hard-math state kept the easy puzzles' large divisor; this was a design fault. The switch therefore did not
restore the step. After the switch, the step reached only about one half to three fifths of the step of hard math
alone. In seed 3 it rose above 0.7 only in the last three blocks. On the training problems the rescue stayed level
with the shared state on average, within 1 point, but ended 3 to 5 points below it. On unseen problems no
difference was found.

**What it means.** Whether the slowdown is reversible is still open. A rescue that starts the hard-math state from
hard-math gradients only would test it. That is a new Adam variant, which the follow-up was not allowed to run.

Every continuation resumed exactly; see Records and checks (Appendix H).

**Evidence.**

**Table G.1. The rescue against its comparisons, over 64 rounds after the switch.**

| Quantity (unit in the row) | Seed 2 | Seed 3 |
|---|---|---|
| Starting training success, rounds 57–64 (%) | 5.66 | 7.81 |
| Round at which hard math alone reached that level (round) | 29.8 | 24.5 |
| The rescue's gain over 64 rounds (points) | +14.06 | +13.09 |
| Gain of hard math alone over 64 rounds, from the same level (points) | +9.96 | +21.20 |
| Gain of the shared state continued, over 64 rounds (points) | +18.95 | +16.41 |
| Rescue minus shared state, mean over rounds 65–128 (points) | −0.81 | −0.66 |
| Rounds of hard math alone used for comparing the step (rounds) | 42–97 | 37–92 |
| The rescue's step as a fraction of the step of hard math alone, rounds 73–128 (fraction) | 0.47 | 0.61 |

The rescue's step stays well below full size in both seeds, so its gains cannot test reversibility. In seed 2 the
rescue gained more than hard math alone from the same level, but with the step not restored this says nothing about
reversibility.

<img src="figures/appx-g-rescue-step.png" alt="Figure G.1" width="100%">

*Figure G.1. The rescue's step stays below full size in both seeds; in seed 2 it stays near one half, just above the
shared state. Each line is the hard-math step as a fraction of the step of hard math alone, per block. The dashed line at
0.7 is the least step that counts as restored. The dotted line marks the switch at round 64.*

**Table G.2. The rescue's step per block after the switch, as a fraction of the step of hard math alone.**

| Rounds | Seed 2 (fraction) | Seed 3 (fraction) |
|---|---|---|
| 65–72 | 0.51 | 0.69 |
| 73–80 | 0.51 | 0.61 |
| 81–88 | 0.46 | 0.49 |
| 89–96 | 0.47 | 0.58 |
| 97–104 | 0.44 | 0.63 |
| 105–112 | 0.47 | 0.92 |
| 113–120 | 0.49 | 0.78 |
| 121–128 | 0.53 | 0.86 |

In seed 2 the step never recovers; in seed 3 it rises after round 104.

<img src="figures/appx-g-rescue-success.png" alt="Figure G.2" width="100%">

*Figure G.2. On the training problems the rescue stays level with the shared state on average, in both seeds, but
ends below it. The lines show hard-math training success per block. The dotted line marks the switch at round 64.*

*Why the step stayed small.* Adam's second moment is a running average of squared gradients. With β2 = 0.999 it
forgets with a time constant of about 1,000 optimizer steps. Rounds 65 to 128 are only 256 optimizer steps. So the
hard-math state kept most of the easy puzzles' large squared gradients, and its step stayed small. This fits seed 2
well. It fits seed 3 less well. After the switch there are only about 150 hard-math steps, so about 86% of the
copied average would remain; yet in seed 3 the step rises to 0.78–0.92 of full size after round 104. Smaller hard-math
gradients at low success may also play a part. The data cannot separate these causes.

*The first block after the switch.* In rounds 65 to 72 the rescue showed no sudden change on the training problems.

**Table G.3. Rounds 65–72, the first block after the switch.**

| Quantity (unit in the row) | Seed 2 | Seed 3 |
|---|---|---|
| Hard-math training success, rescue (%) | 10.6 | 9.2 |
| Hard-math training success, shared state (%) | 8.0 | 11.1 |
| Hard-math training success, separate states (%) | 20.5 | 19.1 |
| Easy-puzzle success, rescue (%) | 91.4 | 92.0 |
| Easy-puzzle success, shared state, rounds 57–64 (%) | 94.7 | 89.7 |
| The rescue's step as a multiple of the shared state's step (multiple) | 1.04 | 1.82 |

In this block the rescue and the shared state differ by about 2 points, one seed each way.

The standard error of a difference between two blocks is about 1.4 points. Differences of about 2 points are less
than twice that, so this check cannot show a small change.

*Unseen problems.* At round 128 the rescue scored 1.2 points below the shared state on unseen problems. This design
cannot tell a gap of that size from zero.

**Table G.4. The rescue on unseen problems at round 128 (pass@1 points).**

| Quantity (unit in the row) | Seed 2 | Seed 3 | Mean | General 95% interval |
|---|---|---|---|---|
| Rescue pass@1 (%) | 7.35 | 3.90 | | |
| Rescue minus shared state (points) | −0.79 | −1.62 | −1.20 | −3.80 to +1.39 |
| Rescue minus hard math alone (points) | +3.86 | −3.45 | +0.21 | −2.40 to +2.82 |
| Rescue minus separate states (points) | +2.62 | −4.53 | −0.96 | −3.63 to +1.72 |
| Truncated answers, rescue (%) | 16.2 | 1.6 | | |

Every general interval includes zero.

### How it was judged

The rule was written before the rescue runs (decision D5). For each seed:
1. The **starting level** is the shared-state run's training success in rounds 57–64.
2. The **matching round** is the first round at which hard math alone reached that level. Block means are placed at
   the block centres and joined by straight lines.
3. Three gains over 64 rounds are compared: the rescue's gain from round 64; the gain of hard math alone from the
   matching round; and the gain of the shared state continued from round 64.
4. The rescue's step is measured over rounds 73–128. It is divided by the step of hard math alone over 56 rounds
   that start 12.5 rounds after the matching round (Table G.1 gives these rounds). The rescue's own window,
   rounds 73–128, starts 12.5 rounds after the centre of the starting block, so the two windows match.
5. If that fraction is below 0.7, the switch did not restore the step, and the rule does not judge the gains. If it is
   0.7 or more, the rescue counts as a **pure step-size effect** (the slowdown came only from the small step) when its gain is within 4 points of the gain of hard
   math alone or above it. It counts as **low success as its own obstacle** (so few problems are solved that few steps carry a gradient,
   and a full step does not help) when its gain is lower than that and not
   more than 4 points above the gain of the shared state continued. Anything else counts as **partial recovery**.

Measured against hard math alone over the rescue's own rounds instead, the fraction in seed 3 is 0.68; the result is
the same. The held-out comparisons use the rule of Appendix E at round 128.

---

## Appendix H. Cost, departures from the plan, and records

**Cost.** The follow-up cost $171.35 by the run-time estimate, and $171.70 by Modal's own meter. The budget was
$140, and the owner raised it to $185 before the rescue. The forecast before any run was $99, with $142 as the
worst case.

**Table H.1. Cost by part of the follow-up (US dollars, run-time estimate).**

| Part | Jobs | Cost (US$) |
|---|---|---|
| Screening problems for the held-out set (includes $11.1 for a hung job) | `s02-hx-screen` | 14.47 |
| Held-out evaluations at round 64 | `s02-hx64-s{2,3}` | 9.03 |
| Six training continuations, rounds 65–128 | `s02-x128-*` (11 jobs) | 87.73 |
| Held-out evaluations at rounds 96 and 128 | `s02-hx128-s{2,3}` (4 jobs) | 32.27 |
| Two rescue runs | `s02-rescue-s{2,3}` | 24.09 |
| Held-out evaluation of the rescue at round 128 | `s02-hx-rescue` | 3.65 |
| Tests, hashing and W&B export (CPU) | `s02-tests`, `s02-*-hashes`, `s02-wbx-*` | 0.11 |
| **Total** | | **171.35** |

The training continuations took half of the cost. Storage, container start-up and image builds are not included.

The cost rose above the forecast for three reasons.
- *Slower late rounds.* Answers grow longer with training. Late rounds, after round 64, took 140 to 200 seconds
  each. Early rounds of the main study took 135 to 148 seconds. At the late rounds, a held-out evaluation took 19 to
  55 minutes per model. At round 64 it took 23 to 30 minutes.
- *Time limits set too short.* Four training runs and two evaluation jobs reached their time limit. Each continued
  from its last checkpoint. The rounds after that checkpoint were paid twice, about $5 in all.
- *A hung job.* The answer grader called a symbolic simplification without a time limit. One screening job hung for
  2.5 hours ($11.1). A 10-second limit was added to that extra check. If it times out, the main grader's verdict
  stands.

**Departures from the plan.**
1. *Which problems count as unseen.* The owner asked for problems with "no overlap with any screening problem".
   Taken literally, this excludes every problem that the base model was ever tested on. The follow-up excluded only
   problems that a trained model had seen: the training problems and near-copies of them. A test of the base model
   alone does not show the problem to any trained model.
2. *Difficulty band.* The main study's held-out problems needed 2–4 correct of 128 base-model attempts. The
   follow-up accepted 1–8 correct. The narrow band had only 118 problems in 1,780. A new source of problems would have cost about $0.50 per accepted problem.
3. *Runs in several jobs.* Runs stopped by a time limit were continued from their last checkpoint. Every continuation
   resumed exactly, so the result is the same as one uninterrupted run.
4. *Rescue held-out evaluation.* The rescue was evaluated on unseen problems at round 128 only, to keep a reserve.
5. *Budget.* The owner raised the budget from $140 to $185 for the rescue.

**What remains open.**
1. *Unseen problems.* The spread between seeds limits the held-out comparison, not the number of problems. About 9
   seeds per setup would find a 2-point gap.
2. *Why the training-set slowdown shrinks.* In seed 2 the shared-state run caught up while its step stayed cut. More
   seeds would show whether this is general.
3. *Reversibility.* A rescue that starts the hard-math state from hard-math gradients only would test it.
4. *Answer length.* Up to 40% of held-out answers are cut at round 128. A longer token limit would show what the cut
   answers contain.

### Records and checks

- *Exact resume.* Each continued run started from the main study's round-64 checkpoint: weights and Adam state. On
  its first round, a check compared the data schedule with the record of rounds 1–64. It compared the likelihood
  probes (the model's log-likelihood of stored reference solutions) with the round-64 record, with a tolerance of 0.1%, and the optimizer step count with 256. Every run passed,
  with a likelihood difference of 0.0. The two rescue runs passed the same check at round 65.
- *Continuations.* Four runs reached their time limit. Both runs of hard math alone also restarted once after a lost
  container. Each was continued
  from its last checkpoint and passed the same check at its first round (Table H.2).

**Table H.2. First round after each start or restart, each checked for an exact resume (round number).**

| Run | Seed 2 | Seed 3 |
|---|---|---|
| hard math alone | 65, 97, 129 | 65, 97 |
| shared state | 65, 113 | 65 |
| separate states | 65, 113 | 65, 105 |
| rescue | 65 | 65 |

Every listed round passed the check, so each run equals one uninterrupted run. Restarts inside a job are listed, so
the rows do not count jobs. Round 129 is a short job after the last round: it only ran the round-128 evaluation and
the final checks.
- *Hashes.* The main study's round-64 checkpoints were compared with their laptop copies by SHA-256 on the Modal
  Volume. All 30 files matched. At the end, all 1,387 files of the follow-up matched their laptop copies. The checkpoints were
  then deleted from the Volume. The laptop copy is in `~/qis-checkpoints/s02/`.
- *Held-out set.* SHA-256 of the problem list: `dce8620f…beeb4b`. A scan of all 10,240 new screening attempts found no
  wrong grade of an answer equal to the correct answer after normalisation.
- *W&B.* Each round is logged once in the per-round records, which the analysis uses. W&B holds two versions of 11
  rounds: rounds done after a run's last checkpoint and redone by its continuation. Of these, 7 differ.
- *The hung job.* `s02-hx-screen` hung in the grader on 2026-11-24 and was cancelled after 2.5 hours. It was rerun
  after the fix.
- *Where the records are.* Study `Nov-23-2026-02-vineeth-modal-interference-r128`: its `artifacts/` folder holds the
  decisions (D1–D13), findings (F1–F5), the implementation log and the final audit. An independent reviewer
  recomputed every number of Appendices E to G from the raw files, and all agree.
