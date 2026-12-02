# One Adam State, Two Tasks: How a Shared Optimizer Slows Hard-Math Learning in GRPO

## Abstract

In multi-task reinforcement-learning post-training, one task can learn more slowly than alone even when the tasks'
gradients do not conflict. We test one cause: the tasks share Adam's running average of squared gradients, so the task
with smaller gradients takes a smaller step. We trained Qwen3-1.7B with GRPO on hard competition math, alone or with
word puzzles, using one shared Adam state or one per task. A shared state cut the hard-math step to 0.13–0.38
of its size alone, close to the square root of hard math's share of the squared gradient. Hard-math training success stalled
in all five seeds. In both seeds tested, hard math trained alone with an equally small step stalled the same
way, so, as far as this design can show, the cut is enough to produce the stall. Separate states restored the step in
every seed and, averaged over five seeds, training-set learning in rounds 33–48 (less so later); the pre-registered
test of this repair is undecided. On held-out problems the
slowdown was not clearly measurable. Training to 128 rounds showed that the cut persists, yet the shared-state run
caught up: fully in one seed, partly in the other.

## 1. Introduction

When one task learns slowly in multi-task RL post-training, the usual suspects are conflicting gradients, unequal
sampling or data interference. An earlier study in this project trained Qwen3-1.7B with
GRPO on 32 hard math problems for 128 rounds (two seeds), alone or with easy word puzzles or "related math" (other
competition problems). The easy puzzles lowered hard-math training success by 9.8 and 4.0
points in rounds 33–48, although the two tasks' gradients were nearly perpendicular. Perpendicular gradients cannot
interfere through their sum, so something else coupled the tasks.

We test one candidate: the optimizer. Adam divides each weight's update by the square root of a running average of
squared gradients. If two tasks share this average, a task with large, frequent gradients fills it, and the other task's
step shrinks. The repair is a separate Adam state per task, first proposed as AdaTask (Section 6).

**Key terms.** A *round* samples 4 hard-math problems (and, jointly, 4 puzzles), 16 answers each, then takes 4
optimizer steps; a *block* is 8 rounds. *Training success* is the fraction of correct answers sampled on the training
problems; *held-out pass@1*, the fraction of correct attempts on unseen problems. The *hard-math step* is the weight
change caused by hard-math gradients, relative to hard math trained alone. The *hard-math share* is hard math's fraction
of all squared gradient that has entered Adam since the first step. The setups are *hard math alone*, *shared state*
(one Adam state for hard math and puzzles) and *separate states* (one per task).

We ask four questions:

1. **Does a shared state cut the hard-math step as simple arithmetic predicts?** Yes, within a factor of two in 87 of
   90 blocks.
2. **Is the cut alone enough to slow learning?** Yes, as far as this design can show, for the first 64 rounds.
3. **Do separate states remove the slowdown?** On the training problems, on average in rounds 33–48, yes; the
   pre-registered test is undecided, and in rounds 49–64 the repair was weaker.
4. **Does the effect show on unseen problems?** Not clearly.

## 2. The mechanism

Adam updates each weight by Δw = −lr · m̂ / (√v̂ + ε). Here *m*, a running mean of the gradient, remembers about 10
optimizer steps (β1 = 0.9); *v*, a running mean of the squared gradient, remembers about 1,000 (β2 = 0.999). Hats mark
Adam's start-up correction; ε is tiny. Dividing by √v normalizes the update, so a task trained alone
takes similar steps whatever its gradient scale.

With two tasks in one state, the momentum is a sum, so hard math's part of the update is lr · m̂_hard / √v̂. The squared
sum of the two gradients contains a cross term, 2·g_hard·g_puzzle. If the gradients are nearly perpendicular and
unrelated, this term averages out, and v ≈ v_hard + v_puzzle. Hard math is then divided by √(v_hard + v_puzzle) instead
of √v_hard:

> **hard-math step with a shared state ≈ hard-math step alone × √(hard-math share)**

The law also assumes a share that is similar in every weight, negligible ε, and hard-math gradients of similar size in
joint training and alone; the last holds only on average, so we test the law per block. For scale: a hard-math gradient
of norm 0.5 on one optimizer step in three, against a puzzle gradient of norm 2.5 on every step, gives a share of 0.013
and a step of 0.11 of its size alone.

<img src="figures/paper/fig01_mechanism.png" alt="Figure 1" width="85%">

*Figure 1. Left: in a shared state, the puzzles fill the average of squared gradients. Right: with one state per task,
each task is divided only by its own.*

So the mechanism needs no gradient conflict, and methods that detect conflict cannot see it. It is lopsided: the task
with the smaller summed squared gradient loses most of its step. With a similar share in every weight, it shrinks the
step without turning it.

**Predictions fixed before training.** In a simulation with synthetic perpendicular gradients (hard-task gradients
on 40% of optimizer steps; companion gradients four times larger), a shared state cut the hard task's
progress to 0.25 of its rate alone. Removing gradient clipping made the cut stronger (0.17). Giving each optimizer step
a single task (0.26) or a shorter memory, β2 = 0.95 (0.32), barely helped. Separate states (1.00) or equal gradient
sizes (1.01) removed the cut.

**First evidence.** In the earlier study's logs (one seed), the hard-math step with easy puzzles was a fifth to two
fifths of its size alone and tracked √(share) within a factor of two in all 16 blocks. With related math, the step was
cut to about 0.45, yet hard math learned as well as alone (26.3% against 24.0%). So a step cut need not cause a slowdown
(exploratory); hence the causal test of Section 4.3.

## 3. Experimental design

**Training.** GRPO samples 16 answers per problem and weights each by its reward (1 if correct, else 0) minus the group
mean, divided by the group's standard deviation. Only a *mixed* group, with some answers right and some wrong, gives a
gradient, and on hard math most groups are all wrong. The loss follows PPO: each token is weighted by its *importance
ratio* (its probability now over its probability when sampled), and a *ratio clip* stops the gradient once this ratio
moves more than 0.2 from 1 in the favored direction, but not for wrong-answer tokens whose ratio grows. AdamW uses learning rate 2×10⁻⁶, β1 = 0.9, β2 = 0.999, no weight decay and a gradient clip
at norm 1.0. Answers are capped at 8,192 tokens; a truncated answer earns nothing. Most runs last 48 rounds. The three
main setups (seeds 2–4) and the learning-rate-cut runs continue to round 64; the no-clipping and single-task-step runs
last 12.

**Tasks.** Hard math: 32 Omni-MATH olympiad problems (base success 2.3%) and 32 held-out problems of the same
difficulty. Easy word puzzles (word sorting, letter jumbles, spelling backward): 64 training and 64 held-out puzzles
(base success 41%). Hard word puzzles: the same generators, harder (base success 5.9%). A 100-problem
MATH-500 subset (76%) checks general math.

**Setups.** Within a seed, every setup sees the same hard-math problems in the same order.

| Setups | Question | Seeds |
|---|---|---|
| Hard math alone; shared state; separate states (one Adam state and gradient clip per task); easy puzzles | Do puzzles slow hard math, and do separate states repair it? | 2–6 |
| Learning-rate cut: hard math alone at the shared-state run's hard-math step | Is the cut alone enough? | 2, 3 |
| Halved or doubled learning rate; skipping optimizer steps without a hard-math gradient | How does learning depend on the step? | 2 |
| Shared state with β2 = 0.95, without clipping, or with single-task steps | What does the cut need? | 2 |
| Shared and separate states with hard puzzles; each puzzle task alone (seed 2 only) | Does a harder companion cut more? | 2, 3 |

**Measuring the step.** The hard-math part of each update is a separate hard-math momentum divided by Adam's √v̂ + ε
(with separate states, the hard-math state's update). Its size, relative to hard math alone, has three measures. The *block ratio* sums it over the 32 optimizer steps of a block; the law predicts this. The *per-gradient ratio*
averages it over the optimizer steps that carry a hard-math gradient. *Movement per gradient* divides the block sum by
the number of such steps, crediting each gradient with the momentum-only steps after it (steps without a gradient, on which Adam's momentum
still moves the weights). Adam's first step distorts the
split, so it is excluded except in two pre-registered tests that kept it.

**Evaluation.** Held-out sets are scored every 8 rounds; final weights were rescored with 64 attempts per held-out and 32 per training problem. The
*same-runs interval* (95%) resamples problems only; the *general interval* also includes the spread between seeds.

**Pre-registration.** Before the runs we fixed seven hypotheses, each with a test and a refutation condition: the
**step law**; **sufficiency** of the cut alone; **repair** by separate states; **memory** (the long second-moment memory
keeps the cut after the puzzles are solved); a never-solved **hard companion** suppresses hard math throughout;
**momentum** (alone, Adam's momentum-only steps give a rarely rewarded task extra movement); and that neither
**clipping nor shared optimizer steps** is needed. A test is *supported* when met, *refuted* when its refutation condition is met,
*undecided* in between, and *invalid* when a run fails the validity check its test requires. The tests use seeds 2–4
and rounds 33–48, the *test window*. We later added seeds 5–6 and the held-out re-evaluation, with rules fixed before
they ran, plus a second window (rounds 49–64) and the learning-rate sweep. *Exploratory* marks a one-seed result or a post-hoc analysis. Seeds of one setup differed by up to 9.3
points, the *noise floor*.

## 4. Results

### 4.1 A shared state stalls hard math

Do the easy puzzles slow hard math? In the test window, the shared state reached 3.6–5.9% training success in five
seeds, near the base model's 2.3%; hard math alone reached 9.7–14.5%. The gap appeared in every seed (6.1–8.6
points) and widened to 9.2–14.8 points in rounds 49–64 (seeds 2–4).

<img src="figures/paper/fig05_core_success.png" alt="Figure 2" width="59%">

*Figure 2. Hard-math training success, seeds 2–6 (bold: mean). The shared state stays near the base model.*

### 4.2 The step is cut as the law predicts

Does the step shrink as the law predicts? With a shared state, the block ratio was 0.13–0.38 in every block, and the
per-gradient ratio about a quarter (0.21–0.26). Separate states restored the per-gradient ratio (0.86–1.07). The share explains the cut: hard math held under 1% of the squared
gradient early and about 4% by round 48. Its gradients were five to seven times smaller than the puzzles' before
clipping, and only 36–41% of optimizer steps carried one (puzzles: 82–84%). Averaging over ten-times-longer answers may shrink hard-math
gradients, but another study found no such length effect (Section 6). The step-law test was met in seeds 2, 4 and 5 (**confirmed** in the pre-registered seeds, **supported** in the added
one). Seeds 3 and 6 are **undecided**, because Adam's first step spoiled their first block.

The tasks' gradients had a median cosine magnitude of 0.014–0.020: 600–800 times the
value for random directions, so not unrelated, but with a signed mean near zero, so the cross term averages out. Across all 90 logged shared-state blocks, from both studies and all companions, predictions spanned 0.05–0.55, and
the measured block ratio was within a factor of two in 87 (Figure 3). All 48 separate-state blocks lay within 0.72–1.34
of the predicted 1. With easy puzzles, though, the measured step is 27–60% larger than predicted (median per run).
Differences between layers do not explain this (1–6%); differences within layers might (untested). Two misses are first
blocks (seeds 4 and 6), where the prediction is smallest; the third is the last block of the 12-round run without
clipping. Within single runs the fit is weaker; the evidence is the tenfold spread across runs.

<img src="figures/paper/fig21_law.png" alt="Figure 3" width="59%">

*Figure 3. Measured block ratio against √(share), one point per block; the grey band is a factor of two.*

### 4.3 The cut alone appears enough to stall learning

Is the smaller step alone enough? We trained hard math alone, without puzzles, and cut its
learning rate each round so that its hard-math step matched the shared-state run's. The run was valid if it stayed
within 15% in every block. The hypothesis was supported if its success fell within the noise floor of the shared-state
run's, and refuted if it differed by more in every seed. This bound is loose (the floor exceeds the slowdown), so
the close match matters more. All three cut runs (seed 2, its rerun, seed 3) stalled within 1.2 points of the
shared-state run (Figure 4). Without seeing a puzzle, its seed-2 run also wrote answers as short as
the shared-state run's. Seed 3 passed validity and averaged 0.6 points below the shared state: **supported**. Seed 2 is **invalid**:
by chance, its run had fewer gradient-carrying steps in one block, so its step fell to 0.72 of the target, and the
permitted rerun overshot (1.21). Success stays near the base model, so the test shows only that the cut suffices for a stall.

<img src="figures/paper/fig10_lr_cut.png" alt="Figure 4" width="85%">

*Figure 4. The learning-rate cut stalls like the shared state, without puzzles (left: seed 2 and rerun; right: seed 3).*

### 4.4 What matters is the step when a gradient arrives

How large a cut stalls learning? In one seed (exploratory), halving the learning rate stalled hard math (3.8% against
9.7%); doubling it gained nothing (8.1%) and cost 9 points on MATH-500. Skipping optimizer steps without a hard-math
gradient halved the summed hard-math update, and the distance travelled from the base model fell 30%. Yet the per-gradient ratio
stayed at 0.95, and learning stayed about the same (8.5%). So learning follows the step taken when a gradient arrives,
not total movement. The same run **supports** the momentum hypothesis on update size (movement per gradient, one seed):
removing momentum-only steps lowered it in all six blocks. Yet the related-math run learned with its step cut to 0.45,
so the threshold is unsettled.

### 4.5 Separate states repair the step and, on average, the learning

Does giving each task its own state undo the slowdown? Over five seeds, test-window success averaged 13.1% with separate
states, 11.9% alone and 4.6% shared; every shared-state run was below every other run. *Recovery*, the fraction of the
gap that separate states closed (1 means matching hard math alone), was 2.19, 1.02, 0.33, 1.33 and 1.13 in seeds 2–6.
With gaps of 6–9 points, it is noisy. In rounds 49–64 it was weaker: 1.32, 0.67 and −0.16 in seeds 2–4. Puzzle
learning matched the shared state; MATH-500 did not suffer.

Seed 4 probably lagged by chance (exploratory). A few problems carry learning and take off unpredictably (the top three
supply 40–47% of hard math alone's correct answers). In seed 4, a gradient spike from one wrong-answer token (importance
ratio 457) preceded the separate-state run's loss of the problem it was learning. Such spikes come from the loss, not the optimizer: 8 of the
study's 11 large spikes came from this problem, in several setups. Excluding the problem raises seed 4's recovery only
to 0.44.

The repair verdict is **undecided** in both windows. The success condition, recovery of at least 0.8 in two of three
seeds, was met in the test window (seeds 2 and 3). The step condition failed: the block ratio was within 0.8–1.25 in
only 4 of 6 blocks in seed 2 and 3 of 6 in seed 3, following how many gradient-carrying steps each run drew. The puzzle
condition failed: easy-puzzle training success in seeds 2 and 3 was 8.2 and 7.0 points below the seed-2 run of puzzles
alone, where 5 was allowed; on held-out easy puzzles it was met. Two rival explanations fail: counting only untruncated
answers keeps the setups' order, and the extra total update is the restored hard-math step itself. One confound remains: separate states also clip each task separately, and these runs
cannot tell which change caused the repair.

### 4.6 What the mechanism needs

Does the cut need the long memory, the clip, or shared optimizer steps (one seed each)? With β2 = 0.95, the cut and the slowdown
were unchanged (gap 5.96 against 6.06 points): easy puzzles keep sending gradients until about 90% success. The **memory** hypothesis is **undecided**: its test needed puzzle success above 85%, and the best block
reached 84.8%. Without gradient clipping, the cut was stronger (block ratio 0.11 against 0.15), as the simulation
predicted. With single-task steps, it was weaker but still large (0.20–0.37). The **clipping-and-shared-steps**
hypothesis is **supported**.

Does a harder companion cut more? The hard puzzles were meant to stay unsolved, but alone they rose from 9% to 58%
success (first to last block). As a companion, they left hard math a larger share (7–10%), a milder cut
(per-gradient ratio 0.29–0.36) and a smaller slowdown (3.9 and 5.8 points). Separate states again restored the step and
most of the learning. The **hard-companion** hypothesis is **undecided**. In seed 2, the first block's ratio, measured
with Adam's first step, was 0.57, above the test's limit of 0.5, and the slowdown lay within the noise floor. In seed 3,
puzzle success was 6.4 points below the seed-2 run of puzzles alone, beyond the allowed 5.

### 4.7 Held-out problems show no clear effect

Do the effects carry over to unseen problems? The pre-registered tests ignored held-out results, which therefore
neither confirm nor refute the mechanism. At the final weights, training-problem gaps of about 10 points
nearly vanished on the 32 held-out problems (Figure 5). The slowdown averaged +1.3 points, was positive in only
two of five seeds, and had a general interval of −0.3 to +3.1: **unresolved**. The repair averaged +0.7 points
(same-runs interval −0.02 to +1.50): **no measurable difference**. With no clear deficit, it is neither a repair nor a
failure. Hard puzzles showed the same pattern (+8.6 points on training problems, +0.3 held-out). The design detects only
about 2.5–3.4 points in general, so effects of 1–2 points cannot be told from zero.

<img src="figures/paper/fig22_final_weights.png" alt="Figure 5" width="85%">

*Figure 5. Final weights on training (left) and held-out problems (right); large points are means with same-runs
intervals.*

## 5. Discussion

Under Adam, tasks with nearly perpendicular gradients couple through the shared divisor: the task with the smaller
summed squared gradient keeps about the square root of its share of its step. In sparse-reward GRPO both inputs to the
share work against hard problems: their gradients are smaller and, since most groups are all wrong, rarer. In the first 64 rounds the cut was enough to stall hard math, as far as this design can show, and separate states
removed the cut and, on average in the test window, the stall. But the size of the cut does not fix the size of the
loss. The related-math run (one seed) learned with its step cut to 0.45, and after round 64 the shared-state run caught
up, fully in seed 2 and partly in seed 3, with its step still cut (Appendix A).

**Practical implications.** Keep separate second moments per task or reward source (13.8 GB here). Monitor the
per-gradient ratio, not total movement; cuts to half or less risked a stall. The global clip is not the cause, and a
shorter memory did not help while the companion kept sending gradients (one seed). Equal gradient sizes or token-level loss averaging should raise the hard task's share
(untested).

**Limitations.** One model, one optimizer setting and three companions. The core comparison has five seeds (three in
the pre-registered tests); other setups have one or two. Runs last 12–64 rounds, and two seeds reach 128.
Step checks stricter than the natural variation in gradient arrivals made seed 2 of the sufficiency test invalid
and, with a failed puzzle condition, left the repair undecided. The effects are on training problems; the held-out test
is underpowered, and the token cap penalizes setups that learn. The law's underestimate of the step with easy puzzles,
the learning-rate sweep, the seed-4 account and the catch-up analysis are exploratory.

**Open questions.** Does the coupling affect generalization (about nine seeds per setup would detect a 2-point gap)?
Is the slowdown reversible? Switching the shared-state run to separate states at round 64 could not tell, because both
new states inherited the puzzles' large *v* (Appendix A). When does
a step cut cause a slowdown, and how much of the repair comes from the separate clip?

## 6. Related work

**AdaTask** (Yang et al., 2023) describes the same mechanism for supervised multi-task learning: with a shared adaptive
optimizer, a task with larger accumulated squared gradients "would dominate both the overall accumulative gradients and
the learning rate", so the others are "optimized much slower". Its fix, a separate accumulator and, for Adam, a separate
first moment per task, with the updates summed, is our separate-state setup without the per-task clip. Its tests are supervised (CityScapes depth error 0.0152 → 0.0128, for example), with no law or RL. The fix is theirs; we add the law, its test in GRPO and the causal test.

**Gradient imbalance in multi-task GRPO.** Wu et al. found squared gradient norms differing up to 33-fold across tasks
(Qwen2.5 and Llama-3.2 models; math, code, Countdown, FinQA, arithmetic), not explained by learning gains or answer
length. They read this as the large task training "as if its learning rate were 5.7× higher" (5.7 ≈ √33). Under a
shared Adam state our law gives the converse: a task with 33-fold smaller squared gradients, arriving as often, keeps
about √(1/34) ≈ 0.17 of its step, since its share is 1/(1+33). Ramesh et al. (Multi-Task GRPO)
report that some tasks dominate joint GRPO while others stagnate, trace this to unequal rates of non-zero gradients, and
reweight training toward the worst task (a reported 16% worst-task gain over GRPO). Arrival rate
is one input to our share; gradient size is the other, and the cut acts even at equal task weights.

**Orthogonal gradients.** Zhu et al. (SFT Conflicts, RL Coexists) find task-gradient cosines of about 10⁻⁵ under GRPO,
against 10⁻¹ to 1 under supervised fine-tuning. They bound RL interference by within-group variances and conclude that
"interference in RL is variance-limited". Our gradients are also nearly orthogonal, yet couple through Adam, which
cosines cannot see. Their remedy, training tasks separately and merging, also separates optimizer states, a confound
not discussed in the parts we read.

**Easy problems slowing hard ones.** Ray interference (Schaul et al., 2019) explains RL plateaus by negative gradient
interference plus on-policy coupling, in which progress on one component starves another of data; it is shown in small
bandits. Our mechanism needs no negative cosine, but the coupling acts here too: a
stalled task gets fewer mixed groups, so a smaller share. POPE (Qu et al., 2026) found that adding easy problems lowered
hard-set pass@1 on Qwen3-4B from 13.55% to 8.22%, blamed ray interference, and guided hard-problem exploration with
solution prefixes. Its easy problems are math, like our related math, where the cut was mild; whether a step cut
contributes is unknown.

**Loss aggregation.** GRPO averages token terms within each answer, so each token of a long answer counts less. Dr. GRPO
(Liu et al.) argues this favors short correct and long wrong answers, and removes the normalization. DAPO (Yu et al.)
averages over all tokens of a group, which added about one point on AIME 2024 in its ablation. λ-GRPO (Wang et al.)
shows the three differ only in a length weighting, and learns it. None discusses per-task gradient size. Token-level
averaging should give long hard-math answers a larger step (untested).

**Classic balancing methods.** PopArt (Hessel et al.) shows that multi-task RL updates scale with each task's returns,
so high-reward tasks dominate; it normalizes each task's value targets, the counterpart of equal gradient sizes. PCGrad
(Yu et al.) changes gradients only when they conflict, so it ignores perpendicular ones. GradNorm (Chen et al.)
equalizes task gradient norms and should act on our mechanism indirectly (untested).

**What is new.** In the nine papers and three methods we read, in part, we found no attribution of an RL
post-training slowdown to Adam's shared second moment, no law for the cut, no test of separate states or of the cut
alone in RL post-training of a language model, and no statement that perpendicular task gradients interfere through the
optimizer in GRPO. The search was limited.

## 7. Conclusion

When hard math and easy puzzles share one Adam state under GRPO, the puzzles cut the hard-math step to about the square
root of hard math's share. For 64 rounds this cut was enough, as far as this design can show, to stall hard math on the
training problems; separate states restored the step and, on average in the test window, the learning. The cut
persisted to round 128, yet the shared-state run caught up, fully in seed 2 and partly in seed 3. Effects on unseen problems, and reversibility, remain open; more seeds are the main need.

## References

Chen et al., GradNorm, arXiv:1711.02257 · Hessel et al., PopArt, arXiv:1809.04474 · Liu et al., Dr. GRPO,
arXiv:2503.20783 · Qu et al., POPE, arXiv:2601.18779 · Ramesh et al., Multi-Task GRPO, arXiv:2602.05547 · Schaul et
al., Ray Interference, arXiv:1904.11455 · Wang et al., λ-GRPO, arXiv:2510.06870 · Wu et al., Imbalanced Gradients,
arXiv:2510.19178 · Yang et al., AdaTask, AAAI 2023, arXiv:2211.15055 · Yu et al.,
DAPO, arXiv:2503.14476 · Yu et al., PCGrad, arXiv:2001.06782 · Zhu et al., SFT Conflicts, RL Coexists,
arXiv:2608.03573.

---

## Appendix A. Extension to 128 rounds, and a rescue

We continued seeds 2 and 3 of the three main setups exactly from round 64 to 128, scoring them at rounds 64, 96 and
128 on 301 held-out problems as hard as the original 32. A *rescue* switched the shared-state run to separate states at
round 64. Here the step is movement per gradient, and the share is the part of *v*
that hard math holds at the time.

- **The cut itself held to round 128.** The step stayed at about 0.4–0.5 of its size alone, with the puzzles still
  holding 85% or more of *v*.
- **The mechanism is not the whole story of training speed.** The shared-state run caught up on the training problems
  after round 64, fully in seed 2 and partly in seed 3, while its step stayed cut. A smaller step slows learning, but
  other factors set the pace too.
- **Why the rescue failed.** The rescue split the states at round 64, but each new state was copied from the shared
  one. So the hard-math state began with a *v* full of puzzle gradients. With a memory of about 1,000 steps, that *v*
  takes far longer than the remaining 256 steps to fall to hard math's own level. This explanation is likely but was not
  tested.

**Unseen problems.** No gap was found; with two seeds, a gap had to be about 3.7 points to be detected. At round 64
both seeds favored hard math alone (+1.3 points) and separate states (+1.6) over the shared state, with same-runs
intervals excluding zero but general intervals including it. Later the seeds disagree. In seed 2 the shared state scored
highest at rounds 96 and 128, a broad lead not explained by truncation; the mean slowdown turned negative (−1.3 and
−1.4 points); seed 2's run of hard math alone also weakened (4.69% to 3.49%). In seed 3 the shared state scored lowest at round 128. By round 128, up to
40% of one run's answers hit the token limit, so late scores partly measure length.

**Training problems.** The gap between hard math alone and the shared state fell from +10.8 to −3.8 points in seed 2
and from +14.8 to +9.8 in seed 3 (rounds 49–64 against 113–128). Separate states' lead over the shared state vanished in
seed 2 (+14.4 to −0.5) but not in seed 3 (+10.0 to +11.8). In rounds 65–128 the shared state's movement
per gradient averaged 0.41 and 0.47, below 0.6 in every block, while separate states stayed near 1 (Figure A.1).

<img src="figures/appx-f-step.png" alt="Figure A.1" width="100%">

*Figure A.1. Movement per gradient per block, relative to hard math alone. First blocks can be inflated by Adam's first
step.*

Why the gap shrank is unknown. Exploratory logs show the puzzles staying at 90–96% success while, in the shared-state
run, hard math's share of *v* rose from 0.05–0.07 to 0.14–0.15, more optimizer steps carried a hard-math gradient, and
the summed hard-math update grew 1.4–1.8-fold. Hard math alone slowed: its summed update fell to 0.69–0.83 of its
earlier value and its success levelled off. Two seeds cannot show cause or generality.

**The rescue.** Would the shared-state run, given separate states, learn as fast as hard math alone had from the same
success level? The rule required the rescue's step over rounds 73–128 to reach 0.7 of hard math alone's over matching
rounds (42–97 in seed 2, 37–92 in seed 3). It reached 0.47 and 0.61, so the gains were not judged. Seed 3's step rose to 0.78–0.92 only after round 104. Both new states update on every optimizer step, so after
256 steps about 77% of the copied *v* (0.999²⁵⁶) remains; this fits seed 2 better than seed 3.
The rescue stayed level with the shared state on the training problems (within 1 point on average) but ended 3–5 points
below it; no held-out difference was found (−1.2 points). Starting the hard-math *v* from hard-math gradients alone would
test reversibility.
