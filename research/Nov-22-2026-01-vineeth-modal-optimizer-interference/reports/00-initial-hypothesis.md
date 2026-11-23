# Initial hypothesis: why separate optimizer states should remove the slowdown

Purpose: state, before any run of this study, why we expect separate Adam states per task to remove the
slowdown of hard math under joint training, and which experiments test each step of the argument. Written
2026-11-22. Nothing here is a result of this study. The experiments are defined in `../artifacts/PROJECT.md`.

## 1. The observation to explain

In the main study of the midway report (`context/midway-report.pdf`), Qwen3-1.7B was trained with GRPO on 32
hard math problems, alone or together with easy word puzzles.

- With puzzles, hard training success reached 10% at round 48 (seed 1) and round 75 (seed 0). Alone, it reached
  10% at rounds 34 and 35.
- The gradients of the two tasks were perpendicular for the whole run: the mean cosine stayed within ±0.007.
- The puzzle gradients were about four times larger than those of the related math companions, and 70–77% of
  joint updates were clipped. The report measured the hard part of each update at about a third of its size in
  the Hard-only run.

Perpendicular gradients cannot slow each other under plain gradient descent. So the cause must lie in what the
optimizer does to the gradients.

## 2. The hypothesis

**Adam makes the two tasks share one step of fixed size, and the task with the larger gradients takes most of
it.**

Adam updates each weight by

    update = − learning rate × m / (√v + ε)

where `m` is a running average of that weight's gradients and `v` is a running average of their squares. The
division by √v makes the update about the same size whatever the size of the gradients. With one Adam state for
a joint run, the gradient is the sum of the two tasks' gradients, so:

- `m` is the sum of the two tasks' averages: m = m_hard + m_puzzle.
- `v` is close to the sum of the two tasks' averages of squares, because perpendicular gradients add in squares:
  v ≈ v_hard + v_puzzle.

The hard task's part of the update is therefore

    − learning rate × m_hard / √(v_hard + v_puzzle)

Alone, the same task would get `− learning rate × m_hard / √v_hard`. The ratio of the two is

    √( v_hard / (v_hard + v_puzzle) )  =  √(hard task's share of the squared gradients)

With puzzle gradients a few times larger than hard gradients, this ratio is about 0.2 to 0.4. The joint run
trains hard math as if its learning rate had been cut by that factor. No gradient opposes another; the puzzles
only enlarge the number that hard math's gradients are divided by.

Three further properties follow from the same formula.

1. **The cost falls on the task with the smaller gradients.** The puzzles keep almost their full step. Which
   task has the larger gradients is set by details that have nothing to do with importance: here, short answers
   and a loss that averages over each answer's tokens.
2. **`v` has a long memory.** With β2 = 0.999 and under 200 steps per run, `v` is close to an average over the
   whole run. Large puzzle gradients from early rounds keep dividing hard math's step after the puzzles are
   solved.
3. **Alone, Adam helps a task that rarely gets a gradient.** If only a fraction f of steps carry a gradient,
   `v` shrinks with f, and progress falls as √f, not as f. A loud companion keeps `v` large and removes this help.

## 3. Why separate states should fix it

Give each task its own `m` and `v`, and add the two Adam steps:

    update = − learning rate × [ m_hard / √v_hard  +  m_puzzle / √v_puzzle ]

The hard task's part is now exactly what it would be alone: its gradients are divided only by their own running
size. The same holds for the puzzles. To first order, each task trains as if the other were absent, and the
shared weights still let one task's learning help the other where the tasks overlap.

The fix does not depend on which task is louder, on answer length, or on whether the companion ever becomes
solved. It should therefore hold for easy and for hard companions.

## 4. Evidence so far

| Evidence | What it shows | Limit |
|---|---|---|
| Main-study measurement: hard part of the update about one third of its Hard-only size; cosine near zero | the size of the cut matches the formula for a gradient ratio near 3–4 | reported summary; not yet checked step by step |
| Simulation `../artifacts/sim/adam_share.py` (FINDINGS F1): two perpendicular gradient streams, one four times larger | shared state: smaller task at 0.25 of its solo progress; no clipping: 0.17; separate states: 1.00 for both tasks | synthetic gradients, fixed arrival rates, no model, no sampling |
| Phase 1: halving the learning rate cost Caesar decoding 0.14–0.53 accuracy at round 32 | learning speed is sensitive to step size at this learning rate | a different task |

## 5. Which experiment tests which step

**Superseded in detail.** This table was written on 2026-11-22 before the tests were made numeric. The run
names, seeds and pass/fail rules now in force are in `../artifacts/PROJECT.md`, section 2 and section 6. Where
the two differ, PROJECT.md wins. Two corrections matter: removing the clip is predicted to make the cut
stronger, not to leave it unchanged; and separate states are judged on learning, because their update size
matches the solo one almost by construction.

Names and definitions are in `../artifacts/PROJECT.md`, sections 2, 3 and 8.

| Step of the argument | Experiment | Supports the hypothesis if | Hypothesis in PROJECT.md |
|---|---|---|---|
| The hard step shrinks by √(hard share) | analysis of the six finished main-study runs; the **U** runs | (hard update size in U) / (update size in H) follows √(hard share) | H1 |
| The slowdown is that step cut and nothing else | **H-yoked**: Hard only with the learning rate cut by the measured ratio | it reproduces U's hard curve with no puzzles present | H2 |
| Separate states remove the slowdown | **U-sep** against **H** and **U** | hard learning matches H; puzzles learn as well as alone | H3 |
| `v` has a long memory | **U-β2** (β2 = 0.95) | same early delay as U, faster recovery once puzzles are solved | H4 |
| It holds for a companion that is never solved; the smaller-gradient task pays | **Uh**, **Uh-sep** (hard puzzles) | Uh: math suppressed all run, puzzles near solo speed; Uh-sep: math matches H | H5 |
| Alone, Adam helps a rarely-rewarded task | **H-event**: no step when the gradient is zero | Hard only learns more slowly early | H6 |
| Clipping and sharing a step are not the cause | two 12-round checks | hard update size stays as in U | H7 |

## 6. What would prove us wrong

- **U-sep still lags H.** Then something outside the optimizer couples the tasks. The first suspect is
  behaviour: puzzle training may make math answers shorter or change their format. Answer length and truncation
  are logged in every run for this reason.
- **H-yoked learns faster than U.** Then the puzzles cost more than a smaller step, for example through the
  direct effect of their updates on the math skill.
- **The update ratio does not follow √(hard share).** Then the formula above misses how gradients are spread
  over the weights, and a per-weight analysis is needed before any fix is trusted.

## 7. Known weak points of the argument

- The formula assumes the two tasks' squared gradients are spread over the weights in similar proportions. If
  puzzle gradients concentrate in other weights than math gradients, the cut is smaller than the global ratio
  predicts.
- With separate states the total update is up to √2 larger than in any other run. That alone could change
  behaviour, in either direction.
- "As if the other task were absent" is a first-order statement. The policy that samples the next round is
  changed by both tasks.
- Two training seeds per core setup. The main study's two seeds differed by 27 rounds in the joint run.
