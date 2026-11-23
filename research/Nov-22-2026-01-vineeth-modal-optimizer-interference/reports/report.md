# Report — study s01: does Adam's shared state make easy puzzles slow hard math under GRPO?

Status: **draft, written as results arrive. Nothing below the "Results" heading is final.**

## 1. Answer in brief

(pending: H1–H7 verdicts, the north-star result for easy and hard companions)

## 2. The question and the account

In the main study, easy word puzzles trained together with hard math slowed GRPO learning on the math, while the
two tasks' gradients were perpendicular. The account under test: Adam divides each weight's step by the running
size of that weight's gradients. With one shared state, that size includes the puzzles' larger gradients, so
the hard task's step shrinks by about √(hard share of the squared gradient). Separate Adam states per task
should remove the cut. PROJECT.md section 2 states seven testable claims (H1–H7).

## 3. Evidence before this study

- Old logs, seed 1 (F6): the hard update was 0.22 of the Hard-only update in rounds 1–48, close to S = 0.21.
- Counter-hint (F6): Related companions cut the hard step to about 0.45 but did not slow hard learning.
- Simulation (F1): a shared state gives the smaller task 0.25 of its solo progress; separate states 1.00.

## 4. Method

(pending: protocol summary, deviations, GPU, seeds, measured cost)

## 5. Results

(pending)

## 6. Competing explanations

(pending)

## 7. Optimizer choices for GRPO, ranked

(pending)

## 8. Limits

(pending)
