# FINDINGS — study `Nov-21-2026-01-vineeth-modal-optimizer-interference` — append-only

<!-- `mx harvest` appends one line per harvested run. Add a dated entry F<n> for every durable conclusion:
     the claim, the comparison, the numbers with denominators and uncertainty (and what the interval covers:
     evaluation problems or training seeds), the result paths, and how you verified it. Mark each entry
     exploratory or confirmed. Correct an entry by appending a dated CORRECTION; never edit history. -->

- **F1 (2026-11-21, simulation, exploratory) — a shared Adam state slows the task with the smaller gradients,
  with perpendicular gradients and no clipping needed.** Script `artifacts/sim/adam_share.py`, output
  `artifacts/sim/output.txt`. Setup: 4,096 weights, 192 steps, 12 random seeds; a hard task with a gradient in
  40% of steps; a companion with gradients 4 times larger that arrives every step and goes quiet (30% of steps)
  after step 64; expected gradients of the two tasks perpendicular; arrival rates fixed, so there is no feedback
  from success. Metric: movement along the hard task's true direction, relative to the hard task alone (= 1.00).

  | Optimizer | Hard | Companion |
  |---|---|---|
  | one shared Adam state, clip 1.0 | 0.25 | 0.97 |
  | same, no clipping | 0.17 | 0.98 |
  | one dataset per step, shared state, matched step budget | 0.26 | 0.65 |
  | separate Adam state per task | 1.00 | 1.00 |
  | each task rescaled to equal average squared gradient, shared state, lr × √2 | 1.01 | 1.01 |
  | separate states, a state steps only when its task has a gradient | 0.64 | 0.87 |
  | shared state, β2 = 0.95 | 0.32 | 1.06 |

  Further results in the output: a companion that stays rare forever (40% of steps) gives hard 0.39 under a shared
  state; an equal-size companion gives hard 0.56; a companion 4 times smaller gives hard 0.93 and companion 0.33
  (the cost moves to the smaller task). Alone, progress follows √f for arrival rate f (0.71, 0.50, 0.28 at
  f = 0.5, 0.25, 0.1); stepping only on arrivals gives f (0.52, 0.26, 0.10). With β2 = 0.95 the hard task's
  relative progress per 32-step window recovers to 0.77 after the companion goes quiet, against 0.45 with 0.999.
  Standard deviations over seeds are 0.02–0.07.
  **Limits.** This is arithmetic on synthetic gradients: dense random directions, fixed arrival rates, no model,
  no sampling. It shows what the optimizer does to two perpendicular gradient streams. It does not show that the
  language-model runs behave this way; hypotheses H1–H7 of PROJECT.md test that.
