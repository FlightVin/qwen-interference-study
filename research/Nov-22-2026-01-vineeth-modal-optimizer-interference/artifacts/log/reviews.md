# Two-hour reviews — study s01 (owner instruction 2026-11-23)

## Review 1 — 2026-11-22 23:40 EST (start of the cycle)

**a. Progress.** Done since the start (~19:40): self-tests; port to `src/` with 24 unit tests (+1 fp32 test, not
yet run); fake end-to-end of all 13 arms; old-log analysis (F6); canary (F8); pools (F9). Running: base evaluation;
`h`, `u` seed 2; `usep` seed 2 pending a GPU. PROJECT §7 wants the core started by end of 11-24: **about 1.5 days
ahead**. Seed 3 waits only for the first round line of each seed-2 arm.

**b. Money.** Metered $6.32 (estimate $6.24); committed with active runs at full limit $38.8. Plan D18: expected
total ~$145, worst ~$195 of $250. Fits. The pool build cost $4.6 against ~$2 planned (stage 2 kept 2,124
candidates); the rest of setup came in under plan.

**c. Evidence.** No 48-round result yet. H1: old logs support it (R = 0.22, R/S 1.0–1.7, one old seed; F6),
moderately sure. H3: canary round 3 shows the mechanical half (first hard step 0.064 separate vs 0.011 shared)
— by construction, not evidence of learning. H2: old Related runs are a counter-hint (step cut to ~0.45 without
slowdown); unsure. H4–H7: no evidence yet beyond the simulation (F1).

**d. Direction.** The next runs (core seed 2/3) are still the most informative: every hypothesis is judged
against them. Starting now I would do the same, with one change: release `hyoked` as soon as `h` and `u` seed 2
finish rather than after seed 3, because H2 is the hypothesis the old logs put most in doubt. Nothing in progress
is wasted.

**e. Risk.** The slowdown may not reproduce at 48 rounds on the new seeds (old gap in rounds 33–48: 9.8 and 4.0
points; seed spread up to 5.6). Then H2/H3's success tests cannot be judged. Response: the update-size tests stay
decisive; seed 4 of the core is planned; extending `h`, `u`, `usep` to round 64 is first in line for spare money
(old gap widened to 6–13 points by rounds 49–64).

**f. Waste.** The first pool submission died in 3 s on a generator setting (spell-backward > 10 letters).
Rule: run every new generator configuration once on the laptop (scratch venv) before a GPU submission.

**g. Next 2 hours.** Read the first round lines of the three core runs; release seed 3 of `h`, `u`, `usep`;
harvest the base evaluation; run the test suite once more for the fp32 test. Stop: no further code changes to
the training path while seed 2/3 run, unless a run fails.
