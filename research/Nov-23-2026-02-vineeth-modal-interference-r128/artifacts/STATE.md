# STATE — study `Nov-23-2026-02-vineeth-modal-interference-r128` — keep under ~60 lines; rewrite in place
Updated: 2026-11-24 07:05 EST

## Objective
Follow-up of study 01 (PROJECT.md):
- the held-out slowdown and repair on about 300 unseen problems (HX);
- the training gap from round 64 to round 128 (HG);
- whether a shared-state run recovers when it switches to separate states (HR).

Budget $140. Spent about $23.5 (estimate; $11.1 of it is the hung screening run).

## Step-1 report to the owner (2026-11-24 05:15 EST)
- **Large held-out set:** 301 problems, SHA-256 `dce8620f…beeb4b` (F1). Reading check clean.
- **Round 64, D3 (F2):** slowdown `h − u` +1.29 points, repair `usep − u` +1.64 points. Both seeds are positive
  for both, but both are **not detected** (95% intervals [−1.29, +3.86] and [−0.94, +4.22]). Two seeds cannot
  detect a gap below about 3.7 points.
- These two pairs of runs do differ on unseen problems (problems-only intervals exclude zero), by 1–2 points, in
  the direction of the hypothesis.
- Base difficulty of the old 32 and the other 269 problems is the same (2.34 against 2.28 points).
- **D4:** the question is not settled. Step 2 goes ahead.

## Established
- The six round-64 checkpoints are on the Volume; all 30 files match their laptop SHA-256.
- The study-02 code passes `s02-tests` at dc095fd (31 unit tests; resume check, rescue start, large-set evaluation).

## Uncertain
- Whether the training gap grows or shrinks after round 64 (HG), and whether a held-out gap appears by round 128.
- usep truncates far more often than the other setups (15.6% / 6.9% against about 3% and 0.4%); exploratory.

## Decisions (and why)
- D1–D2: eligible problems and the band. The literal reading would cost about $0.50 per problem from a new source.
- D3: held-out rule. σ_seed = 1.75 points, fixed from study 01; detectable gap about 3.7 points with two seeds.
- D4: step 1 stops the study only if both the slowdown and the repair are "present" at round 64.
- D5: rescue "match" rule, R ≥ 0.7 and G_r ≥ G_h − 4 (written before the rescue run).
- D6: forecast $99 expected, $142 worst case; the worst case is checked before each step.

## Incidents
- 02:27 EST: `s02-hx-screen` hung 2.5 h in the grader (SymPy simplify without a time limit; about $8.5 lost).
  Fixed in dc095fd with a 10 s limit (IMPLEMENTATION-LOG).

## Paused (owner, 2026-11-24 ~06:55 EST)
"Submit experiments until 7:15 and then wait for my confirmation to use any tokens." No agent work after 07:15
until the owner confirms. Submitted jobs keep running on Modal.
- Running or queued: six `s02-x128-*` runs (canary u-s2 passed the exact-resume check at round 65: schedule
  matches, likelihood difference 0.0, optimizer step 256, round-65 seeds = `seed_for`); `s02-hx128-s{2,3}` wait
  for their seed's three runs.
- Not submitted: the rescue runs (step 3). D7: the projected total is $124–147, so the $20 reserve may not fit.
  **Question for the owner:** run step 3 as planned (about $19–22, plus $4–6 for its secondary large-set
  evaluation), run it without the secondary evaluation, or wait for the measured step-2 cost?
- Concurrency: with 6 GPU runs submitted at 06:53, Modal started 2–3 at once; the rest stayed PENDING.

## Next actions
1. After the owner confirms: harvest step-2 runs; check each resume check; D7 decision for step 3.
2. D3 at rounds 96 and 128; training gap by block (HG).
3. Step 3: rescue runs (D5); then reporting (Appendices A–D).
