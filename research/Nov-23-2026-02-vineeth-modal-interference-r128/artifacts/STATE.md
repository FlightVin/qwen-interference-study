# STATE — study `Nov-23-2026-02-vineeth-modal-interference-r128` — keep under ~60 lines; rewrite in place
Updated: 2026-11-24 02:50 EST

## Objective
Follow-up of study 01 (PROJECT.md):
- the held-out slowdown and repair on about 300 unseen problems (HX);
- the training gap from round 64 to round 128 (HG);
- whether a shared-state run recovers when it switches to separate states (HR).

Budget $140. Spent about $11.2 (estimate; 3.3 h of it is the hung screening run).

## Established
- The workspace is ready: the self-tests pass, phase-2 data is verified (n_bad 0) and the W&B key is accepted.
- The six round-64 checkpoints are on the Volume under `ckpt64/`. All 30 files match their laptop SHA-256
  (`results/s02-ckpt64-hashes/compare.json`).
- The study-02 code passes `s02-tests` at dc095fd (31 unit tests; resume check, rescue start, large-set evaluation).
- Phase 2's screening record already places 206 eligible Omni-MATH problems in the band 1–8 of 128 (D1, D2),
  including the 32 old held-out problems. Their mean screening success is 2.26%.

## Uncertain
- How many P1 and P2 problems reach the band (expected about 100).

## Decisions (and why)
- D1–D2: eligible problems and the band. The literal reading would cost about $0.50 per problem from a new source.
- D3: held-out rule. σ_seed = 1.75 points, fixed from study 01; detectable gap about 3.7 points with two seeds.
- D4: step 1 stops the study only if both the slowdown and the repair are "present" at round 64.
- D5: rescue "match" rule, R ≥ 0.7 and G_r ≥ G_h − 4 (written before the rescue run).
- D6: forecast $99 expected, $142 worst case; the worst case is checked before each step.

## Incidents
- 02:27 EST: `s02-hx-screen` cancelled after a 2.5 h hang in the grader (SymPy simplify with no time limit; about
  $8.5 lost). Fixed in dc095fd with a 10 s limit; saved stages are not sampled again (IMPLEMENTATION-LOG).
  The screening total is still expected inside its $17 worst case.

## Running
- `s02-hx-screen` (resubmitted 02:45, sha ca16064): the rest of stage B, then stage C and the selection.
- `s02-hx64-s2`, `s02-hx64-s3`: wait for the screening; base model and the six checkpoints on the large set.

## Next actions
1. When the screening ends: harvest, record the set's size, SHA-256 and groups in FINDINGS; reading check of
   about 20 graded base answers.
2. When the evaluations end: D3 analysis, fresh base pass@1 of the old 32 against the new problems; report here; D4.
3. Step 2: copy `ckpt64/<run>` to `runs/<run>`; canary one extension run and read its resume check.
