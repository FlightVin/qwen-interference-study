# STATE — study `Nov-22-2026-01-vineeth-modal-optimizer-interference` — keep under ~60 lines; rewrite in place
Updated: 2026-11-22 23:20 EST

## Objective
Test whether Adam's shared state causes the slowdown of hard math by easy (and hard) word puzzles under GRPO,
and whether separate optimizer states per task remove it (PROJECT.md H1–H7; 22 runs; $250; results by 11-27).

## Established
- Phase-2 data on Modal and verified (F2); update split logged only for seed 1 of the old runs (F3).
- Old logs (F6, exploratory, one seed): hard update R = 0.22 of Hard only in rounds 1–48, R/S = 1.0–1.7 per
  block, R correlates with S (0.91) not with arrivals (0.04). Related cut the hard step to ~0.45 but did not
  slow hard learning → a step cut alone may not be sufficient; H2 (`hyoked`) is the key test.
- The likelihood of stored correct solutions falls even in Hard only (F6): use d_H projections as likelihood
  change only, not as progress.
- Simulation (F1): shared state → hard 0.25 of solo; separate states → 1.00.
- Code in `src/` (commit `56271e5`+): 24 unit tests pass on Modal incl. the separate-state equivalence test.

## Uncertain
- Cost per round and memory on A100-80GB (canary decides).
- Whether harder reasoning-gym levels fill the 2–6/64 band (pools run decides).
- Whether the slowdown reproduces at 48 rounds with new seeds (gap was 4.0–9.8 points in old rounds 33–48).

## Decisions (and why)
- A100-80GB for all runs; expected total ~$145 (D18). Pools built (F9); easy probes (F7); canary passed (F8).
- Owner 2026-11-23: all Adam state fp32 (verified for every run, F10); two-hour reviews a–g in
  `log/reviews.md` until freeze — scheduled as a session cron job; **a new session must re-create it**.
- `hyoked` seed 2 is released as soon as `h` and `u` seed 2 finish (review 1).

## Blockers
- None.

## Next actions
1. Read the first round line of `s01-h-s2`, `s01-u-s2`, `s01-usep-s2`; then submit seed 3 of the three arms.
2. Harvest `s01-base-eval`; record round-0 numbers in FINDINGS.
3. When `h`/`u` seed 2 finish: harvest, `analysis.py`, submit `s01-hyoked-s2`, second wave (uh, uhsep, peasy,
   phard, ub2, hb2, hevent, unoclip, ualt), W&B export.
