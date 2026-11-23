# STATE — study `Nov-22-2026-01-vineeth-modal-optimizer-interference` — keep under ~60 lines; rewrite in place
Updated: 2026-11-23 (early, EST)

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
- See DECISIONS D1–D14; D15+ from this session.

## Blockers
- None.

## Next actions
1. Read `s01-tests` e2e result; copy pip freeze to `envs/grpo_wb/`.
2. Submit `s01-canary` and `s01-pools` together (independent).
3. From the canary: CARD.md numbers, budget table (DECISIONS), then `s01-base-eval` and core seed 2.
