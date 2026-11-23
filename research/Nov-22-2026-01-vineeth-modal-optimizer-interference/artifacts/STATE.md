# STATE — study `Nov-22-2026-01-vineeth-modal-optimizer-interference` — keep under ~60 lines; rewrite in place
Updated: 2026-11-23 12:17 EST (review 8)

## Objective
Test whether Adam's shared state causes the slowdown of hard math by easy (and hard) word puzzles under GRPO,
and whether separate optimizer states per task remove it (PROJECT.md H1–H7; 22 runs; $250; results by 11-27).

## Established (seeds 2–4 unless stated)
- Slowdown reproduced in every seed and both windows: h − u = 6.1/8.6/7.4 (rounds 33–48), 10.8/14.8/9.2 (49–64).
- H1 supported s2, s4; s3 undecided only through the step-1 split artifact (D23; also lifts u-s4 block 1, F29).
- H2 supported in the valid seed (s3, −0.6); s2 hyoked/hyoked2 within 1.2 points but validity fails (F21, F26, F27).
- H3: rounds 33–48 supported (recovery 2.19/1.02/0.33); 49–64 undecided (1.32/0.67/−0.16) (F18, F20, F24).
- H4 undecided (β2 0.95 no help, F17); H5 undecided, R(uh) ≈ 0.3, uhsep restores, hard puzzles are learned (F13, F22);
  H6 supported on update size (F19); H7 supported (F15).
- Dose (F25, F28): lr ×0.5 stalls (3.8%), ×1 9.7%, ×2 8.1% and −9 points MATH-500.
- Scope (F29, independent review): all learning effects are training fit; held-out hard pass@1 (rounds 40–64)
  h 5.1, u 3.5, usep 5.1 (base 2.3, noise ±2) — unresolved.
- All Adam state fp32 (F10).

## Uncertain
- Whether separate states restore learning on average (F-core-more, seeds 5–6 running; u-s6 harvested).
- Separate states change clipping together with the state; not separated.

## Decisions (and why)
- A100-80GB for all runs (D18). Owner: fp32 Adam state; two-hour reviews (session cron job, every 2 h at :17;
  **a new session must re-create it**); runs to 64 (D19); cap 24 active runs (D22).
- Follow-ups: F-dose (D25), F-core-more seeds 5–6 at fc149e7 (D26).

## Blockers
- None.

## Next actions
1. Harvest h/u/usep s5, h/usep s6 as each ends; check rounds; analysis per F-core-more's rule; F30.
2. W&B batch: hlr05, hlr2, hyoked-s3, hyoked2-s2, seeds 5–6.
3. Final report wording; audit; handover; delete kept checkpoints; cost; README; freeze; CronDelete.
