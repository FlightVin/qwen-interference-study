# STATE — study `Nov-22-2026-01-vineeth-modal-optimizer-interference` — keep under ~60 lines; rewrite in place
Updated: 2026-11-23 04:25 EST

## Objective
Test whether Adam's shared state causes the slowdown of hard math by easy (and hard) word puzzles under GRPO,
and whether separate optimizer states per task remove it (PROJECT.md H1–H7; 22 runs; $250; results by 11-27).

## Established
- Slowdown reproduced (seeds 2, 3; both windows): h − u = 6.1, 8.6 (rounds 33–48); 10.8, 14.8 (49–64) points (F14, F18).
- H1: hard update in u = 0.13–0.32 of h, within 2× of √(share), all blocks both seeds once the step-1 split
  artifact is excluded (D23); pre-set: supported s2, undecided s3 (block 1 = 0.79 from that artifact).
- H3 (decisive test, rounds 33–48): supported in both seeds — usep 16.9 / 14.6 vs h 9.7 / 14.5, u 3.6 / 5.9 (F18).
  Validity check and the puzzle-training condition miss (F16, F18). Seed 2 usep > h by 7.2 (> N = 4.8).
- H7 supported (unoclip R 0.11/0.22; ualt 0.20/0.37; F15). H4 undecided by rule; β2 = 0.95 does not lift the cut
  (F17). Hard puzzles get learned (F13): H5 premise fails; uh s2 slows by 3.9 only; uhsep restores (0.95).
- H2 (seed 2): hyoked (hard alone, step cut to u's size) = u within 1 point in both windows; short answers
  without puzzles → "behaviour" explanation ruled out for s2 (F21). Validity fails 1/8 blocks → hyoked2 (D24).
- H3 window 49–64 undecided (1 of 2 seeds recovers; F20). H5 undecided by pre-set rules, update sizes as
  predicted (F22). H6 supported on update size, learning barely changed (F19). H1 supported in s4 too.
- Probes fall as skill rises (F12): likelihood gain measures change, not progress.
- All Adam state fp32 (F10). Base evaluation F11. Pools F9.

## Uncertain
- H2 confirmation: hyoked s3, hyoked2 s2 (running).
- How hard learning depends on step size (knee or graded?) — follow-up F-dose (D25): hlr05, hlr2.
- Why usep exceeds h in seed 2: larger total step, help from puzzle updates, or noise (seed 4 + a follow-up).
- usep answers grow longest (4.1–4.3k tokens): behaviour as a competing explanation.

## Decisions (and why)
- A100-80GB for all runs; expected total ~$145 (D18). Pools built (F9); easy probes (F7); canary passed (F8).
- Owner 2026-11-23: all Adam state fp32 (verified for every run, F10); two-hour reviews a–g in
  `log/reviews.md` until freeze — scheduled as a session cron job; **a new session must re-create it**.
- `hyoked` seed 2 is released as soon as `h` and `u` seed 2 finish (review 1).

## Blockers
- None.

## Next actions
1. After `s01-tests` passes: submit `s01-hlr05-s2`, `s01-hlr2-s2` (F-dose).
2. Harvest usep s4, s4 extensions, hyoked s3, hyoked2 s2; F-entries; W&B batch 2.
3. Figures and report results section as results arrive; audit before the report.
