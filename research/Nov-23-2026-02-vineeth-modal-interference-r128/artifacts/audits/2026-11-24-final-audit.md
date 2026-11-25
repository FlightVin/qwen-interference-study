# Final audit — study 02 (2026-11-24 23:40 EST)

Ground truth: Modal (`modal profile current`, `modal volume ls`, `bin/mx status`, `bin/mx cost --metered`), git,
files on the laptop, and an independent recomputation by a reviewer subagent that did not use the study's analysis
scripts (reports/build/). Labels: **verified** (checked against ground truth now), **claimed** (record only).

## Owner instructions (§1)
| # | Requirement | Evidence | Label |
|---|---|---|---|
| 1 | Profile `new`, workspace `kushal-for-vineethb`; profile never switched | `modal profile current` = new; metered cost: workspace = study ($171.70) | verified |
| 2 | No paid work on the old workspace | every job's app is `qis-nov23-02` under profile `new`; the old workspace was not queried | claimed |
| 3 | Budget $140, raised by the owner to $185 (D9) | estimate $171.35, metered $171.70 ≤ $185; reserve $13.3 (D12 accepted) | verified |
| 4 | Every rule written before the run it judges | D3–D5 committed 2026-11-23 23:10 EST (cf4f1b6), before every judged run; D9 commit 15:31 before rescue submit; D12 before `s02-hx-rescue` | verified |
| 5 | Protocol identical to study 01 | all 26 GPU jobs of steps 1–3 on A100-80GB; same code paths; exact-resume checks pass at every first resumed round (65, 97, 105, 113, 129; rescue 65) | verified |
| 6 | No new seeds, companions or Adam variants | runs: h, u, usep, rescue; seeds 2, 3 only | verified |
| 7 | Delete Volume checkpoints after hash-verified laptop copies | 1,387 / 1,387 SHA-256 match; `runs/`, `ckpt64/` deleted; Volume now holds `pools/`, `wandb/` | verified |
| 8 | Appendices A–D in study 01's report; body unchanged except intro paragraph and dated notes | `git diff 19c3b37^` of report.md: 0 body lines removed; 1 intro paragraph; notes in Sections 6, 7, 10; 8 `appx-` figures embedded and present | verified |
| 9 | Commit and push after every change; W&B key never printed or stored | `git status`: clean, up to date with origin; no key in the repository (grep) | verified |
| 10 | Two seeds: no claim beyond them | every held-out statement says "not detected" or "these two runs only" | verified |

## Recomputed numbers (independent reviewer)
| Claim | Reported | Recomputed | Agree |
|---|---|---|---|
| Held-out pass@1, r128 (8 models) | 3.49/8.14/4.73; 7.35/5.52/8.43; 7.35/3.90 | identical | yes |
| Held-out pass@1, r96 (6 models) | 4.69/7.35/4.11; 5.07/5.07/6.19 | identical | yes |
| Held-out pass@1, r64 | u-s3 3.94 | 3.945 (95/2408) → 3.95 | rounding; fixed in the appendix |
| D3 verdicts, 12 comparisons | all not detected | all not detected | yes |
| HG h−u, rounds 49–64 → 113–128 | s2 +10.84 → −3.81; s3 +14.84 → +9.77 | identical | yes |
| HG usep−u | s2 +14.36 → −0.49; s3 +9.96 → +11.82 | identical | yes |
| u/h step, blocks 9–16 | 0.33–0.58 | 0.327–0.579 | yes |
| D5 R, t*, window | 0.47 (29.8; 42–97), 0.61 (24.5; 37–92) | identical | yes |
| Rescue rounds 65–72 success | 10.6/9.2 vs u 8.0/11.1 | 10.55/9.18 vs 8.01/11.13 | yes |
| W&B round rows vs rounds.jsonl | 515 / 522 equal; 7 redone rounds | (study check) | verified |

## Alternative explanations (reviewer), now in the appendices
- Seed-2 held-out reversal is broad (97 problems favour u, 35 favour h; 3.2 points without the top 10) and not
  caused by truncation (u truncates more; u leads within 4,096 tokens). The seed-2 `h` run is weak (training
  plateau 15–20%). Seed luck cannot be ruled out.
- The training gap shrinks partly because `u` keeps learning at a cut step; in seed 3 a ceiling near 31–33% for `h`
  may contribute.
- The copied second moment fits seed 2's rescue better than seed 3's (step ratio 0.78–0.92 late). The
  "no transient" reading of rounds 65–72 is weak (within block noise).

## Issues found and fixed
- F3 truncation ranges for rounds 96 and 128 were swapped; corrected in F3 with a dated note (21:20 EST).
- F4 first used blocks 8 and 16, not PROJECT's windows; the HG lines were added (21:35 EST).
- Rounding of u-s3 at round 64 in the appendix (3.94 → 3.95).
- DECISIONS timestamps D1–D5 read 00:10–00:30 EST 2026-11-24, but git commits them at 2026-11-23 23:10 EST; the
  text times are late by about one hour. Order against the runs is unaffected (git time is earlier).
- FINDINGS F3 and F4 were amended in place with dated notes, not appended as new entries (study 01's convention).
  The amendments are marked in the text.

## Rows
Counted by script: 10 owner-requirement rows (9 verified, 1 claimed); 10 recomputed-number rows.
