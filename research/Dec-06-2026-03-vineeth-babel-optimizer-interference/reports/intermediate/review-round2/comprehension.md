# Review round 2: cold read of draft 2 (9 Dec ~21:00Z)

## Confusions
- **Valid rounds.** Why discard resumed rounds?
- **Undefined terms:** "binds", "RMS-matched", "Phase A of four", "another role", "depth", "recovers by".
- **Attribution.** How the update and v are split into math and puzzle parts.
- **Seed-mean interval.** The method and the block length are not given.
- **Seed spread of 5.4.** Which runs?
- **43 vs 42 GB.** Implausible; a second Adam state should add about 13 GB.
- **"Without puzzles 2–6%".** The tables show 6.7, 8.2 and 9.9.
- **"Above √s by 0.015–0.14 in every block".** The first block is 0.68 against 0.37.

## Challenges
- **Clipping argument.** Adam is about invariant to a constant gradient scale, so only a clip factor that varies over time matters.
- **"Puzzles often help held-out math".** This needs paired-by-item differences.
- **"Transfer".** Held-out puzzles are new items of the trained tasks, so this is item-level generalization.
- **SOAP summary.** The primary window (1–128) gives −3.25 with the interval excluding zero; "small, not consistent" undersells it.
- **"Puzzles help Muon".** The math-only baseline is degenerate: signal collapse and truncation.
- **Optimizer ranking.** It rests on one learning rate per optimizer and two seeds.
- **"Longer answers explain the drop".** Untested; pass@1 among non-truncated answers would test it.

## Figures
- **Curve plots** are busy. Explain where the math-only mean ends.
- **norm_ratio:** explain why Adam ends at about round 56.
- **cost:** separate-state s0 tracks math-only, which the text ignores.
- **signal:** the dash-dot line appears in the bottom row only.
- **paired_effects:** shows seed-mean bars that no table reports.
- **heldout:** has no intervals.
- **mechanism:** an outlier squashes the scale, the figure sits in the wrong section, and most figures are not cited by number.

## Length
- 21 pages is too long. Aim for 8–10 pages plus appendices: cost, SGD, panel, reproducibility and per-run held-out tables.

## Top 5
1. Paired-by-item held-out differences.
2. Use one window (the primary) in the summary and reframe SOAP.
3. Define the attribution, fix 0.015–0.14 and rework the clipping argument.
4. Define the terms and fix 2–6% and 43/42 GB.
5. Cut to about 10 pages and cite and move the figures.
