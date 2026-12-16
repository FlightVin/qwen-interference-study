# STATE — study Dec-06-2026-03 (2026-12-15 23:50Z)

Purpose: the compact scientific state. The previous version is archived verbatim in `artifacts/log/2026-12.md`
(entry 2026-12-15 ≈23:50Z).

Objective: does adding hard puzzles slow GRPO math learning, and which mechanism explains it, across Adam, SOAP and
Muon. Conditions: H (math only), HR (math + puzzles, shared optimizer state), HRsep (separate state and clipping).

**Status: experiments halted (owner, 15 Dec ≈22:00Z; cluster offline 16 Dec 03:00Z).** No study job remains in
Slurm. All data and logs are on the laptop (`artifacts/EXPORT.md`). Remaining work is offline: the final report.

Scope (owner, PROJECT A4–A5): Phase A (Qwen3-1.7B, thinking off) complete. Phase B (thinking on, cap 30,720 tokens)
stopped during screening: no Phase B training ran. SGD descoped. Phases C and D cancelled. Reports Markdown only.

Established (Phase A, final, rounds 1–128, 2 seeds; reports/intermediate/report.md):
- Interference on training math (H − HR, points): Adam −3.03 / −5.08; SOAP −3.25 / +1.12; Muon +7.04 / +6.79.
  Muon's positive values are against a degraded math-only reference.
- Held-out at r128, HR − H, math / puzzles: Adam +8.7 / +48.7 and +0.2 / +47.4; SOAP +7.0 / +44.3 and
  +5.0 / +37.2; Muon +2.2 / +12.2 and +0.7 / +16.2. Puzzles are learned; held-out math is not lower with puzzles.
- A restarted run (SOAP HRsep s1) differed from its archived attempt by up to 26.9 points of puzzle training
  success (r81–96): puzzle effects between mixed runs are not judged against noise.
- Per-layer gradient sums (30 groups) exist for every step of every Phase A run in the full step logs; the report
  used only whole-model values. A spot check (Adam HR s0) shows near-zero mean cosines in every sampled layer.

Phase B final screening state (eligible = 64 draws and k ≤ 5; target 11/11/11/11/10/10 for k = 0–5):
- Puzzle: complete. Held-out 280/66/29/24/22/12; train 189/59/34/32/20/12. Every bin filled.
- Math: main screen 17 of 24 shards complete, 7 partial; 1,590 of 1,804 candidates screened (held-out 919/1,035,
  train 671/769). Expansion (train only) 53 of 463 items. Held-out 239/43/26/20/19/14 (filled); train incl.
  expansion 199/30/19/21/15/8 (k = 5 short by 2). Truncation 4.5% of draws, concentrated in a few items.
- Grader audit of Phase B items not done.

Final report delivered: `reports/final/report.md` (16 Dec; reviews in `reports/final/review-round1/`, `review-round2/`).
Review corrections now part of the record: the stall rule flags the noise-only pair (stall noise 8.2 points); Muon's
AdamW part ran at 1.2e-5; separate states also enlarge the total update ≈1.3–1.45×; against the repeat, Adam seed 0's
effect of puzzles is −7.88 (1.62× the gap); Muon rank correlations corrected (IMPLEMENTATION-LOG 2026-12-16).

Next actions (offline, optional): per-layer cosines and shares from the full step logs; state-vs-clip replays; Muon
task split from replays.
