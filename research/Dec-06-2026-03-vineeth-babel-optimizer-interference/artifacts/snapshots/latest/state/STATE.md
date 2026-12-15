# STATE — study Dec-06-2026-03 (2026-12-15 03:15Z)

Purpose: the compact scientific state. The previous version (9 Dec, with later notes) is archived verbatim in
`artifacts/log/2026-12.md` (entry 2026-12-15 ≈03:15Z).

Objective: does adding hard puzzles slow GRPO math learning, and which mechanism explains it, across Adam, SOAP and
Muon. Conditions: H (math only), HR (math + puzzles, shared optimizer state), HRsep (separate state and clipping).

Scope (owner, PROJECT A4–A5): Phase A (Qwen3-1.7B, thinking off) complete. Phase B (Qwen3-1.7B, thinking on,
cap 30,720 tokens) runs 80 rounds with the same 19-run matrix, nothing else changed. SGD descoped. Phases C and D
cancelled. No storage beyond 500 GB NFS. Reports are Markdown only (no PDF); the Phase A report leads with rounds 1–128.

Established (Phase A, final, rounds 1–128, 2 seeds; reports/intermediate/report.md):
- Interference on training math (H − HR, points): Adam −3.03 / −5.08; SOAP −3.25 / +1.12; Muon +7.04 / +6.79.
  Muon's positive values are against a degraded math-only reference.
- Held-out at r128, HR − H, math / puzzles: Adam +8.7 / +48.7 and +0.2 / +47.4; SOAP +7.0 / +44.3 and
  +5.0 / +37.2; Muon +2.2 / +12.2 and +0.7 / +16.2. Puzzles are learned; held-out math is not lower with puzzles.
- A restarted run (SOAP HRsep s1, attempt 3) differed from its archived attempt 1 by up to 26.9 points of puzzle
  training success (r81–96): puzzle effects between mixed runs are not judged against noise.
- Grader: Phase A audit done (44 puzzle flags cleared; 1 math item excluded).

Phase B progress (screening = estimating each candidate's difficulty: ≤ 64 draws, stop at the 6th success; an item
is eligible with 64 draws and k ≤ 5; targets per split 11/11/11/11/10/10 for k = 0–5):
- Puzzle screen complete. Wave 1 (both roles) filled every train bin; held-out k = 5 was short (8/10), so wave 2
  screened held-out items; it stopped after shard 3 when k = 5 reached 12 (DECISIONS 2026-12-15 ≈02:35Z).
  Held-out pool 256/54/27/23/22/12. Unparsed 1.1–1.5%, truncation ≤ 0.45%.
- Math screen: 14 of 24 shards done (see CHECKLIST for live progress). Truncation 2.4–6.1% per shard, concentrated in
  a few items. Tally after 14 shards: held-out 156/32/19/16/15/10, train 125/24/6/13/10/5. Train k = 5 (≈8.7) and
  train k = 2 (≈10.5) projected short → train-only expansion `boi-B-mascr-x1t-00..15` (463 items) submitted 15 Dec
  ≈14:00Z (DECISIONS); cancel unstarted shards if the final tally fills every train bin. No expansion yet (DECISIONS 15 Dec ≈10:50Z): screen `math_ext1`
  (train only) if the final tally, or the check when no math shard waits, shows a bin short.

Uncertain / risks:
- Math screen end: ≈16 Dec 12Z–17 Dec 00Z. Preempt has started none of my jobs since 14 Dec ≈19Z; L40-class GPUs
  need ≈28–31 h per shard; each preemption costs up to one open batch (≈3–4 h).
- Grader: Math-Verify comparison timeouts count as wrong (same in Phase A); some items truncate on 23–25 of 64 draws.
  Both go into the Phase B grader audit with the zero-success items.
- Phase B storage: local-first checkpoints within 500 GB (DECISIONS 13 Dec 23:35Z); not yet exercised at scale.

Decisions in force:
- Move rule: a preempt job that has not started moves to general when a general GPU frees (cancel first; one writer
  per shard; saved items carry over). All waiting shards moved (09 ≈10:50Z, 14 ≈12:17Z, 01 ≈12:31Z, 15 ≈12:33Z, 15 Dec).
- Never resume from BF16 checkpoints; never reset optimizer state midway; never replace weak seeds; never stop a run
  for low reward; held-out results never drive decisions.

Next actions:
1. Finish the math screen (harvest and check each shard; re-tally bins at ≥ 10 shards).
2. Grader audit: zero-success items, comparison-timeout items, high-truncation items → `boi.select --phase B`.
3. Write Phase B primary recipes (80 rounds, code 45091fb+, local-first checkpoints, Phase A memory per run,
   matched trios start together); canary first.
4. Clean up test leftovers (NFS tests/runs; /scratch on m5-20, u5-28, v9-28) with a CPU job.
