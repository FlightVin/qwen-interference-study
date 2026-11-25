# Handover — study 02 (`Nov-23-2026-02-vineeth-modal-interference-r128`)

Written 2026-11-24 for whoever continues this work. The results are reported only as Follow-up Appendices A–D of
study 01's report: `research/Nov-22-2026-01-vineeth-modal-optimizer-interference/reports/report.md` (owner §1 part 5:
no separate final report). This file says where everything is and what is still open.

## What the study found
- **Held-out (HX), 301 problems, D3 rule:** not detected at rounds 64, 96 and 128 for the slowdown (`h − u`), the
  repair (`usep − u`) and `usep − h`; not detected for the rescue at round 128. Round 64: both seeds in the
  hypothesised direction (+1.3 and +1.6 points). Rounds 96 and 128: the seeds disagree in sign; in seed 2 the shared
  state scores highest. Two seeds detect only gaps of about 3.7 points or more (F2, F3, F5).
- **Training gap (HG):** against HG for the slowdown. `h − u` shrinks from rounds 49–64 to 113–128 in both seeds
  (+10.8 → −3.8; +14.8 → +9.8). `usep − u`: seed 2 shrinks to about 0, seed 3 +1.9. The shared state's hard step
  stays about 0.4–0.5 of `h`'s (F4).
- **Rescue (HR), D5 rule:** not applicable in both seeds. Separate states copied from the shared state did not
  restore the hard step within 64 rounds (R = 0.47, 0.61 < 0.7). No transient in rounds 65–72. Likely reason,
  untested: the copied second moment keeps the puzzles' large divisor (β2 = 0.999, about 1,000-step memory) (F5).

## Where things are
- **Mandate:** `artifacts/PROJECT.md`; owner instructions verbatim: `artifacts/project-instructions.md`.
- **Records:** `artifacts/FINDINGS.md` (F1–F5), `artifacts/DECISIONS.md` (D1–D13), `artifacts/IMPLEMENTATION-LOG.md`,
  audit `artifacts/audits/2026-11-24-final-audit.md`.
- **Tables and scripts:** `reports/tables/` (`d3_r064/096/128`, `hg`, `d5`), built by `reports/build/d3.py` and
  `reports/build/hg_d5.py`; figures by `reports/build/appx_figs.py` into study 01's `reports/figures/appx-*.png`.
- **Per-round summaries:** `artifacts/results/s02-rounds/*.summary.jsonl` (full `rounds.jsonl` files are too large
  for git; they are on the laptop).
- **W&B:** project `RL-experiments/qis-optimizer-interference`; exports in `artifacts/wandb/` (13 runs).
- **Checkpoints and weights:** only on the laptop, `~/qis-checkpoints/s02/qis-data/<study>/runs/` (270 GB; final
  `ckpt.pt` of 8 runs at round 128, bf16 weights at rounds 96 and 128, samples, step logs). Manifest with SHA-256:
  `artifacts/backup/manifest-runs.jsonl`, verified 1,387 / 1,387 against the Volume before deletion. Study 01's
  round-64 checkpoints: `~/qis-checkpoints/s01/`.
- **Modal:** Volume `qis-data`, workspace `kushal-for-vineethb`, profile `new`. Only `pools/` and `wandb/` of this
  study remain on the Volume.

## Cost
$171.35 by the harness estimate; Modal metered $171.70 (2026-11-24 23:00 EST). Budget $185 (raised from $140, D9).
Breakdown in Follow-up Appendix D.

## Open questions, concrete
1. **Held-out effect.** About 9 seeds per setup would detect a 2-point held-out gap (σ_seed 1.75, SE_prob 0.4).
   New seeds from scratch were excluded here.
2. **Reversibility.** A rescue that resets the hard-math second moment (or fills it from hard-math gradients only)
   at round 64 would test whether the slowdown is a pure step-size effect. It is a new Adam variant.
3. **Why the training gap shrinks** after round 64 while the step stays cut (seed 2: `h` plateaus near 15–20%).
4. **Truncation** reaches 40% of held-out answers at round 128 (8,192-token limit); late held-out pass@1 partly
   measures answer length.

## Lessons for the next study (also in `harness/modal/CARD.md`)
- Set job time limits from the slowest recent rounds plus 30%; a time-limit stop is not retried.
- Large-set evaluation at late rounds takes up to 55 min per model; allow 1 h per model.
- The harness must treat a lost connection as "unknown", never as a failed job (fixed in `harness/mx/remote.py`).
- Any symbolic check in the grader needs a time limit (fixed in `src/ri/grading.py`).
