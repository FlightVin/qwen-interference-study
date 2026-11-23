# Handover — study s01 (`Nov-22-2026-01-vineeth-modal-optimizer-interference`)

Written 2026-11-23 for whoever continues this work. Start with `reports/report.md` section 1; this file says where
everything is and what is still open.

## What the study established
- **Mechanism.** In GRPO post-training of Qwen3-1.7B, easy word puzzles trained with hard math slow hard math on
  its training problems through Adam's shared second moment.
- **Size of the cut.** The hard step shrinks to about √(hard share):
  - 0.21–0.26 of its solo size per real-gradient step with easy puzzles;
  - about 0.3 with hard puzzles;
  - about 0.45 with related math.
- **The cut is sufficient.** It alone reproduces the stall (H2).
- **Separate states.** Separate per-task Adam states (AdaTask's method) restore the step in every seed, and
  training-set learning on average over five seeds.
- **Held-out problems.** At 48–64 rounds the slowdown is not measurable, so there was no deficit to repair. The
  comparison detects about 1.1–3.4 points; the observed differences are 0.3–1.3.
- **Pre-set verdicts:**

  | Hypothesis | Verdict |
  |---|---|
  | H1 | supported (s2, s4) |
  | H2 | supported (s3) |
  | H3 | undecided (validity and puzzle condition fail in s2, s3) |
  | H4, H5 | undecided |
  | H6, H7 | supported (one seed) |

## Where things are
- **Mandate and owner instructions:** `artifacts/PROJECT.md`, `artifacts/project-instructions.md` (§1–§15, verbatim).
- **Records:**
  - `artifacts/FINDINGS.md`: F1–F34, with corrections appended, never edited in place;
  - `artifacts/DECISIONS.md`: D1–D31;
  - `artifacts/FAMILIES.md`: predictions written before each family ran;
  - `artifacts/log/reviews.md`: two-hourly reviews;
  - audits in `artifacts/audits/`, the final audit being `2026-11-23-final-audit.md`.
- **Harvested results:** `artifacts/results/<expid>/`:
  - `rounds.jsonl` per training run: one record per round with per-step diagnostics and the exact update split;
  - evaluation files;
  - `run.json` (config, dataset hashes, packages, GPU);
  - the held-out re-evaluations: `s01-hx-*/<run>_rNNN/eval_rNNN.json`.
- **Report and its build:**
  - `reports/report.md`;
  - `reports/tables/`, `reports/figures/` (offline copies of all 168 W&B charts in `figures/wandb/`);
  - the scripts in `reports/build/`, all rebuildable from harvested files:
    `~/.venvs/qis-analysis/bin/python reports/build/<script>.py`, for analysis, competing, figures, seed4,
    heldout, law, diagnostics and wandb_plots;
  - old_runs.py, which needs the main study's export in `~/Desktop/Courses/deep-rl/project/babel-export`.
- **W&B:** project https://forge.coreweave.com/wandb/RL-experiments/qis-optimizer-interference
  - 41 training runs;
  - the `s01-analysis` run (tables and figures): https://forge.coreweave.com/wandb/RL-experiments/qis-optimizer-interference/runs/s01-analysis-60b8ac2;
  - the `s01-report` artifact;
  - local exports in `artifacts/wandb/`.
- **Code:**
  - `src/ri/` (trainer `grpo.py`, arms, schedule, data, evaluation) and `src/scripts/` (train, yoke, base_eval,
    heldout_eval, wandb_export, wb_analysis, volume_hashes);
  - environment `envs/grpo_wb/`, with its pip freeze;
  - 26 unit tests in `tests/test_trainer.py` (run by the recipe `artifacts/exp/s01-tests.sh`).
- **Local backup:** `~/qis-checkpoints/s01/`, mirroring the Volume layout:
  - six full checkpoints (fp32 weights + Adam state, round 64): h, u, usep for seeds 2 and 3;
  - the traceability bundle: evaluation samples, step records, pools, W&B export, logs, job working directories;
  - manifests with path, size, local and Volume SHA-256, in `artifacts/backup/`.
- **Not backed up:** the bf16 weights (excluded by the owner).

## How to resume or extend
- **Load a checkpoint** by building a `ri.grpo.Trainer` for the same arm (as `train.py` does) and calling
  `trainer.load(path)`, the same code that wrote it; it is an exact resume
  (weights, both Adam states, companion momentum, accumulators, RNG).
- **Continue a run:** `python src/scripts/train.py --arm <arm> --seed <s> --rounds <N>`, with `RUN` pointing at a
  run directory that holds `ckpt.pt` and `rounds.jsonl` (see `artifacts/exp/s01-u-s2-x64.sh`).
- **Re-evaluate weights:** `src/scripts/heldout_eval.py --models <run>:<round>` (needs bf16 weights; they can be
  re-exported from a full checkpoint with `Trainer.save_bf16`).

## Open questions (report section 1, "What would settle it")
1. **Generalization.** Does the interference and its repair matter for unseen problems? Options:
   - a longer horizon (the main study's held-out differences appeared at 128 rounds);
   - hundreds of held-out problems;
   - more seeds.
2. **The law's offset.** Why R exceeds √share by about a third for easy puzzles. The layer level explains at most
   6%; the within-layer concentration of puzzle gradients is untested.
3. **Step size vs learning.** Why a ~0.45 cut did not stall the main study's Related run while lr × ½ stalled hard
   alone. One seed each.
4. **Clip vs state.** Separate states also change per-task clipping; a separate-state run with one global clip would
   separate the two.
5. **Gradient spikes.** Spikes from negative-advantage tokens with exploding importance ratios (no dual clip; F31)
   hit one problem repeatedly; a dual-clip loss is a cheap fix to test.

## Status at handover
- Every planned run, every follow-up, every owner-requested extension, the final audit, and the W&B upload are done.
- **Spend:** $270.5 metered of $280.
- **Before freezing:**
  1. Verify the local backup against the Volume hashes (job `s01-hashes`).
  2. Re-export W&B and redraw the offline charts.
  3. Record the final cost.
  4. Get the owner's explicit written approval for the **Complete Modal Cleanup** (CHECKLIST.md), which wipes every
     Modal Volume, including shared ones.
  5. After the wipe: `bin/mx freeze`.
- **Done 2026-11-23 14:20 EST (D32):** study frozen; Modal app stopped; Volumes `qis-data`, `qis-mx`, `qis-hf` deleted
  on the owner's approval. The data now exists only in this repository and in `~/qis-checkpoints/s01/` (six checkpoints
  and the trace bundle) — the bf16 weights are gone; re-create them from a checkpoint with `Trainer.save_bf16`.
