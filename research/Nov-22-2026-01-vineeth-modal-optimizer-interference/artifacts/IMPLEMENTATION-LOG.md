# IMPLEMENTATION-LOG — study `Nov-22-2026-01-vineeth-modal-optimizer-interference` — how the machinery behaves; never results

<!-- Dated entries of two kinds:
     1. Harness or image changes: symptom, cause, change, commit, verification, the rule that follows.
     2. Operational lessons: Modal behaviour, costs measured, failures and recoveries. -->

- **2026-11-22 — how the phase-2 data came from Babel.** The Slurm harness was cloned into the project folder for
  this one task (owner's permission) and removed afterwards. Slurm job 11250779 (`qis-export-data`, CPU, commit
  `5263901`) listed `/data/user_data/vineethb/arnav/deep_rl_project` and copied `data/` to
  `~/arnav/export-modal` on `/home`, without files over 200 MB, weights, checkpoints, the model cache and
  `raw_outputs/`. The listing took 12 minutes and the copy of 434 MB took about 4. `rsync` to the laptop took
  25 s; `modal volume put` of 448 MB took 79 s. Slurm job 11251072 (`qis-export-cleanup`) deleted the staging
  copy; the originals under `/data` are untouched (`data/final` still 1.6 MB). Result: FINDINGS F2.
  Lesson: `/data/user_data` is visible on compute nodes only, but harvested results and Slurm logs of phase 2
  were already on `/home` (`~/arnav/drl-results`, `~/arnav/drl-logs`).
- **2026-11-23 — `mx watch` crashed on a partly written run-account file.** Symptom: the watcher exited with
  `UnicodeDecodeError: 'utf-32-be' codec can't decode` in `remote.run_account`. Cause: it read `mx-run.json`
  while the container was writing it; the bytes held NULs, and `json.loads` raised `UnicodeDecodeError`, which the
  handler (`except json.JSONDecodeError`) did not catch. Change: catch `ValueError` (both errors are subclasses);
  test `TestRunAccount` added; `bin/mx-test` passes 15/15 (run with `MX_STUDY` unset: with it set, the test
  `Studies.test_new_and_resolve` resolves the real study instead of its temporary one; pre-existing, not changed).
  Rule: after a watcher crash, re-arm it; it carries no state.
- **2026-11-23 — reasoning-gym word lengths.** `spell_backward` in reasoning-gym 0.1.25 has no word longer than 10
  letters; `min_word_len=11` raises `IndexError` (run `s01-pools`, first attempt, 3 s). Hard spell-backward levels
  are now 7–9, 8–10 and 10 letters. Checked with a laptop venv (`reasoning-gym==0.1.25`, analysis only, in the
  session scratchpad, not in the repository).
- **2026-11-23 — code port.** `src/ri/` and `src/scripts/` replace phase 2's `ri/` and `scripts/train_grpo.py`.
  Removed phase-2 behaviours (PROJECT.md §7.1): the checkpoint lock file, the free-disk check, the deletion of the
  checkpoint at the end of a run (non-core checkpoints are deleted by an explicit recipe phase instead). Changed:
  the two tasks' gradients are kept apart exactly in fp32 (phase 2 used total minus a bf16 copy); the companion
  first moment for the update split is fp32 on the GPU (phase 2: bf16 in pinned CPU memory); checkpoints are
  written synchronously from the GPU (no CPU snapshot) after the round record, so a resume never loses a record.
  Tests: `tests/test_trainer.py`, 24 tests, pass on Modal (`s01-tests`).
- **2026-11-23 — laptop analysis environment.** `~/.venvs/qis-analysis` (outside the repository): matplotlib 3.10.7,
  numpy 2.5.5, for figures only (`reports/build/figures.py`). Nothing that runs on Modal uses it.
- **2026-11-23 — hard-puzzle screening volume.** Stage 1 kept 2,124 of 2,611 candidates (0–3 correct of 16; 1,385
  of them at 0/16), so stage 2 samples about 102k attempts (~75 min on one A100). The protocol's 0–3 rule is kept;
  a narrower rule would have saved about $3 but changed the screening of PROJECT.md §5.
- **2026-11-23 — a preemption before the first checkpoint made a run unrecoverable.** Symptom: `s01-hlr2-s2`
  FAILED after 5.8 min: Modal interrupted attempt 1 in round 2; attempt 2 stopped with "has 1 recorded rounds but no
  checkpoint; refusing to restart from round 1". Cause: phase 2's guard (kept in `train.py`) refuses to restart a
  run that has records but no checkpoint; checkpoints come every 8 rounds, so any interruption in rounds 1–8 hit it.
  Change: if no checkpoint was ever written (no `ckpt_log.jsonl`), move the partial `rounds.jsonl` aside
  (`rounds.before-first-ckpt.attempt<N>.jsonl`) and restart from round 1; if a checkpoint was written and is gone,
  refuse as before. Test: phase `early-preempt` in `s01-tests`. Rule: a resume guard must distinguish "nothing
  durable yet" from "durable state lost". Runs at risk until their round 8: those in their first 8 rounds at the
  time (`hlr05` s2); none had failed.
- 2026-11-23 13:40 EST: W&B analysis layer uploaded (job s01-wbup-01): run `s01-analysis-60b8ac2` (6 tables, 190
  figures), artifact `s01-report` (781 files), 28 training-run summaries updated (0 failed). The W&B server of this
  project is https://forge.coreweave.com/wandb (not wandb.ai); links corrected in the handover and the chart index.
