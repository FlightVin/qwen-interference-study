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
