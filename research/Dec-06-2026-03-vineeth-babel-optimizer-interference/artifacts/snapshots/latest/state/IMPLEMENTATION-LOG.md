# IMPLEMENTATION-LOG — how the orchestration machinery behaves here

<!-- Purpose: record how the machinery behaves in this project. Never record results here.
     Record two kinds of entry, each with a date:
     1. Harness changes (bin/, lib/, scripts/, templates/, selftest/, docs/, agent.md): symptom,
        cause, change, harness commit, verification (tests + self-tests), rule that follows.
     2. Operational lessons: Babel quirks, permission patterns, recovery procedures.
     Write in the agent.md "Writing standard" (ASD-STE100 style). Example: examples/implementation-log-example.md -->

## 2026-12-06 — first-run setup

- Branch `babel-optimizer-interference` (pushed). Harness `slurm-agentic-engineering` @ `6fe1d6f`, nested in the
  study folder and git-excluded. Launcher `../env.sh` + `../ae-run` export `AE_REPO`, `STUDY`, `AE_HOME`, `HARNESS`.
  `ae paths` resolves correctly from a fresh `env -i` shell.
- `config.sh`: `AE_REMOTE_REPO='$HOME/research/<ID>/repo'`, `AE_REMOTE_ROOT='$HOME/research/<ID>/ae'`,
  standby names `boi-dbg*`, `AE_INV_PREFIX=boi-inv`, `PROJ_DATA=/data/user_data/vineethb/research/<ID>`.
- Volatile records are git-excluded via `.git/info/exclude`: `artifacts/{state,results,log,inv,reviews}/`,
  `artifacts/config.sh`, `artifacts/.ae-*` (the `ae-watch` watermark `artifacts/.ae-watch-wm` made the tree dirty
  and blocked `ae submit` until excluded). `bin/snapshot` copies them to `artifacts/snapshots/latest/` for commits.
- `ae setup`/`ae doctor`: all three QOSes held; repo on Babel at the branch head; `/home` 63 GB free.
- Self-tests passed (2026-12-06): `ae-smoke` pinned, `preempt_cpu_qos`; `ae-smoke-dep` `ran_after_parent: true`;
  `ae-smoke-gen` on `general`/`normal`, L40S visible with 0 MiB used, `/data/user_data` mounted.
- Babel quirk: `srun` is refused on `preempt` ("Only sbatch jobs are allowed"). Inspect compute storage with a job.
- Trap: a `cd ../..` from the study folder leaves the repo; run git with absolute paths.

## 2026-12-14 ≈11:00Z — Babel /home full again (pinned worktrees); `ae prune --yes`

- **Symptom.** `ae submit boi-B-puscr-w2h-01` failed while creating its pinned worktree: "Disk quota exceeded". `df -h $HOME`: 100G used, 235M free. Only `w2h-00` got a job (11509146); 01–03 got no ledger row.
- **Cause.** `ae submit` creates one worktree per (expid, sha) under `ae/code/`, ≈450 MB each (the repository includes the study snapshots). There were 220 of them. Today's moves of math shards to general added 9 new ones at 8 different SHAs, because each move followed a records commit.
- **Change.** `ae prune --yes` (removes worktrees of runs that are not live in Slurm and are harvested). It removed 191; 29 remain (all live or unharvested: 16 pending preempt math shards, 8 running general math shards, w2h-00, 4 Phase A export runs). `/home` after: 53G used, 48G free.
- **Verification.** 8 jobs still RUNNING; no "quota exceeded"/"No space left" in the 12 newest job logs; `w2h-00` worktree clean at 28fb9b0. `w2h-01..03` then submitted (11509229–31).
- **Rule.** Before a batch of submissions, check `df -h $HOME` on Babel. Run `ae prune --yes` when free space is below 10 GB. Same incident on 2026-12-07 (reviews file).

## 2026-12-14 ≈21:10Z — Slurm requeued a preempt job after it completed

- Symptom: `boi-B-mascr-00` (job 11504000, preempt) logged `AE JOB END status=0` and `all phases complete` at 20:15Z (summary.json written, 12,868 B). At 21:07Z `sacct` shows it PENDING (Priority), Start Unknown.
- Probable cause: a preemption arrived during job teardown; Slurm requeued the job although the script had ended with 0. The log holds no new preemption line, because the requeue came after the last write.
- Effect: none on data. On restart, the screen phase skips (done marker `shard000.done`) and the summary phase rebuilds the same summary. `ae harvest` waits until the job ends again.
- Rule: when a preempt job shows PENDING after a logged `AE JOB END status=0`, read its summary from the run directory for the tally, and let the requeue run. Do not cancel it: the ledger would then record CANCELLED for a completed run.

## 2026-12-15 ≈10:20Z — progress check misread resumed shards and EST times

- **Symptom.** Reviews at 07:07Z–09:07Z (15 Dec) reported g08 "no save for 5.6–7.6 h" and wrong ages for math 10, g19, g07, g20.
- **Cause.** (1) The ad hoc grep matched only `N/75|N/76 items`; a resumed shard prints `N/<todo>` (g08: `N/59`). (2) Babel logs print EST; I converted to UTC by hand.
- **Change.** `bin/screen-progress`: per RUNNING screen job, total = saved-before-resume + done-this-attempt, last save in UTC, hours since, all computed with `date` on Babel.
- **Verification.** g08 shows 32/75, last 09:22Z; matches its log lines `8/59` (01:37 EST) and `16/59` (04:22 EST) plus `done=16`.
- **Rule.** Use `bin/screen-progress` for every progress and stall figure. Do not convert log times by hand.

## 2026-12-16 — Rank correlation in the Muon collapse script broke ties arbitrarily
- Symptom: an independent recheck of the final report could not reproduce the rank correlations of Section 6.3.
- Cause: `reports/intermediate/build/muon_collapse.py` ranked with `argsort().argsort()`. Per-block shares take values
  k/32 and tie often, so tied values got arbitrary ranks.
- Change: corrected copy `reports/final/build/muon_collapse.py` (average ranks for ties; output in
  `reports/final/build/out/`). The Phase A report and its build stay unchanged, as that report is preserved.
- Verification: Muon level correlations 0.37–0.93 (was 0.37–0.92), Adam/SOAP math-only −0.79 to −0.36 (was −0.75 to
  −0.18); signs and conclusions unchanged; matches the reviewer's independent computation.
- Rule: use average ranks (or scipy.stats.spearmanr) for every rank correlation.
