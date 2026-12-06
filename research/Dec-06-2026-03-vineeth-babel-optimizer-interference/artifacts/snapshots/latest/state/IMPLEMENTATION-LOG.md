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
