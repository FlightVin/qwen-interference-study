# Restart instructions (study Dec-06-2026-03)

1. `cd research/Dec-06-2026-03-vineeth-babel-optimizer-interference`. If `slurm-agentic-engineering/` is missing,
   `git clone https://github.com/FlightVin/slurm-agentic-engineering.git slurm-agentic-engineering` and check out
   the harness commit in `state/IMPLEMENTATION-LOG.md` (or `snapshots/latest/state/`).
2. If `artifacts/config.sh` or `artifacts/state/` is missing, restore them from `artifacts/snapshots/latest/`
   (config: copy `config.sh` values from `state/IMPLEMENTATION-LOG.md`).
3. Read `OWNER-INSTRUCTIONS.md`, `CONTEXT-MEMO.md`, `state/STATE.md`, `state/CHECKLIST.md`, `cluster/CARD.md`, `PROJECT.md`.
4. Run `./ae-run ae status`. Slurm is the truth for job state.
5. Re-arm the watcher as a background task: `./ae-run ae-watch --suppress-done ae-smoke`.
   Then re-create the hourly review: cron jobs are session-only and vanish after laptop sleep or a session restart. Check with `CronList`; if empty, `CronCreate` `38 * * * *` with the HOURLY REVIEW prompt (text: any review record or the 13 Dec 21:08Z event entry in `artifacts/reviews/2026-12-11.md`).
6. Recreate the hourly review (session-bound scheduler): CronCreate `13 * * * *` with the review prompt in
   `reviews/README.md`. Log any missed reviews in `reviews/`.
7. If `ae status` or `squeue` hangs while `ssh -O check babel` says the master is running, test a fresh
   connection (`ssh -o ControlPath=none babel true`). If that is fast, the shared master is stuck on a bad login
   node: run `ssh -O exit babel` and retry (seen 13 Dec 2026, 03:38–07:44Z).
