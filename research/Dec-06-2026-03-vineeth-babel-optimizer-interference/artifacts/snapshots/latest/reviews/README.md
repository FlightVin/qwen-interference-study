Hourly review prompt (recreate with CronCreate after a restart):
HOURLY REVIEW for study Dec-06-2026-03-vineeth-babel-optimizer-interference. Reread artifacts/OWNER-INSTRUCTIONS.md
section 3 "Hourly reviews", state/STATE.md and CHECKLIST.md; run ./ae-run ae status; reconcile the run matrix
with Slurm and artifacts; check storage, mining deficits, paired metrics, numerical health; append a timestamped
record to reviews/YYYY-MM-DD.md; act; re-arm ae-watch; update CHECKLIST; bin/snapshot; commit and push.
Limitation: the scheduler lives in the Claude session and fires only when the session is idle; a busy session
delays a review, and a closed session misses it. Missed reviews are logged here.
