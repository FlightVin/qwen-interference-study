# DECISIONS — study `Nov-21-2026-00-vineeth-modal-example-selftest`

## Open
None.

## Decided
- **D1 (2026-11-21)** Run the self-tests from a scratch copy of the working tree, not from the repository.
  Why: `mx submit` needs a commit, and the owner had not asked for a commit to `main`. What it means: the commits
  in the ledger (`e404213` … `2a2ddf0`) exist only in that copy. The exact code of every run is still on record:
  `results/<expid>/job.sh` holds the job script, and Volume `qis-mx` holds `code/<sha>.tar.gz`.
- **D2 (2026-11-21)** No GPU test of sampling or training in this study. Why: ten minutes on an L40S cost about
  0.47 USD, above the owner's 0.10 USD limit for this session. It is the first canary of the next study
  (`reports/handover.md`).
- **D3 (2026-11-21)** `mx cancel` does not pass `terminate_containers=True`. Why: with it, Modal killed the
  container at once and the job lost its 20 s to stop (first `t-sleep` run, F6). Containers are single-use, so the
  container still exits after the cancelled input.
- **D4 (2026-11-21)** Rerun all four self-tests after the last change to the runner. Why: the manual requires it,
  and the first round ran before the heartbeat and cancel changes.
