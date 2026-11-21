# IMPLEMENTATION-LOG — study `Nov-21-2026-00-vineeth-modal-example-selftest` — how the machinery behaves

- **2026-11-21 — `mx submit` refused a clean tree.** Symptom: "uncommitted code: `esearch/.../LEDGER.jsonl`".
  Cause: the git helper stripped the output of `git status --porcelain`, so the first line lost its leading status
  column and the path lost its first letter; the `research/` exemption then did not match. Change: strip only the
  trailing newline (`harness/mx/core.py`, `git`). Verification: new case in `test_dirty_and_tarball`. Rule: never
  strip column-formatted output.
- **2026-11-21 — `mx cost --metered` crashed.** Cause: `modal billing report --json` gives `tags` as a JSON string,
  not an object. Change: parse it (`remote.metered`). Verification: the command prints the study's cost.
- **2026-11-21 — a crashed attempt counted as 0 s.** Symptom: `mx-smoke-resume` showed 1 s used after an attempt
  that ran 25 s before its container died. Cause: the heartbeat ran every 30 s. Change: heartbeat every 10 s; the
  next attempt marks an unfinished one CRASHED and adds 10 s. Verification: the final round shows 34 s.
  Rule: the time budget counts crashed attempts with an error of at most 10 s each.
- **2026-11-21 — a cancel killed the container at once.** See D3. Change: `cancel()` without
  `terminate_containers`. Verification: second `t-sleep` run; its log ends with the job's SIGTERM line and
  `MX JOB END status=143`; the ledger shows 60 s used.
- **2026-11-21 — `--when-complete` fired on old runs.** Cause: it counted every COMPLETED row of an expid. Change:
  count the latest submission per expid (`cmd_watch`). Verification: `GROUP-COMPLETE selftest-final: 4 runs`.
  This change is laptop-side and was made after the final self-test round; it does not touch the runner.
- **2026-11-21 — `mx freeze` wrote a `study.toml` that `mx` could not read.** Symptom: every `mx` command failed
  with "Cannot overwrite a value" after the freeze. Cause: the `status` line carries a trailing comment, the
  pattern required the line to end at the quote, and the fallback appended a second `status` key. Change:
  `core.set_status` replaces the value in place and parses the result before it writes. Verification: new
  assertions in `test_new_and_resolve`; `MX_STUDY=nov21-00 bin/mx submit mx-smoke` is refused with "is frozen".
  Rule: parse a generated configuration file before you write it.
- **2026-11-21 — check of the final code.** After the last change, a second study created with `bin/mx new` in the
  scratch copy ran `mx setup`, `mx-smoke` and `mx-smoke-dep` at commit `aafe05c`: `pinned` true,
  `ran_after_parent` true. That study was a throwaway and is not in the repository; its app `qis-nov21-01` is
  stopped.
- **2026-11-21 — measurements.** CPU container: first log line 4–8 s after the submission. T4 run complete in
  under 60 s. `base` image build 8 s. `grpo` image build about 4.5 min (inside `mx submit`). Restart after a
  killed container: 32 s. All copied to `harness/modal/CARD.md`.
- **2026-11-21 — operational lesson.** The estimate of `mx cost` (0.003 USD) is one sixth of the metered cost
  (0.018 USD) for these very short runs: start-up time and the image build are billed but not estimated.
