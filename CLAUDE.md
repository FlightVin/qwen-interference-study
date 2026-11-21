# Claude Code

Read and follow @harness/agent.md. It is the operating manual for every agent in this repository.

Start every session with its "Session bootstrap": run `bin/mx paths`, then read the STATE, CHECKLIST and
PROJECT of the study it names, and `harness/modal/CARD.md`.

Two rules come before everything else:

1. Research records live only under `research/<ID>/artifacts/` and `research/<ID>/reports/`. Never create
   a state, plan, findings or report file anywhere else in the repository.
2. Paid work runs only through `bin/mx submit`, inside the budget in `research/<ID>/artifacts/study.toml`.
