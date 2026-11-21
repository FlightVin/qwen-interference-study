# STATE — study `Nov-21-2026-00-vineeth-modal-example-selftest` — FINAL (frozen 2026-11-21)

## Objective
Show that the Modal harness can carry an autonomous study, for under 0.10 USD (PROJECT.md §1).

## Established
- A run executes exactly the submitted commit, without `research/`, `previous-phases/`, `context/` (F1).
- `after=` holds a run until its parent has ended; data on `/data` passes from parent to child (F2).
- A killed container restarts as attempt 2 within about 30 s and skips finished phases; the runner counts both
  attempts (F3).
- A T4 is visible and idle within a minute of the submission (F4).
- The budget guard refused a 48.40 USD run against a 0.25 USD budget, before any Modal call (F5).
- A running job survived a forced redeploy; a cancel reaches the job as an interrupt with 20 s to stop (F6).
- The `grpo` image imports vllm 0.31.0, torch 2.13.0+cu130, transformers 5.10.4, math-verify 0.9.0,
  reasoning-gym 0.1.25 on Python 3.12.15; its package list is `envs/grpo/pip-freeze.txt` (F7).
- Cost: estimate 0.003 USD; Modal metered 0.018 USD at freeze (F8).

## Uncertain
- GPU sampling and training in the `grpo` image: not run (D2).
- A real preemption, a run past 24 h, a checkpoint of tens of GB: not tested (FAMILIES.md A).

## Decisions (and why)
D1–D4 in DECISIONS.md.

## Blockers
None.

## Next actions
None in this study. The next study starts with the GPU canary in `reports/handover.md`.
