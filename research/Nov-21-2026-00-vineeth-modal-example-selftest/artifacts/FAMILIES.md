# Experiment families — study `Nov-21-2026-00-vineeth-modal-example-selftest`

Each entry was written before its runs started.

## A — harness self-tests (2026-11-21)
- **Question.** Does a run execute the pinned commit, chain after a parent, restart after a crash without
  repeating finished phases, and see an idle GPU?
- **Competing explanations of a failure.** A defect in `harness/mx/` (repeats on a rerun) against a Modal incident
  (does not repeat).
- **Comparison and what is held fixed.** No comparison: each test has an absolute pass criterion (PROJECT.md §4).
  All four run at one commit.
- **Predictions.** `mx-smoke`: `pinned` true. `mx-smoke-dep`: starts only after `mx-smoke` ended. `mx-smoke-resume`:
  attempt 1 dies in phase `crash-once`; attempt 2 skips two phases and writes `resume.json`. `mx-smoke-gpu`: a T4
  with under 500 MiB in use.
- **Budget.** Four runs, under two minutes each, under 0.02 USD together.
- **Expansion / stopping.** Rerun all four after any change to `runner.py`, `app.py`, `preamble.sh` or `remote.py`.
  Stop and fix on the first failure.
- **Cannot establish.** Behaviour under a real preemption of a GPU container (the test kills the container itself);
  a run longer than the 24 h attempt limit; a checkpoint of tens of GB.

## B — control behaviour and the `grpo` image (2026-11-21)
- **Question.** Does the budget guard refuse an expensive run? Does a running job survive a redeploy? Does a
  cancel stop a job cleanly? Does the `grpo` image import the pinned stack?
- **Runs.** `t-budget` (must be refused before any Modal call), `t-sleep` (a 5-minute CPU loop: redeploy at
  about 45 s, cancel at about 60 s), `env-grpo-import` (CPU, imports and `pip freeze`).
- **Predictions.** `t-budget`: `mx submit` exits with status 2 and no ledger row. `t-sleep`: state RUNNING after
  the redeploy; state CANCELLED after the cancel, with the job's own SIGTERM line in the log.
  `env-grpo-import`: vllm 0.31.0, torch 2.13.0, transformers 5.10.4.
- **Budget.** Under 0.05 USD, most of it the image build.
- **Cannot establish.** That vLLM samples or that the trainer runs on a GPU: `cuda_available` is false on CPU.
