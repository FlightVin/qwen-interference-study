# PROJECT — study `Nov-21-2026-00-vineeth-modal-example-selftest`

Purpose: the mandate of this study, in operational form. The owner's text is in `project-instructions.md`
(received 2026-11-21). Where the two differ, that file wins. Short name: **s00**.

## 1. Objective
Show that the Modal harness can carry an autonomous study: that a run executes exactly the committed code, that
runs chain, that an interrupted run restarts without repeating finished work, that a GPU is usable, that the budget
guard refuses an expensive run, and that results and costs come home. Also check that the `grpo` image holds the
software versions of the previous phases. Spend less than 0.10 USD.

## 2. Operational definitions
| Term | Meaning |
|---|---|
| run | one submission of one recipe (`artifacts/exp/<expid>.sh` or `harness/selftest/<expid>.sh`) by `bin/mx submit` |
| pinned | the container's working directory is the `git archive` of the submitted commit, without `research/`, `previous-phases/` and `context/` |
| attempt | one execution of a run in one container; Modal starts a new attempt after an interruption |
| estimate | run time of the job script × list price of the requested resources (`mx cost`) |
| metered cost | what Modal's billing report shows for the app tag `study` (`mx cost --metered`) |

## 3. Hypotheses and competing explanations
- H1: the four self-tests meet their pass criteria (section 4). If one fails, the harness has a defect; the
  alternative, a Modal incident, would show as a failure that does not repeat.
- H2: a running job survives a redeploy of the app, and a cancelled job gets time to stop.
- H3: `mx submit` refuses a run whose worst case passes the budget.
- H4: the `grpo` image imports vllm 0.31.0, torch 2.13.0 and transformers 5.10.4 (the Babel versions).

## 4. Success criteria
- `results/mx-smoke/pin.json`: `"pinned": true`, and `sha` equals the ledger's commit.
- `results/mx-smoke-dep/chain.json`: `"ran_after_parent": true` and `"same_sha": true`.
- `results/mx-smoke-resume/resume.json`: `"attempt": 2`, `"resumed": true`, `"first_phase_ran_in_attempt": 1`.
- `results/mx-smoke-gpu/gpu.json`: one GPU, `"idle": true`.
- The budget refusal, the redeploy and the cancel behave as H2 and H3 state.
- `results/env-grpo-import/versions.json` shows the versions of H4.
- Metered cost below 0.10 USD.

## 5. Constraints
- Budget: $0.25 in `study.toml` (the guard); the owner's limit for the whole session is 0.10 USD.
- No GPU larger than a T4. No training, no sampling, no model download.
- Seeds and data splits: not applicable (no stochastic experiment).

## 6. How a run executes
- Images: `base` (Debian, Python 3.12) and `grpo` (`envs/images.py`).
- Entry point: the recipe's phases; no project code is called.
- Data on the `/data` Volume: `selftest/parent-done.txt`, `selftest/parent-sha.txt` (written by `mx-smoke`).

## 7. What a finished experiment must emit
One small JSON file per self-test, as named in section 4; `pip-freeze.txt` for the image canary.

## 8. Required deliverables
- `reports/report.md`: the result, with a run table.
- `reports/handover.md`: what the next study must still verify.

## Writing standard
The owner's full text is in `harness/agent.md`, "Writing standard". It applies to every record.

## Amendments
None.
