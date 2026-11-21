# The Modal harness passes its self-tests — report of study `Nov-21-2026-00-vineeth-modal-example-selftest`

Purpose: state what the self-test study showed, with the evidence for each claim. Written 2026-11-21.

## Result

The harness (`bin/mx`) runs pinned, chained, restartable and budget-guarded experiments on Modal. All four
self-tests passed in two rounds. Three control behaviours (budget refusal, redeploy during a run, cancel) work as
designed, one of them after a fix. The `grpo` image installs and imports the software versions of the previous
phases. The study cost 0.018 USD.

Not shown: GPU sampling and training with the `grpo` image, a preemption by Modal, a run longer than 24 hours, and
a large checkpoint. `handover.md` lists the checks that the next study must make first.

## Evidence

| Claim | Evidence | File |
|---|---|---|
| A run executes exactly the submitted commit | `pinned` true; commit in the container equals the ledger's; no `research/` in the tree | `artifacts/results/mx-smoke/pin.json` |
| `after=` holds a run until its parent has ended | `ran_after_parent` true; child started 17 s after the parent's marker | `artifacts/results/mx-smoke-dep/chain.json` |
| A killed container restarts and skips finished phases | attempt 2 skipped two phases 32 s after the kill; attempts counted | `artifacts/results/mx-smoke-resume/` |
| A GPU is visible and idle | Tesla T4, 4 MiB of 15,360 MiB in use | `artifacts/results/mx-smoke-gpu/gpu.json` |
| The budget guard refuses an expensive run | 48.40 USD refused against 0.25 USD; no ledger row | `artifacts/FINDINGS.md` F5 |
| A run survives a redeploy; a cancel stops it with notice | RUNNING after `mx deploy --force`; the job logged its own SIGTERM | `artifacts/results/t-sleep/tail.log` |
| The `grpo` image holds the Babel versions | vllm 0.31.0, torch 2.13.0+cu130, transformers 5.10.4 | `artifacts/results/env-grpo-import/versions.json` |

The audit `artifacts/audits/2026-11-21.md` recomputes these from the harvested files: 9 of 9 checks verified. It
also holds the run table with every call ID.

## Defects found by the study

Six defects were found and fixed; `artifacts/IMPLEMENTATION-LOG.md` gives cause and verification for each. The
one that mattered most: `mx submit` refused a clean tree as soon as a tracked record under `research/` was
modified, because one character of `git status` output was stripped. Every real study would have hit it on its
second submission.

## Cost

| Measure | USD |
|---|---|
| Estimate: used seconds × list price, 12 submissions | 0.0031 |
| Modal metered cost for this study's app tag | 0.0184 |

For very short runs the estimate is far below the metered cost, because container start-up and the image build
are billed but not estimated. For a run of hours the two should agree closely; the first long run must confirm
this.

## Limits

- Every commit in the ledger exists only in a scratch copy of the working tree (`artifacts/DECISIONS.md` D1).
- The restart test kills its own container. A real preemption was not observed.
- Budget refusal, redeploy and cancel rest on one trial each.
