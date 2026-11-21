# Handover — study `Nov-21-2026-00-vineeth-modal-example-selftest`

Purpose: tell the next person or agent what is ready, what is not yet verified, and what to do first.

## 1. What is ready

| What | Where |
|---|---|
| Harness and manual | `bin/mx`, `harness/agent.md`, `harness/modal/CARD.md`, `harness/docs/ARCHITECTURE.md` |
| Modal objects | Volumes `qis-mx`, `qis-data`, `qis-hf` (kept). App `qis-nov21-00` (stopped at freeze) |
| Images | `base`, `grpo` in `envs/images.py`; package list `envs/grpo/pip-freeze.txt` |
| Self-tests | `harness/selftest/mx-smoke*.sh`; pass criteria in `harness/agent.md`, "First session" |
| This study's records | `research/Nov-21-2026-00-vineeth-modal-example-selftest/` |

## 2. What the next study must verify first, in this order

1. **Its own self-tests.** `bin/mx setup`, then the four `mx-smoke*` runs (about one cent).
2. **Code and data.** No training code is in this repository yet. Port it from
   `previous-phases/qwen-interference-study-phase-2` (`ri/`, `scripts/train_grpo.py`) into `src/`, with its CPU
   test (`scripts/test_grpo_cpu.py`, fake sampler). The datasets of that phase are on Babel, not in git: copy
   `data/final/*.json` to `/data` with `modal volume put qis-data ...` and record their SHA-256.
3. **GPU canary of the `grpo` image** (an L40S for about 10 minutes, about 0.5 USD): vLLM loads Qwen3-1.7B from
   `/hf`, samples, sleeps; the trainer takes one step; the weight-sync check of `train_grpo.py --smoke` passes;
   a checkpoint is written to `/data` and a second process resumes from it. Record seconds per round, peak GPU
   memory and the model download time in `harness/modal/CARD.md`.
4. **Checkpoint size and time on a Volume.** A phase-2 checkpoint is 20–24 GB. Measure the write time, and decide
   the checkpoint interval from it and from the preemptions you see.

## 3. Not tested here

- A preemption by Modal of a GPU container (the restart path is tested with a self-inflicted kill).
- A run longer than the 24 h attempt limit.
- Two runs that write to `/data` at the same time.
- A gate that waits for a parent for hours.

## 4. State at handover

All 12 submissions ended and are harvested (`artifacts/audits/2026-11-21.md`). The study is frozen. No container
runs. Storage in use is under 1 MB: code archives and logs on `qis-mx`, two marker files on `qis-data`.
