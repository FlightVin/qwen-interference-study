# IMPLEMENTATION-LOG — study `Nov-23-2026-02-vineeth-modal-interference-r128` — how the machinery behaves; never results

<!-- Dated entries of two kinds:
     1. Harness or image changes: symptom, cause, change, commit, verification, the rule that follows.
     2. Operational lessons: Modal behaviour, costs measured, failures and recoveries. -->

## 2026-11-24 00:20 EST — study-02 code paths (commits 46319f4 … 0f84bd7)
- **Change.**
  - `train.py --resume-check`: at a resume, the schedule is compared with every recorded round's problem IDs, and
    the likelihood probes on the loaded weights are compared with the last record (pass if the relative difference
    is below 1e-3). It writes `resume_check_r<NNN>.json`. Before the probes it puts vLLM to sleep, as in every
    round.
  - `--save-weights-at`: bf16 weights at chosen rounds.
  - `--init-from` with `Trainer.load_from_shared`: the rescue start. It loads a shared-state checkpoint into a
    separate-state trainer, and both states receive the shared moments.
  - Arm `rescue`.
  - `data.py` and `arms.EVAL_N` add `hard_heldout_large` (8 attempts).
  - `heldout_eval.py` takes weights from `ckpt.pt` (`--ckpt-dir`) and writes to `--out-name`.
- **Verification.** `s02-tests` (sha 0f84bd7): 30 unit tests OK, including the rescue copy, its independence and
  `ckpt_weights`. Fake end to end:
  - resume at round 3: schedule matches, likelihood difference 0.0, pass;
  - rescue from a round-2 shared checkpoint: pass, rounds 1–4 recorded;
  - bf16 weights at round 3 and a `hard_heldout_large` evaluation written.
- **Failures on the way.** The arm-count test missed the new arm; the recipe did not export a variable; the large
  set had no attempt count. All three are fixed.
- **Rule.** Add every new evaluation set to `arms.EVAL_N`. A recipe variable that a phase uses must be exported.

## 2026-11-24 02:40 EST — grading hang in `s02-hx-screen` (commit dc095fd)
- **Fault.** The screening run stopped making progress at 23:57 EST, in stage B's second chunk. At 02:25 the GPU was
  at 0% and one grading worker had used 126 CPU minutes. `_strict_numeric_equal` calls `sympy.simplify`, which has
  no timeout; Math-Verify's own timeouts do not cover it. The pool waits for every answer, so the run hung.
  Cost: about 2.5 h of A100 time, about $8.5, lost.
- **Action.** Cancelled at 02:27. Stage A (181 problems) and the first 150 problems of stage B are saved and are
  not sampled again.
- **Change.** `grading._with_time_limit`: the exact numeric check gets 10 s (SIGALRM, main thread of the worker).
  When time runs out the check returns "cannot decide", so Math-Verify's verdict stands, as for any other answer
  the check cannot decide. Study 01 never hung, so no study-01 grade changes. Test `test_strict_check_time_limit`.
- **Rule.** Every external call in a grading worker needs a time limit. A run with an idle GPU and no new output for
  more than 30 min is a hang: check `nvidia-smi` and `ps` in the container (`modal container exec <id> -- ...`).

## 2026-11-24 09:15 EST — false FAILED states during a laptop internet outage (harness fix)
- **Fault.** Between 07:50 and 07:57 EST the laptop could not reach Modal. `mx status` (called by the waiting loop)
  got `ConnectionError: Could not connect to the Modal server` from `FunctionCall.get` and `remote.poll` mapped every
  unexpected exception to the terminal state FAILED. It wrote `final` rows for all eight active jobs (ledger seq
  17–24). The jobs kept running on Modal.
- **Change.** `remote.poll` returns `UNKNOWN` for connection errors; `cli._refresh` shows it and records nothing.
  Ledger: appended `reopen` events for seq 17–24 (history kept), which clear the false terminal state.
- **Checked after the fix.** All six `s02-x128-*` runs RUNNING, both `s02-hx128-*` WAITING.
- **Also seen.** `s02-x128-h-s2` and `s02-x128-h-s3` restarted once (attempt 2, 08:33–08:34 EST; no error in the
  log, so most likely preemption). Both resumed from round 96, and both resume checks at round 97 pass (schedule
  matches 96 recorded rounds, likelihood difference 0.0, optimizer step 384).
- **Rule.** A network error on the laptop says nothing about a run. Only an answer from Modal sets a terminal state.

## 2026-11-24 13:40 EST — job time limits and the resume after the last round (commits c759a46 … 55ab686)
- **Fault 1.** The step-2 jobs had a 3:30 limit, set from the canary's first rounds (about 115 s). Later rounds took
  140–200 s (longer answers), so five of six jobs hit the limit. `mx` stops a job at its limit and does not retry.
  u-s3 and h-s3 finished; u-s2 (r112), usep-s2 (r112), usep-s3 (r104) were continued from their checkpoints with
  limits of 1:45–2:15. h-s2 stopped 20 s after its round-128 checkpoint, before its round-128 routine evaluation.
- **Fault 2.** The job that finishes h-s2 crashed in the resume check: `sched[start - 1]` with start = 129 (no next
  round). Fix: `next_round` is None after the last round. `s02-tests` now resumes a fake run after its last round
  with its final evaluation missing: the check passes (start 5) and the evaluation runs (sha 55ab686).
- **Rule.** Set a job's time limit from the slowest recent rounds, with margin, not from the first rounds. Test the
  resume path at every boundary: first round, middle, after the last round.

## 2026-11-24 17:45 EST — `s02-hx128-s2` stopped by its 3:00 time limit
- Large-set evaluations at rounds 96 and 128 take 35–45 min per model (h-s2 r128 2,091 s; usep-s2 r96 2,714 s),
  against about 23–30 min per model at round 64 (`s02-hx64-*`: 3 models in 1:09–1:30). Six models do not fit in 3:00.
- Done before the stop: h, u, usep at round 96 and h at round 128. `heldout_eval.py` skips a model whose output
  exists, so a rerun evaluates only u and usep at round 128.
- Fix: `s02-hx128-s{2,3}` rerun with a 2:30 limit (two models left at most). `s02-hx-rescue` cancelled while it
  still waited (no GPU time used); resubmitted with round 128 only and a 2:30 limit (D10).

## 2026-11-24 18:30 EST — `s02-hx128-s3` stopped by its 3:00 limit; rerun for one model
- Done: h, u, usep at round 96; h and u at round 128. Left: usep at round 128 (usep-s3 at round 96 took 3,319 s).
- Rerun with a 1:30 limit (one model; fits the committed worst case under $185).

## 2026-11-24 21:00 EST — W&B export (`s02-wbx-01..04`) and check against rounds.jsonl
- 13 W&B runs exported to `artifacts/wandb/` (`reports/build/wandb_pull.py`). Every run has W&B round rows for
  all rounds 65–128.
- `round/hard/success` against `rounds.jsonl`: 522 rows compared, 515 equal. The 7 that differ are rounds that a
  run did after its last checkpoint before its time limit stopped it (u-s2 rounds 113–116, usep-s3 rounds 106,
  108, 109). The continuation redid those rounds from the checkpoint, and `rounds.jsonl` holds the redone rounds.
  So W&B holds two versions of those rounds, in two W&B runs; the analysis uses `rounds.jsonl`. Not a fault.

## 2026-11-24 23:05 EST — Volume checkpoints deleted after hash verification (owner §1)
- Laptop copy: `~/qis-checkpoints/s02/qis-data/<study>/{runs,wandb}`, 1,387 files and 18 W&B symlinks (270 GB),
  manifest `artifacts/backup/manifest-runs.jsonl`.
- `s02-runs-hashes` computed SHA-256 on the Volume after the last job: 1,387 / 1,387 files match the laptop copy,
  0 mismatches, 0 files on the Volume missing on the laptop.
- `ckpt64/` was a copy of study 01's round-64 checkpoints, already on the laptop (`~/qis-checkpoints/s01`) and
  verified 30 / 30 (`results/s02-ckpt64-hashes/compare.json`).
- Deleted: `qis-data:/<study>/runs` and `qis-data:/<study>/ckpt64`. Kept (small): `pools/`, `wandb/`.
