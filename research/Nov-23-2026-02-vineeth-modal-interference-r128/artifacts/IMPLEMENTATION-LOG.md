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
