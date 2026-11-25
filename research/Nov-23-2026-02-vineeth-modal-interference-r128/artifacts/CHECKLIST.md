# CHECKLIST — study `Nov-23-2026-02-vineeth-modal-interference-r128` — the live execution plan

Marks: [x] done  [~] active  [!] blocked  [ ] pending.

## 0. Owner instructions (NON-NEGOTIABLE; project-instructions.md §1)
- [x] Profile `new`; no paid work on the old workspace (checked at 22:59 EST)
- [x] Budget $140, raised by the owner to $185 (D9); final $171.35 (reserve $13.3, accepted by the owner, D12)
- [x] Every decision rule in DECISIONS before the run it judges (D3–D5 written before any judged run; audit)
- [x] Commit and push after every change; never print or store the W&B key
- [x] Protocol identical to study 01 (A100-80GB, fp32 state, same hyperparameters, per-round and W&B logging)
- [x] Delete checkpoints from the Volume after the runs end and the laptop copies are hash-verified
- [x] Report as Appendices A–D of study 01's report.md; body unchanged except one intro paragraph and dated notes (diff: 0 lines removed)

## 1. Setup
- [x] `mx setup`; `mx doctor` clean
- [x] Self-tests pass: pin, chain, resume (attempt 2), GPU idle
- [x] `s01-verify-data` n_bad 0 (5,358 files); `s01-verify-wandb` accepted (entity RL-experiments)
- [x] Phase-2 data → `/phase2-main-study`; pools → `/<study>/pools`
- [x] Six round-64 run folders → `/<study>/ckpt64/` (upload done 02:22 EST)
- [x] SHA-256 of each `ckpt.pt` on the Volume equals `~/qis-checkpoints/s01/manifest-ckpt.jsonl` (30 of 30 files match; `results/s02-ckpt64-hashes/compare.json`)
- [x] CARD.md: account line, prices, measured concurrent-GPU limit (2026-11-24)

## 2. Step 1 — larger held-out set (F-HX)
- [x] Eligibility, band and screening rules (D1, D2); held-out rule and stop rule (D3, D4)
- [x] `s02-hx-screen`: hung on a grading call (cancelled 02:27, fix dc095fd), resubmitted; 301 problems (F1); screening P1 + P2, then selection; record n, SHA-256, groups in FINDINGS
- [x] Reading check (F1): hand-read about 20 graded base answers of new problems (grader faults)
- [x] `heldout_eval.py`: load weights from `ckpt.pt` (no bf16 file was kept); add the large set; CPU test
- [x] `s02-hx64-s2`, `s02-hx64-s3`, base: evaluate on the large set (8 attempts)
- [x] Analysis under D3 (F2: both not detected; D4: continue); fresh base pass@1 of the old 32 against the new problems; STATE decision point (D4)

## 3. Step 2 — extension to round 128 (F-X128)
- [x] Run folders: copy `ckpt64/<run>` → `runs/<run>` on the Volume
- [x] `train.py`: resume check (F-X128) and bf16 weights saved at rounds 96 and 128; CPU test
- [x] Canary: one run's first resumed round passes the check; cost per round measured (D7)
- [x] Six runs to round 128; routine evaluations as study 01 (all resume checks pass)
- [x] Large-set evaluations at rounds 96 and 128; D3 verdicts (F3); training gap by block (HG, F4)

## 4. Step 3 — rescue (F-RESCUE)
- [x] Rescue rule D5 (written)
- [x] `train.py --init-from` a shared checkpoint into separate states (both copies); CPU test of the copy
- [x] Two rescue runs to round 128; rounds 65–72 reported on their own (F5)
- [x] D5 verdicts per seed (F5: not applicable, R < 0.7); round-128 large-set evaluation dropped (D11)

## Reporting and closure
- [x] W&B download to the laptop (13 W&B runs, `artifacts/wandb/`; checked against rounds.jsonl, IMPLEMENTATION-LOG)
- [x] Laptop backup of the new checkpoints, hash-verified (1,387 / 1,387); Volume checkpoints deleted (2026-11-24 23:05 EST)
- [x] Appendices A–D and figures (`appx-`, 8 figures); intro pointer; dated notes in Sections 6, 7, 10 (D13: "Follow-up Appendix A–D")
- [x] Audit; `mx harvest`; `mx cost --metered` ($171.70); handover; `mx freeze`
