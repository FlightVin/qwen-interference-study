# STATE — study Dec-06-2026-03 (2026-12-09 01:00Z)

Objective: does adding hard puzzles slow GRPO math learning, and which mechanism (direction, clipping,
optimizer state, sparse reward) explains it, across SGD/Adam/SOAP/Muon and four model/thinking phases.

Established:
- Harness works on Babel. Phase A data final (selection v2 after the grader audit). Precision policy verified by an
  independent code audit (audits/implementation-audit.md; 3 minor issues deferred to B–D).
- LR calibration (training-only pilots, fp32 probe drift; amendments 2–4 in DECISIONS): Adam 2e-6, SGD 2.5e-3,
  Muon 1.2e-5, SOAP 4e-6. SOAP runs at ~7× less probe drift than the reference (its 1.2e-5 failed the step gate).
- Mechanism notes from pilots: at equal LR, Muon and SOAP change the policy far less than Adam for similar weight
  motion; the bf16 per-token KL is a rounding floor (fp32 probe used instead); k3 max is single-token dominated.
- First primary run (Muon H s0): training math success 5.3% → 7.9% (rounds 1–16 vs 49–64; baseline expectation
  4.6%); held-out math fell 3.9% → 1.2% (r16 → r64; baseline 4.1%) and the unscreened math panel 13.3% → 6.1%.
  One seed; descriptive only; held-out results never drive decisions.

Uncertain / risks:
- Whether H vs H+R differences exceed GPU run-to-run noise (same-seed replicate and adam-HR attempt-1 vs retry
  will measure it).
- Babel NFS incident (8 Dec ≈16:57–17:50Z): 10 runs failed or hung. All 7 committed fp32 checkpoints passed CRC-32 and
  logged-weight-norm checks and are resumed from them; 4 runs without a usable checkpoint restart from round 0
  (DECISIONS 2026-12-08 23:30Z).
- Storage is the binding constraint: 62 GB free of 500 GB (00:43Z 9 Dec). Rolling checkpoints are 15–62 GB per run
  (SOAP largest) and ≈440 GB is held, ≈250 GB of it by 6 queued resumes. Three running runs have no checkpoint yet
  (guard skipped). The guard no longer deletes a committed checkpoint before writing (code 8561288); jobs started
  earlier still carry the old delete-first path.

Owner amendment 2 (2026-12-07 ~23:55Z): all 96 runs go to 128 rounds; the 10 completed 64-round runs restart from the
original weights (old results archived in superseded-64r, not analysed); running runs are extended only from full
fp32 checkpoints; no final weights kept. 64-round findings above are superseded descriptive context only.

Next actions (2026-12-09 01:00Z): 8 runs train; muon-H-s1 is in its round-128 eval (first run to finish). The 6
verified resumes (fixed code) start first as GPUs free, because they hold disk; 9 fresh starts (4 restarts, 4 HRsep,
the replicate) and the 2 SOAP HRsep runs stay held and are resubmitted on the fixed code when disk allows. Phase A
training ends ≈12 Dec 22Z (range 12 Dec evening – 14 Dec; ≈475 GPU-h left on 8 GPUs, forecast 01:45Z 9 Dec) → pairing audit, paired effects (rounds 1–128 and 1–64), stall/reach, sqrt test, replay
decomposition, carry analysis → reviewed Phase A report → B–D (forecast to the owner first).
