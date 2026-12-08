# STATE — study Dec-06-2026-03 (2026-12-07 09:45Z)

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
- One NFS write error (adam-HR-s0 r32 checkpoint); retry queued from r16. A second failure → exclude node.
- Storage 237 GB free (12:51Z, after the owner-confirmed pdc-study deletion; 10:42Z: 282 GB in 10 rolling checkpoints); completed runs remove theirs; seed-1 peak fits; guard in place.

Owner amendment 2 (2026-12-07 ~23:55Z): all 96 runs go to 128 rounds; the 10 completed 64-round runs restart from the
original weights (old results archived in superseded-64r, not analysed); running runs are extended only from full
fp32 checkpoints; no final weights kept. 64-round findings above are superseded descriptive context only.

Next actions (2026-12-08 00:20Z): 3 runs extended from r48 (Muon H s1, SGD H+R s1, SOAP H s1); 5 running runs are
cancelled at their next checkpoint and resumed on the 128-round code; 17 fresh restarts held and released as slots
free. Phase A training ends ~11 Dec (8 general GPUs, ~560 GPU-hours) → pairing audit, paired effects (rounds 1–128
and 1–64), stall/reach, sqrt test, replay decomposition, carry analysis → reviewed Phase A report → B–D (forecast to
the owner first).
