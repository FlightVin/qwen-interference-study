# STATE — study `Nov-23-2026-02-vineeth-modal-interference-r128` — keep under ~60 lines; rewrite in place
Updated: 2026-11-24 20:25 EST

## Objective
Follow-up of study 01 (PROJECT.md): held-out gap on about 300 unseen problems (HX); training gap from round 64 to
128 (HG); whether a shared-state run recovers with separate states (HR).

Budget $185 (owner raised it from $140 for step 3, D9). Spent $167.68 (estimate, 20:05 EST). All runs ended.

## Results (all runs done)
- **F1:** large held-out set, 301 problems.
- **F2 (round 64), F3 (rounds 96, 128):** every held-out gap is **not detected** under D3. Round 64: both seeds
  positive. Rounds 96 and 128: the seeds disagree in sign; seed 2 is against the hypothesis (u above h and usep).
- **F4 (HG):** against HG for the slowdown: h − u shrinks from rounds 49–64 to 113–128 in both seeds (s2 +10.8 →
  −3.8; s3 +14.8 → +9.8). usep − u: s2 shrinks, s3 +1.9. u's hard step stays about 0.4–0.5 of h's.
- **F5 (rescue, D5):** R = 0.47 and 0.61 < 0.7 → **rule not applicable** in both seeds: copying the shared
  state into separate states did not restore the hard step within 64 rounds. Rounds 65–72: no transient.
  Interpretation (untested): the copied second moment keeps the companion's large divisor (β2 0.999).
- All exact-resume checks pass (65, 97, 105, 113, 129; rescue 65).

## Decisions (and why)
- D1–D4: held-out set, D3 rule, stop rule. D5: rescue rule. D6–D8: budget forecast and step-3 rule.
- D9: owner raised the budget to $185 for both rescue seeds. D10–D11: rescue large-set evaluation dropped to keep
  the reserve (D7 rule 2); it can be added (about $4.5, round 128) if the owner accepts a smaller reserve.

## Incidents
- Screening hang (SymPy, $8.5 lost); false FAILED rows during an internet outage; 3:30 and 3:00 limits too short
  for late rounds and large-set evaluations (continuations; IMPLEMENTATION-LOG). Spend rose from about $122
  projected to $168 mainly from these limits and slower evaluations (35–55 min per model).

## Next actions
1. CARD.md: measured concurrency (at least 6 A100s) and per-round cost.
2. W&B download; laptop backup of new checkpoints and round-96/128 weights, hash-verified; delete Volume
   checkpoints (`ckpt64/`, `runs/`).
3. Appendices A–D and `appx-` figures in study 01's report; intro paragraph; dated notes.
4. Audit; `mx cost --metered`; handover; `mx freeze`.
