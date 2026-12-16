# Round 1: decisions on the three reviews

Reviews: `claims-check.md` (claims against code and data), `cold-reader.md` (comprehension without repository
context), `editor.md` (prose and figures). Each decision below says what the rewrite must do. "Verified" means the
lead author recomputed it independently on 15–16 December 2026.

## Accepted: correctness and claims

1. **Stall rule against noise (claims 1; verified).** Applied to the original and the repeat, the rule flags stalls
   under all three threshold pairs (2/5: blocks 5, 10, 12, 13; 1/3: blocks 5, 10, 12, 15; 3/7: blocks 11, 12), with
   depth 8.2. The largest 8-round gap between the two copies is 8.2 points; use 8.2, not 7.7, as the noise figure for
   stall depths. State that a stall flag alone is not evidence of a slowdown. Adam seed 0 (7.0) and SOAP (7.2) are
   below the noise figure; Adam seed 1 (10.2) and the Muon separate-state stalls (8.8, 8.4) are 1.0–1.25 times it.
   Drop the reading "the stricter rule flags seed 1 only" as evidence.
2. **Noise labels (claims 2, cold reader 3.2).** Keep the pre-declared rule (beyond noise = larger than the gap), but
   give the ratio to the gap next to every single-seed effect (e.g. "−5.08, 1.05 times the noise gap"). Below about
   1.5 times, say "at the noise level" rather than "beyond noise". Do not sort results by differences of a few
   hundredths of a point.
3. **Reference copy (cold reader 3.1; verified).** The reference for Adam seed 0 is the original math-only run, not the
   repeat. State this. Give the sensitivity: against the repeat, the Adam seed-0 effect of puzzles on math training
   success is −7.88 points over rounds 1–128 (−3.03 − 4.85), and the held-out math difference at round 128 is +4.4
   (16.0 − 11.6), at the noise level (4.3). The repeat's held-out puzzle pass@1 at round 128 is 1.5%.
4. **Muon (claims 3; verified).** Muon's AdamW part (embedding/output layer and 1-D weights, 18% of weights) uses the
   same learning rate, 1.2e-5, six times the Adam reference rate; no separate fallback rate was set. Disclose it in
   Methods and in Muon limitations as a possible contributor. Reword "explains", "dominates", "reflects" to "fits" or
   "is consistent with". Put "the Muon learning rate may be near the edge of stability" into the Summary.
5. **Separate-state step size (claims 4, cold reader 3.8; verified).** Each task gets a full update and the two are
   added, so the total update is larger. Mean update size per step, rounds 1–48, shared vs separate: Adam 0.018 vs
   0.026; SOAP 0.027–0.029 vs 0.039–0.041; Muon 0.079 vs 0.104–0.106. Name this as a third confound next to state and
   clip, in Methods and Limitations.
6. **Restart history (claims 5; verified).** 11 of the 19 runs resumed at least once from a full fp32 checkpoint with
   its optimizer state (time limits, preemption and one storage failure); three runs also have earlier attempts that
   restarted from round 1. A round that ran twice counts once, from its last run. Code revisions differed between
   attempts only in checkpoint and storage code, according to the study records.
7. **Held-out puzzle claim in Section 3 (claims 6; verified).** Restrict "12 points or more at round 64 and later" to
   shared-state runs and Adam/SOAP separate-state runs. Muon separate-state minus math-only is 4.6–10.3 points.
8. **Gradient cosines (claims 7, cold reader 3.10).** Describe them as a weak positive mean alignment, positive in 11
   of 12 mixed runs (shared-state means: Adam 0.0045, SOAP 0.0011, Muon 0.0112), with 36–48% of steps negative; no
   average conflict. For Muon, the after-transform cosine covers only the 18% AdamW weights. Fix the SOAP range (seed 1
   is −0.00012). Carry the caveat into the Summary: a near-zero whole-model cosine is a weak test, and no math–math
   baseline cosine was measured. Drop "near-zero cosines are expected even for related tasks".
9. **Clip binding (claims 8).** Add that the repeat binds on 27.1% of updates against 7.8% for its original.
10. **Muon update-size scope (claims 9).** "0.71–0.98" refers to Adam and SOAP math-only runs.
11. **Small numeric fixes (claims 10).** Apply all: SOAP shared-state round time 1.8–2.3 times; math screening
    truncation 4.6%; GPU-hours 25.7 and 23.0; panel puzzle wording; SOAP seed 1 ahead from rounds 33–48; Muon seed 1
    signal (informative groups 45% → 26%; updates with no math gradient 31% → 55%) so "lose most" applies to seed 0;
    "most math answers truncated" only for seed 0 or late rounds; the 1/3 rule wording; relative update is a ratio of
    block sums; Muon seed 1 update ratio also falls (0.83–0.86 after round 104).
12. **Separate states and puzzles (claims 12, cold reader 3.9).** Lower puzzle success with separate states in all six
    pairs, on training puzzles (rounds 113–128) and held-out puzzles (round 128), is a consistent pattern. State it as
    a finding, with the caveat that training puzzle success is noisy and the step-size confound (item 5) applies.
13. **√s as a lower bound (claims 12).** The measured Adam math update is above √s in all 32 blocks. Name one untested
    candidate reason: s is a ratio of whole-model sums, while Adam shrinks each weight separately.
14. **Wording (cold reader 3.6, 3.7, 3.12).** "Restore the size of the math update" is fine; do not say separate states
    fail to "restore" math learning, as no loss was shown for Adam/SOAP. Replace "a few points at most" with: average
    gaps are a few points; 8-round gaps reach about 10 points, comparable to the 8.2-point noise. Frame missing
    learning signal as a competing explanation for a slowdown, not a source of interference.
15. **Missing controls (cold reader 3.14, 3.10).** Add to incomplete work: math-only Adam at a lower learning rate
    (about 0.4 times) to test whether a smaller math update slows learning; a math–math baseline cosine.
16. **Definitions (cold reader 2, 6.4).** Define once in Methods: "size" = L2 norm over all trainable weights; the math
    part of the update (Adam: math first moment divided by the shared denominator); s = sum of per-weight decayed
    means of squared clipped math gradients over the same for both tasks (β2 = 0.999, same clock, so bias correction
    cancels); training success is measured on the round's own 8 items × 16 answers, before the round's updates;
    "no math gradient" = both math groups of the update are all-right or all-wrong; drift metric and learning-rate grid
    (from DECISIONS/PROJECT); the advantage uses the population standard deviation; each answer's loss is a mean over
    its tokens, and the task loss is the sum over 32 answers divided by 32.
17. **Horizons (cold reader 3.4).** Drop rounds 1–96 everywhere (it refers to an earlier report). Keep rounds 1–64 as
    the pre-registered window and say the headline uses the full run (1–128) because all runs completed; say whether
    1–64 agrees in direction (check the tables).
18. **Figure captions (claims 11, cold reader 4, editor 4).** Figures are not regenerated: define figure labels in
    captions ("HR" = shared-state, "HRsep" = separate-state, "interference" = effect of puzzles, "intervention" =
    effect of separate states, "residual" = remaining effect, "all shared rounds" = rounds 1–128). Figure 3: say the
    Muon middle row covers only the 18% AdamW weights. Add the new noise figure (`figures/noise_repeat.png`, built by
    `reports/final/build/noise_figure.py`) to Section 3.
19. **Administrative detail (cold reader 5).** Remove "the owner", "on the owner's instruction", "the compute cluster
    went offline". Say Phase B stopped during screening, when access to the compute cluster ended. Say Phases C–D and
    SGD were removed from scope.
20. **Terminology (editor 1).** Apply the editor's single-term table.

## Accepted: length and structure

21. Target ≤ 9,000 words. Cut repetition between Summary, Sections 4–6, Section 7 and Conclusions: each finding is
    argued in full once. Section 7 compares and points back; Conclusions answer the questions in a few sentences each.
22. Cost: one short paragraph per optimizer, no per-optimizer cost tables; keep Appendix A.
23. Stalls: compress to a short paragraph per optimizer under the corrected noise figure.
24. Phase B: shorten; keep the eligible-item table (its only result) and define "bin" and "reserve pool".
25. Merge per-optimizer limitations into one Limitations section where they repeat; keep optimizer-specific caveats.
26. Apply the editor's sentence-level rewrites where they do not conflict with decisions above.

## Rejected

- **Restructure by research question instead of by optimizer (editor 5, cold reader 6.1).** The study's mandate
  requires one section per optimizer on learning, signal, alignment, movement, stalls and limitations, followed by a
  comparison of mechanisms. Keep that structure; remove repetition inside it.
- **Delete the stall analysis (cold reader 5).** Required by the mandate; compress it instead.
- **Drop the Phase B table (cold reader 5).** It is the only Phase B result; keep it compact.
- **Remove the build commands (cold reader 5).** The mandate requires a tested build command; keep them in the
  appendix.

## Correction after the rewrite

Item 6 miscounted. From the run-start records: 11 of 19 runs started more than once; 9 resumed from a checkpoint and
3 have earlier attempts that restarted from round 1 (one run is in both groups). The report uses this count.
