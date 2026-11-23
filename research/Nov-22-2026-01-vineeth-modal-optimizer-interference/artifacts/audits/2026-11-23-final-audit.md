# Final audit — study s01 (2026-11-23)

Auditor: an independent agent with read-only access. It got the file layout but not the study's conclusions, and its
scratch work is outside the repository. Owner instruction §14 asked for an open-ended audit of completeness,
reproducibility, W&B logging and scientific validity. This file records what it found, what was verified, and how
each finding was resolved. Labels:
- **verified**: recomputed from the raw files;
- **claimed**: stated by the study, not recomputed;
- **unknown**: not checkable from the records.

## 1. Inventory — verified
- **Harvested runs:**
  - All 40 planned training records exist: h/u/usep seeds 2–6, nine -x64 continuations, hyoked s2/s3, hyoked2, uh,
    uhsep, peasy, phard, ub2, hb2, hevent, hlr05, hlr2, unoclip, ualt.
  - Each has run.json, job.sh, mx-run.json and tail.log.
- **Rounds:** every rounds.jsonl holds rounds 1..L exactly once (L = 48, 64 or 12).
- **Continuations:** rounds 1–48 of each -x64 record are byte-identical to the 48-round record, for all 9 pairs.
- **Evaluations:** evaluation files exist at every planned round with the planned sets.
- **Update split:** `U_hard` equals the sum of step `norm_hard` everywhere (0 mismatches).
- **Held-out re-evaluation:**
  - s01-hx-s4 and s01-hx-s5 timed out before their usep model, as expected; s01-hx-tail completes them.
  - The hard-puzzle re-evaluation is in s01-hx-hpz.

## 2. Reproducibility — verified
- **Build scripts:** analysis, competing, figures, seed4, heldout and law ran without error on a copy, and old_runs
  ran too (its input exists locally).
- **Outputs:**
  - All 8 tables were byte-identical and all 21 figures pixel-identical to the committed ones.
  - Some scripts changed after the audit (sections 6–7 below); they were rerun and their outputs committed.
- **Tests:** 26 unit tests pass (s01-tests).

## 3. Numbers in the report — 31 recomputed, 25 verified at audit time
- **Verified:** among them the core success numbers, recoveries, means over five seeds, hyoked gaps, the dose runs,
  MATH-500, hevent distance, H7 ratios, uh gaps, N, usep truncation, total step, the in-run held-out means, the
  law counts and ranges, the step-1 values, arrival rates, tokens, Related success, and the F31 spike.
- **Mismatches, now fixed:**
  - |cos| median: 0.014–0.020 over seeds 2–6.
  - Hard-norm median: 0.44–0.49.
  - Related R ranges.
  - Hard answer lengths of h: 2.0–4.7k.
  - The likelihood range: −0.04 to −0.18.
- These numbers are now computed in `reports/build/diagnostics.py` (D10).

## 4. W&B — verified
- **Coverage:** all 40 training runs have a local copy in `artifacts/wandb/`; there is also a 1-round W&B run from
  hlr2's failed first attempt.
- **Histories:** W&B round histories match rounds.jsonl exactly for hard success, U_hard, puzzle success and
  held-out pass@1 in every run.
- **Config:** matches run.json (commit, seed, model revision, dataset and pool hashes, packages, GPU).
- **Gap found:** nothing of the analysis layer was in W&B: no base evaluation, no held-out re-evaluations, no tables,
  figures or report.
- **Resolution:** upload job s01-wbup-01 (`src/scripts/wb_analysis.py`) does three things:
  - creates an `s01-analysis` run with every table and figure;
  - creates an `s01-report` artifact with the report, records, recipes and evaluation files;
  - updates the training runs' summaries with the final-weights re-evaluation and the law statistics.
- **Offline copies:**
  - all 168 W&B metric charts are redrawn in `reports/figures/wandb/`;
  - the uploaded tables are kept in `reports/tables/wandb_upload_tables.json`.

## 5. Provenance — verified, with two gaps (unknown → recorded)
- **Recorded per run:** every run.json records model revision 70d244cc…, 4 dataset and 5 pool SHA-256 hashes, seed,
  commit, GPU and package versions. pip freeze is in `envs/grpo_wb/pip-freeze.txt`.
- **Gaps:**
  - `recipe_sha` is null in run.json; mx-run.json has `expsha` instead.
  - run.json reports reasoning_gym 0.1.19 (a stale `__version__`) and math_verify null, while the frozen versions are
    0.1.25 and 0.9.0. The pip freeze is authoritative.
- **Commits:** commits differ between a run and its continuation and across arms, but the `src/` changes between
  them touch only restart logic and arm definitions; the trainer math is unchanged (claimed by the study, consistent
  with the audit's diff).
- **Unrecorded deviation:** two A100-80GB variants (PCIe and SXM4) inside comparisons. Now recorded as DECISIONS
  D31, with evidence that the variant did not change the computation: bit-identical round-1 samples across variants
  in 10 of 10 pairs.

## 6. Errors found and their resolution (all now fixed in report and scripts; FINDINGS F32)
- **A1. H3 verdict inconsistent with its own rule.**
  - The validity check fails in seeds 2 and 3; the report ignored it, while the same kind of check made H2 seed 2
    "invalid".
  - Resolution: `analysis.py` applies the full rule; **H3 is undecided** on both windows. The success component is
    met on 33–48 in 2 of 3 seeds.
- **A2. H3's puzzle condition omitted.** usep's easy-puzzle training success is 8.2 and 7.0 points below peasy in
  seeds 2 and 3, against a limit of 5. Now reported.
- **A3. "Within 2× of √share in every block" was false.** The u seeds 4 and 6 block-1 misses are now stated, along
  with the follow-up H1 results for seeds 5–6.
- **A4. "Held-out within ±0.04 of base in every run" was false.** Replaced.
- **A5. Scope note out of date.**
  - The scope note is rewritten from the 64-attempt re-evaluation.
  - `heldout.py` now uses every seed that has both arms of a comparison, and adds a seed-then-problem bootstrap
    beside the pre-set problem bootstrap.
  - The seed-4 account is labelled exploratory: one event explains 16 of the 51-answer gap.
- **A6. Probe-likelihood "direct effect" argument invalid.** The probe likelihood falls when hard math is learned.
  The section is rewritten to rest on H2 and F30.
- **A7. Untraceable or mismatched numbers.** Recomputed (section 3 above).
- **A8. Unrecorded GPU-variant mix.** D31.

## 7. Gaps filled with cheap analyses (`reports/tables/diagnostics.md`, exploratory)
- **D1.** Success among non-truncated attempts (the 8,192-token cap penalises the arms that learn).
- **D2.** Hard step per real-gradient step:
  - stalls at 0.21–0.50 of hard-alone;
  - none at 0.95 (hevent);
  - no gain at 2.09.
- **D3.** Step-exclusion sensitivity of the law; every shared-state block is within 2× at k = 4.
- **D4.** ub2 against the β2-weighted share.
- **D5.** Differenced R–S correlations (part of the within-run correlation is a time trend).
- **D6.** Robustness of recovery to removing the spike problem or the top-3 problems.
- **D7.** Sampling noise at identical weights (round 1), and the GPU-variant check.
- **D8.** Layer distribution of the squared gradients:
  - about half of each task's sits in layer 2;
  - the hard share is highest in the embedding and the last layer.
- **D9.** Cosines against the chance scale: near-perpendicular, not unrelated.
- **D10.** Every report number the audit could not trace.

## 8. Not done, and why
- **Hierarchical bootstrap of training success over seeds and problems.** Done for held-out (heldout.py). For
  training success the within-seed problem bootstraps are quoted from the audit (section 5 of the report). A full
  hierarchical analysis of training success was not scripted: with 3–5 seeds it adds little beyond the per-seed
  reporting the mandate requires.
- **Counterfactual replay of usep seed 4 without the round-29 spike.** It needs a round-28 checkpoint, which was not
  kept (F31).
