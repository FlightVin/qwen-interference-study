# Phase A grader audit (2026-12-07)

Evidence: jobs boi-A-grader-audit (11421698) and boi-A-grader-audit2 (11421739); outputs in
`results/boi-A-grader-audit{,2}/` (snapshot copies under `snapshots/latest/`).

## What was checked
1. All 44 zero-success puzzle items that selection flagged (lenient string match of an answer to gold): the first six
   matching answers of each, regraded with the production grader.
2. A seeded sample of 24 graded answers per family (12 graded correct, 12 graded wrong) over the 256 selected items:
   9 math families (Omni-MATH domains + AIME) and 4 puzzle tasks.
3. Every answer graded correct on the 128 selected math items (312 answers), read one by one where the answer text
   differs from gold (35 answers).
4. Every screened puzzle answer (78,560) that contains a LaTeX space `\ `.
5. The source of Reasoning Gym's `score_answer` for the four puzzle tasks.

## Findings
- Puzzle flags are true failures. spell_backward answers insert spaces (`t s i m o t o n e t`, `tsegi dn u`);
  Reasoning Gym's checker compares the lower-cased strings exactly. word_sorting flags change a word's case, which
  changes the required order. The lenient matcher ignores spaces and case, so it over-flags. Decision: clear all 44.
- Math: the sample is graded correctly in every family; equivalent forms are accepted (6.5 = 13/2, 90^\circ = 90,
  `\cos\angle AGF = -\frac{5}{13}`, `4294967296` = 2^{32}). One false positive in 312 successes: omni-1244 accepts
  `p_0 = \frac{1}{2^{2009}}` for gold `\sqrt{\frac{2^{2009}-1}{3 \cdot 2^{2008}-1}}` (about 0.82); it was that
  item's only success. Decision: exclude omni-1244 (quality rule: not reliably gradable).
- LaTeX space: 12 of 78,560 puzzle answers (0.015%) would be correct if `\ ` were read as a space; 2 selected items
  would move from k=5 to k=6. The grader stays frozen (it is also the training reward); recorded as a limitation.
- One math item has an empty domain label (family `math:[]`); grading is unaffected.

## Consequence
Selection is re-run (boi-A-select2) with the clear list (`phaseA-grader-clear.json`) and the exclusion list
(`phaseA-grader-exclude.json`). Selection v1 and the partial baseline and pilot outputs made from it are kept under
`$PROJ_DATA/phaseA/selected.v1-superseded/` and `$PROJ_DATA/phaseA/superseded-v1/`. Four jobs that had started on v1
(3 LR pilots, 1 math baseline shard) were cancelled and are re-run on v2, so every pilot and baseline uses one item set.
