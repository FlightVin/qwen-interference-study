# Review round 1 — comprehension read without the repository (draft 1, 9 Dec 21:05Z)

The reviewer read only report.md and its figures.

## 1. Understood
- **Question.** Does adding hard, unrelated puzzles to GRPO math training slow math learning in Qwen3-1.7B?
- **Design.**
  - Optimizers: Adam, SOAP and Muon. SGD was dropped.
  - Conditions: H, HR (one shared optimizer state) and HRsep (separate states), paired by seed.
  - Learning rates match policy drift.
- **Answer so far.**
  - Held-out math is not worse with puzzles.
  - Training-item math lags slightly for Adam and SOAP and gains about 4 points for Muon.
  - For Adam, the shared state shrinks the math update to about the square root of the math share of the second moment, at a small cost.
  - Muon does not learn math.

## 2. Confusions
- **Numbers not in the tables:** the Adam round-48 value of 6.93 and the round-32 values (5.57, 8.11, 6.25).
- **"Most intervals include zero."** All three SOAP seed-0 intervals exclude zero.
- **"−0.7 to −3.5 for Adam and SOAP."** SOAP seed 1 is +0.05.
- **"24% to 52%" held-out puzzle.** Muon HR reaches 23.14 and SOAP HRsep seed 1 reaches 19.14.
- **Adam seed mean −1.49 at R=36.** It lies outside the seed values shown, because seed 0 at R=36 is not shown. The seed-mean interval method is not stated.
- **Windows conflict:** "primary window 1–128" (§10), "pre-registered windows 1–64 and 1–96" (§3) and "common horizon 96" (§1).
- **Terms never defined:** stall rule, sensitivity thresholds, the 20% puzzle threshold, replay decomposition.
- **Math share of the second moment.** The report does not say how the shared update is attributed to each task.
- **Block size is inconsistent:** 8 rounds, 16 rounds, and "block 3 = rounds 17–24".
- **The panel's purpose is not explained:** why it is unscreened, and what its 13.28 baseline means.
- **Internal references:** "build table", "the owner", "older hard puzzles".
- **GRPO details are missing:** KL term, ratio clipping, advantage normalisation, and how the 4 updates split the batch.
- **"79.0% of shared-state steps"** does not say over which rounds.

## 3. Challenges
- **"Held-out math: no slowdown for any optimizer" is too strong.**
  - Muon HR is below H at r16 and r32.
  - Adam HR-s1 at r48 is 6.93, against 9.08 for H.
  - The held-out values have no intervals.
- **The square-root match is confounded with clipping.** Clipping binds on 79% of steps, and HRsep also changes clipping.
- **A near-zero cosine in about 1.7B dimensions is the default.** It does not rule out interference through gradient magnitude.
- **"The lead over Muon is understated" holds only at r128.** In mid-training, Muon truncates more (41–47%).
- **Muon may be in a degraded regime**, one grid point below the unstable rate.
- **The SOAP cost figure shows H ahead of HR at matched tokens.** This is not discussed.

## 4. Structure
- The split into optimization, generalization and cost works.
- A TODO is left in §4.1.
- No single table compares optimizers.
- Panel results appear only in prose.
- Figures that cover all optimizers sit inside per-optimizer sections.
- The mechanism figure has no reference in the text.
- The cutoff is stated twice.
- Definitions and GRPO settings are missing.

## 5. Figures
- **paired_effects:** labels overlap, the title is too long, and the legend has 6 markers.
- **cost_tokens_soap:** the caption is wrong. The figure shows success against cumulative tokens.
- **signal:** the dash-dot line is not explained.
- **norm_ratio:** "sum of norms" and the empty Muon panel are not explained.
- **mechanism:** dense, with a one-line caption; the Adam H clipping series ends at about r48.
- **heldout:** no uncertainty is shown.

## 6. Top 5 changes
1. Make the text match the tables. Soften the claims and add held-out intervals.
2. Address the confounds: clipping against the second moment, the cosine baseline, and compute-matched views.
3. Define every term in §2 and remove internal references.
4. Add a cross-optimizer summary table and a panel table, and fill the TODO.
5. Fix the figures and move the cross-optimizer figures to §7.
