## Independent review of `reports/final/report.md`

**Method.** I wrote my own loaders and calculations in `/private/tmp/claude-501/-Users-vineethbhat-Desktop-Courses-deep-rl-project-qwen-interference-study/bfb61abf-a4f1-436e-993e-f0ca74df0d32/scratchpad/review_claims/` (`load.py`, `a_b.py`, `c.py`, `c2.py`, `d.py`, `e.py`, `f.py`, `g.py`, `pb.py`). None of them imports the project's analysis code.

**De-duplication.** I applied the rule in `data.py`: keep the last record per round, keep the contiguous prefix 1..n, and use the `validity.json` cap. That cap only cuts `A-sgd-HR-s1` to round 80. In export9, no Phase A run has a duplicated round, step `t` or eval round. I reproduced the rule fully; there was nothing I could not reproduce. Round 1 math outcomes are identical across all paired runs of a seed, including the repeat, and the math item order matches in every round of every pair.

### Findings, most serious first

**1. The stall rule flags stalls in the pure-noise pair, and stall depths are judged against the wrong noise figure.**
- *Where.* §3: "For one 16-round block, and for stall depths, we use 7.7 points." §4.1: "Only the seed-1 depth (10.2) is larger than the largest single-block gap of the repeat (7.7)." The same reading appears in §5.1 and §6.1.
- *What the data show.* I applied the pre-registered rule to the original run as the "mixed" run and the repeat as the reference. It flags stalls under all three threshold pairs:
  - 2/5: blocks [5, 10, 12, 13];
  - 1/3: blocks [5, 10, 12, 15];
  - 3/7: blocks [11, 12].
  The depth is 8.2 points in every case. Stall depths use 8-round blocks. The repeat's largest 8-round gap is 8.2, not 7.7 (7.7 is the 16-round maximum). So the SOAP stall (7.2) and Adam seed 0 (7.0) are below what pure noise produces. Adam seed 1 (10.2) and the Muon separate-state stalls (8.8, 8.4) are only 1.0–1.25 times the noise figure.
- *Fix.*
  - Use 8.2 as the noise figure for stall depth.
  - State that the rule flags the null pair under every threshold pair, so a flag alone is not evidence of a slowdown.
  - Remove the "stricter rule flags seed 1 only" reading as evidence. The stricter rule also flags the null pair.

**2. "Beyond noise" overstates effects that equal about one draw of noise.**
- *Where.* Summary 1 ("Only seed 1 is beyond noise"). Table 2 marks −5.08 against 4.85 as "a little larger". §7.1 and §9.
- *What the data show.* −5.08 is 1.05 times a single noise draw. Each paired effect is itself a difference of two noisy runs, the same quantity as the repeat gap. So an effect of 5.08 is about one noise unit, not evidence of an effect. The label "a little larger" covers everything from 1.0 to 1.99 times the noise, so 5.08 (1.05×) and 9.18 (1.89×) read alike.
- *Fix.* Write "comparable to the noise" below about 1.5 times the gap. Show the ratio to the noise next to each effect. Add the 4.85 noise band to Figure 9.

**3. The Muon mechanism is stated as established, and one Muon setting that matters is not disclosed.**
- *Where.* §7.3: "This loss of signal, not interference between tasks, explains the largest Muon effects." §6 intro: "This property turns out to dominate the Muon results." §9.3: "its results reflect this collapse more than interference."
- *The report's own caveat.* §6.1 calls this analysis post hoc correlations over 16 blocks, "not proof of a cause". The three statements above go beyond that.
- *Undisclosed setting.* In `optim.py`, Muon's AdamW fallback uses `cfg.fallback_lr or cfg.lr`. Every Muon `run_start` record has `fallback_lr: null`. So the embedding/LM head (tied) and all 1-D weights train with Adam at 1.2e-5, six times the Adam reference rate. Neither §1.2 nor §2.6 says so. This is a plausible alternative contributor to the early growth in Muon answer length.
- *Fix.* Reword the three claims to "fits" or "is consistent with". Disclose the fallback learning rate in §2.6 and in the §6.4 limitations.

**4. A third confound in the separate-state condition is missing.**
- *Where.* §4.4 and §10 name only state and clip as confounded.
- *What the code does.* `_apply_sep` gives each task a full update with the same learning rate and adds them (`u = uH + uR`, no halving). So the total step per update is larger:

  | Optimizer | Mean update size, rounds 1–48, separate-state | Same, shared-state |
  |---|---|---|
  | Adam | 0.026 | 0.018 |
  | SOAP | 0.040 | 0.029 |
  | Muon | 0.10–0.11 | 0.08 |

  The report mentions this only for Muon.
- *Fix.* Add the total step size as a third confound, together with the numbers above.

**5. The restart history is understated.**
- *Where.* §2.4: "A storage failure stopped three runs. Each went on from a full fp32 checkpoint ... or restarted from round 1."
- *What the records show.* The `run_start_*.json` files show more than one start in 11 of the 19 runs:
  - 9 resumed from a checkpoint (`resumed_from_round` 16–112): `adam-HR-s0` (4 resumes), `adam-HRsep-s0`, `adam-HRsep-s1`, `muon-H-s1`, `muon-HR-s1`, `muon-HRsep-s0` (4 resumes), `muon-HRsep-s1`, `soap-H-s1`, `soap-HR-s1`;
  - 3 have several starts from round 0: `adam-H-s1`, `adam-HRsep-s1`, `soap-HRsep-s1` (4 starts).
  Runs also span 6 distinct code hashes (`boi_hash`). DECISIONS says the changes touched only checkpoint and storage code. I could not verify that without git.
- *Fix.* Give the real count, and state that code revisions differed between runs and attempts, with the reason.

**6. A §3 claim about held-out puzzles is false for Muon separate-state.**
- *Where.* §3: "The differences between puzzle-trained and math-only runs on held-out puzzles are ... 12 points or more at round 64 and later."
- *What the data show.* `muon-HRsep-s0` minus `muon-H-s0` is 7.5, 8.9, 6.9, 7.6 and 4.6 points at rounds 64–128. `muon-HRsep-s1` minus `muon-H-s1` is 10.3 at round 128. The claim holds only for shared-state runs, and for Adam/SOAP separate-state.
- *Fix.* Restrict the claim to those runs.

**7. The gradient-cosine claims need three caveats.**
- *Where.* Summary 6, §4.1, §5.1, §6.1, §7.3: "close to zero for every optimizer, before and after the optimizer's transform".
- *(a) Muon "after transform" covers 18% of weights.* For Muon, `pre_cos` is computed only on the AdamW fallback weights. The matrix branch adds no "pre" pair.
- *(b) The cosines are small but consistently positive.* Mean `cos_HR` is positive in 11 of 12 mixed runs (shared-state: Adam 0.0045, SOAP 0.0011, Muon 0.0112). That is roughly 50–500 times the random-direction scale, 1/√1.7e9 ≈ 2.4e-5. Of the steps, 36–48% are negative, and per-step |cos| reaches 0.24. The sentence "near-zero cosines are expected even for related tasks" does not fit. The data show a weak positive mean alignment and no average conflict.
- *(c) One SOAP figure is out of range.* §5.1 says the post-transform cosine is "0.0001 or less in size", but seed 1 is −0.00012.
- *Fix.* Add the Muon coverage caveat, describe the cosines as a weak positive mean alignment, and correct the SOAP figure.

**8. The clip-binding comparison leaves out the repeat.**
- *Where.* §4.1: "78.4% ... against 8.2% of math-only updates".
- *What the data show.* 8.2% pools Adam math-only seeds 0 and 1. The repeat binds on 27.1% of updates, against 7.8% for its original. The binding rate itself varies about 3.5-fold between identical runs.
- *Fix.* Report this.

**9. The scope of the Muon update-size comparison is unclear.**
- *Where.* §6.1: "for Adam and SOAP, the ratio is 0.71–0.98".
- *What the data show.* This holds for the math-only runs only. In the Adam and SOAP shared-state runs, the per-block ratio is 0.69–1.21, about 1, because the puzzle gradient drives the update when the math gradient is zero.
- *Fix.* Say "math-only runs".

**10. Smaller numeric and wording errors.** Each was checked against my recomputation.
- §7.5 says a SOAP shared-state round takes 1.6–2.3 times a math-only round. The paired shared-state ratios are 1.84 and 2.29, so write 1.8–2.3. The 1.6 comes from a separate-state pair, which is correct in §5.3 ("mixed round").
- §8.2 and §8.3 say math screening truncation is 4.5%. It is 2,806 / 61,632 = 4.55%, so 4.6%.
- Table A1 and Table 3 show Adam separate-state seed 0 at 25.8 GPU-hours (true 25.75, so 25.7) and Muon math-only seed 0 at 23.1 (true 23.05, so 23.0). These come from rounding twice.
- §7.2 says panel puzzle success with puzzles "rises to 20–27%". At round 128 the shared-state values are 25.3–27.0 (17.3–27.0 including separate-state). The range 20–27 only fits rounds 64 and 128 together.
- §5.1 says SOAP shared-state seed 1 is ahead from rounds 49 to 112. It is also ahead in rounds 33–48 (+2.3).
- Summary 3 says the Muon math-only runs "lose most of their learning signal". That is true for seed 0 (informative groups fall from 41% to 6%). Seed 1 falls from 45% to 26%, and its updates without a math gradient rise from 31% to 55%.
- §6.3 says "most of their math answers run to the length limit". That holds only for seed 0 or late rounds. Seed 1's math truncation over the run averages about 35%.
- §4.1 calls the 1/3 rule "looser". It is stricter on the rise test and looser on the gap test.
- §2.7 says the relative update is "averaged over 8-round blocks". It is a ratio of block sums. The mean of per-step ratios in rounds 1–8 gives 0.44–0.54, not 0.51–0.68.
- §6.1 says "Only in the last 24 rounds of seed 0 does it fall". Seed 1 also falls to 0.83–0.86 after round 104.

**11. Terminology.** Figure 9 labels the comparisons "interference", "intervention" and "residual", and the horizon "all shared rounds". The text uses "effect of puzzles", "effect of separate states", "remaining effect" and "rounds 1–128". The label "interference" for shared-state minus math-only contradicts the report's own caution. Relabel the figure.

**12. Places where the wording is weaker than the evidence.**
- Separate states lower puzzle success in 6 of 6 pairs, on training puzzles (rounds 113–128) and on held-out puzzles (round 128). This is a consistent pattern, not only "exploratory".
- The measured Adam math update is above √s in all 32 of 32 blocks. The square-root prediction behaves like a lower bound. One possible reason is that s is a ratio of sums, while Adam shrinks each weight separately. Worth one sentence.

**13. Method description against the code.** It matches, with omissions only.
- **Advantage:** (r − mean) / (population std + 1e-6). The report says "standard deviation"; add "population".
- **Loss:** the token-mean surrogate of each answer, summed and divided by 32. Answers with zero advantage are skipped and add 0. The report says "mean over its 32 answers"; add the per-answer token mean.
- **Ratio clip:** 0.8–1.2. No KL penalty and no entropy bonus. Behaviour log-probabilities come from the trainer at the start of the round. Correct.
- **Clip in shared-state:** c = min(1, 1/(‖g_H+g_R‖ + 1e-6)) on the sum. Correct.
- **Clip in separate-state:** each task g / max(1, ‖g‖), a separate state per task, updates added. Correct.
- **Losses:** L = L_H + L_R, added, not halved. Correct.
- **Protocol:** 4 steps per round, each with problems 2j−1 and 2j of each task (2 items × 16 answers). 8 items per round, 8-round passes. Correct.
- **Decoding:** `max_tokens` 8192, temperature 1.0, no other changes to the probabilities (from `common.py` and `run_start`). Correct.
- **Precision:** fp32 master weights, bf16 autocast forward and backward, fp32 logits, losses and optimizer state; vLLM samples from bf16 copies. Correct.
- **Muon:** momentum 0.95, Newton–Schulz, scale 0.2·√max(dim). AdamW-fallback coverage 0.181 matches "18%". The fallback learning rate is missing (finding 3).
- **SOAP:** refresh every 10 updates. Correct.

### Recomputed headline numbers against the report

| Quantity | Recomputed | Report |
|---|---|---|
| Repeat − original, math training, rounds 1–64 / 1–96 / 1–128 | 3.98 / 4.62 / 4.85 | 3.98 / 4.62 / 4.85 |
| Repeat, 16-round block gaps | +1.2 to +7.7 | same |
| Repeat, held-out math gap range; panel gap at round 128 | −1.76 to +4.30; +6.45 | −1.8 to +4.3; +6.4 |
| Shared − math-only, rounds 1–128: Adam s0 / s1 | −3.03 / −5.08 | same |
| Same: SOAP s0 / s1 | −3.25 / +1.12 | same |
| Same: Muon s0 / s1 | +7.04 / +6.79 | same |
| Separate − shared, rounds 1–128: Adam / SOAP / Muon (s0; s1) | −1.11; +5.62 / +4.83; −1.03 / −10.17; −9.18 | same |
| Separate − math-only, rounds 1–128: Adam / SOAP / Muon (s0; s1) | −4.14; +0.53 / +1.57; +0.09 / −3.12; −2.39 | same |
| Rounds 1–64 and 1–96 effects (Tables 2, 5, 8) | all match | — |
| Held-out math at round 128, shared vs math-only: Adam s0 / s1 | 16.0 vs 7.3 / 10.4 vs 10.2 | same |
| Same: SOAP s0 / s1 | 15.4 vs 8.4 / 11.1 vs 6.2 | same |
| Held-out puzzles at round 128, shared-state, Adam / SOAP | 52.0, 51.8 / 46.9, 39.6 | same |
| Mean `cos_HR`, shared-state: Adam / SOAP / Muon | 0.0045 / 0.0011 / 0.0112 | "≈0.005"; —; "≈0.01" |
| Mean `pre_cos`, shared-state: Adam / SOAP | 0.00035 / −0.00005 (seed 1: −0.00012) | "≈0.0004" / "≤0.0001" |
| Adam relative math update, rounds 9–64 / √s / gap | 0.351–0.477 / 0.322–0.361 / 0.015–0.138 | 0.35–0.48 / 0.32–0.36 / 0.01–0.14 |
| Same, rounds 1–8 and 65–128 | 0.51–0.68 and 0.48–0.70 (√s 0.35–0.53, gap 0.09–0.25) | same |
| Adam s, block means | 0.104–0.278 | "about 0.10–0.28" |
| Relative update: Adam separate / SOAP shared / SOAP separate | 0.91–1.22 / 0.51–0.80 / 0.83–1.25 | same |
| Clip binding, shared vs math-only: Adam / SOAP / Muon | 78.4 vs 8.2 / 60.7 vs 11.9 / 51.0 vs 5.3 | same (repeat binds on 27.1%, not reported) |
| Phase A GPU-hours | 586.2 | 586.2 |
| Table 11, Phase B eligible items | every row identical (1,590 math items, 61,632 answers; 1,443 puzzles, 68,176 answers; expansion pool 53 items, 1,360 answers) | same |

**Checks that passed.**
- All Table 1, 4 and 7 values: 16-round block means, best block, held-out at round 128.
- All paired effects at all three horizons.
- Every held-out difference quoted in §4.2, §5.2, §6.2 and Table 10, recomputed from `per_item` counts.
- Common-panel math differences and the panel baselines (13.3%, 3.7%).
- Held-out baselines (4.10%, 3.22%).
- Learning-signal figures in §4.1, §5.1 and §6.1: informative groups, share of updates with no math gradient, truncation, token growth, Muon update-size ratios. The 0.87 pooled Muon figure uses the separate-state math part, as `muon_collapse.md` states.
- Spearman ranges (0.37–0.92; −0.75 to −0.18).
- Stall onsets, depths and recoveries (my own code reproduces `stalls_reach.md`).
- Separate-state clip rates.
- The SOAP separate-state seed 1 attempt comparison (33.9 vs 36.5 math; 43.2 vs 70.1 puzzles in rounds 81–96; round 1 identical).
- Cost table, except the two rounding cases in finding 10.
- Phase B counts: 1,590 of 1,804 math candidates; 17 of 24 shards complete; 53 of 463 expansion items; truncation 0.36% (puzzles) and 3.9% (expansion pool).
- Phase B pilot numbers (44%, 4.2%, 1.2%, 15.6k tokens) and the 3,300–5,500 GPU-hour forecast (in `PROJECT.md`).
- SOAP learning-rate caveats (about 7× less drift; 1.2e-5 unstable).

The puzzle screen is "complete" in the sense that wave 1 finished. Held-out wave 2 was stopped on purpose once its k = 5 bin filled.

I did not modify any repository file and did not run git.