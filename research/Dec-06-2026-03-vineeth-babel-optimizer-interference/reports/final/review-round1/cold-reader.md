# Cold-reader review: "Do hard puzzles slow math learning under GRPO? Adam, SOAP and Muon on Qwen3-1.7B"

I read only `reports/final/report.md` and the ten PNGs in `reports/final/figures/`.

## 1. What I understood

The authors train Qwen3-1.7B (thinking mode off) with GRPO on hard math items. They compare math-only training with math-plus-puzzle training, using either one shared optimizer state or one state per task, under Adam, SOAP and Muon, with 2 seeds each. Their main result concerns noise: repeating one Adam run with identical settings moved math training success by about 5 points, and most puzzle effects are about that size. For Adam, puzzles go with slightly slower math on the training items in both seeds, but only one seed is beyond noise. For SOAP the seeds disagree. For Muon the math-only reference collapses, so the positive "puzzle effect" means little. On held-out math, puzzles cost nothing at round 128 and sometimes help, while held-out puzzle skill rises by about 40–50 points. Mechanistically, a shared Adam state shrinks the math update to about √s of its math-only size in mid-training, yet learning barely changes. Gradients are near-orthogonal, and Muon's collapse correlates with answers getting longer and losing learning signal. The authors are appropriately cautious overall: "direction agrees, size unresolved". In places, though, they state Muon and gradient-conflict conclusions more firmly than the evidence they describe (see section 3).

The main message lands. The reader has to dig for it through a lot of per-run numbers.

## 2. Places where I got confused or lost

**Undefined or late-defined terms**
- Summary item 5: "the math part of the update is 0.35–0.48 of its math-only size". "Math part of the update" is undefined until §2.7, and even there it is only "diagnostic copies of the first moment". Give the formula once (I assume m_math/√v_shared against the math-only m/√v). Also say that "size" means the L2 norm over all weights.
- §2.6 "policy drift … on a fixed set of probe answers" and §2.6 "moves the probe about seven times less". The drift metric is never given (KL? mean |Δ log p|?), so "seven times less" has no unit. "The next rate on the grid" refers to a grid that is never described.
- §2.7 "Math share s … We keep separate running means of the squared math and puzzle gradients". The decay rate is not given, and neither is whether the gradients are taken before or after the clip. With β2 = 0.999 and only 512 updates, Adam's second moment never reaches steady state, so an expert reader immediately asks how s relates to the bias-corrected v.
- §2.7 "whether the update has any math gradient at all". Say explicitly that an update has no math gradient when both of its 2 math groups are uninformative. Also say that 0.59² ≈ 35% is the expected starting value. That makes Figure 2's top row interpretable.
- §2.7 "we expect about 41% of math groups to be informative". This number is derivable from the k-balanced item draw, but the report never says so. One sentence would fix it.
- §2.7 "Math training success … the model samples 128 math answers". Is this the same set of 8 items × 16 answers used for that round's update? I believe so, but the report never says it. It matters, because it means per-round success is measured on a different 8 items each round, which explains the huge per-round swings in Figures 1/7/8.
- §6.1 "the total update size per step is about 0.10–0.11 … against about 0.08". There are no units and no definition.
- §8.2 / Table 11: "bin", "expansion pool", "the pre-registered rule", and "grader check of zero-success items" are all undefined.
- §11: "replays of their gradients under all four combinations" and "a finite-change check of the update direction" are internal jargon.
- Figure 3: the y-axis label "pre-step transform" and the annotation "fallback (AdamW) tensors only" are undefined in the caption.
- Figure 9: the x-axis labels "interference / intervention / residual" and the legend "all shared rounds" do not match the text's terms ("effect of puzzles / effect of separate states / remaining effect", "rounds 1–128").

**Unclear references: which run, which measure**
- **The repeat and the reference run.** Seed-0 Adam has two math-only runs, the original and the repeat. Which one is the paired reference in Tables 1/2/10? I infer the original, but the report never says so. This matters a great deal (see section 3).
- §3 puzzle noise: "(43.2% against 70.1%)". The order (first vs. second attempt) is not stated, nor which seed. §5.1 reveals later that it was seed 1 and that the first attempt scored 70.1%. I also could not tell whether the 43.2% attempt is the one reported in Table 4.
- §2.4 "A storage failure stopped three runs." Which three? Only one is identified later. The reader cannot tell whether any compared pair contains a restarted run.
- §2.7 / Tables 2, 5, 8: "rounds 1–96, the horizon of an earlier report". This points to an internal document the reader cannot see. The tables also report different horizon sets for the separate-state rows: Table 2 gives only 1–128, while Tables 5 and 8 give 1–96 and 1–128. §4.1 then quotes "+6.82 over rounds 1–96", which is in no table.
- §4.2 "ahead by a little more than the noise at rounds 64 (+4.8), 80 and 112" and §5.2 "at rounds 48, 80, 96 (+6.1) and 112". Some rounds have numbers and others do not.
- Figures 1 and 5: is the Adam repeat plotted? The legend shows only seed 0 and seed 1, so I could not find it. Also, is the "seed mean" for Adam math-only computed over 2 runs or 3?

**Buried in numbers**
- §4.1 "Stalls" and the parallel stall paragraphs in §§5.1 and 6.1. The definition (two thresholds, depth, recovery, two sensitivity pairs) costs a lot of reading. The payoff is one stall beyond noise. I reread this three times.
- §4.1 "In rounds 81–96, 97–112 and 113–128, shared-state trails … by 2.3, 3.5 and 6.5 … and by 4.5, 3.6 and 0.9". This is six numbers, all of which the next sentence declares to be within noise.
- §6.1, first Muon paragraph: the parenthetical "(Pooled over whole runs, the ratios are closer: 0.87–1.00 … The pooled ratio mixes early and late rounds, so the per-block ratio is the fair comparison.)" introduces a number only to dismiss it. Cut it.
- §6.1, second Muon paragraph: rank correlations "0.37–0.92" and "−0.75 to −0.18", token counts "2,604 to 4,095 and from 2,463 to 4,144", and "+7 and −8 points" all come in one paragraph.
- §8 as a whole: Table 11 and the screening counts (1,443 / 597 / 846 / 68,176 / 1,590 of 1,804 / 671 of 769 …) support no claim.

**Wording that misleads**
- "a little larger" is defined as anything between 1× and 2× the gap. An effect at 1.9× the gap is then called "a little larger". Report the ratio instead (for example "1.05× the noise gap").
- §4.1 "Updates with no math gradient become rare by rounds 113–128: 12–20%". One update in five is not rare.
- Summary item 3: "Muon math-only runs … lose most of their learning signal". For seed 1, informative groups fall from 45% to 26%. That is a loss of less than half, not most.
- Summary: "Even so, the second copy is 4.85 points higher in math training success over rounds 1–128". The reader does not yet know that this is a mean of per-round differences. Write "on average over rounds 1–128".
- Summary item 8: "Restarting one run … changed its puzzle training success by 26.9 points". This reads as if the restart caused the change. The claim is that nondeterminism did.

## 3. Logic gaps, unsupported claims, contradictions

1. **The choice of reference changes the headline.** The Adam seed-0 original scores 36.2% training / 7.3% held-out at the end; its repeat scores 40.3% / 11.6%. Against the repeat, the Adam seed-0 puzzle effect on training success would be about −7.9 points, beyond noise. Its held-out effect would be +4.4 instead of +8.7, at the noise line. So one of the three "held-out beyond noise" results (summary item 4) depends on picking the lower copy. State which copy is the reference. Better, show both, or use their mean.
2. **The noise rule is applied as a knife-edge.** SOAP seed-0 separate-state at 4.83 vs a gap of 4.85 is "within noise". SOAP seed 1 held-out at +4.4 vs 4.3 is "beyond noise". The threshold is itself one draw from one pair of runs. The report admits this in §3 ("One assumption") but then uses differences of 0.02–0.1 points to sort results. Several "beyond noise" claims should be softened to "at the noise level".
3. **Mismatched horizons.** Training success is a mean over rounds 1–128, but held-out math is judged at round 128 only. Summary item 4 ("Held-out math shows no loss with puzzles") holds at round 128, but §4.2 reports Adam seed 1 at −4.7 at round 48, beyond noise. The same averaging should be used for both measures, or the choice justified.
4. **The headline horizon is not the pre-registered one.** §2.7 gives rounds 1–64 as "the pre-registered window", yet the headline is rounds 1–128. The conclusion happens to be the same, but the report should say why the headline moved.
5. **The stall rule compares an 8-round depth with a 16-round noise gap.** §3: "For one 16-round block, and for stall depths, we use 7.7 points". Stalls are defined on 8-round blocks, which are noisier than 16-round blocks, so this test is lenient.
6. **"A few points at most" contradicts stall depths of 10.2 and 12.9.** Conclusion 1 says "Any slowdown on the training items is a few points at most". Figure 1 shows trailing-mean gaps of about 8–10 points around rounds 32–80, and §4.1 reports stall depths of 10.2 (Adam seed 1) and 12.9 (separate-state seed 0). The averages are a few points; transient gaps are not.
7. **"Restore" presupposes a loss that was not shown.** Summary item 7 and Conclusion 4 say separate states "restore the size of the math update … but not math learning". For Adam and SOAP, the report did not establish that math learning was lost. The sentence implies a deficit that was not shown.
8. **Separate states also change the total step size for Adam and SOAP.** The report notes this for Muon (§6.1): two independently normalised updates are added. Under Adam, the separate-state math update is full size and a full-size puzzle update is added on top. That confound sits on top of the state/clip confound the report does acknowledge. It should be named in §2.5 and §4.4.
9. **The most consistent pattern in the data is set aside.** §7.4: "In all six pairs, puzzle success with separate states is lower than with a shared state, both on training puzzles … and on held-out puzzles … we do not judge these differences one by one." That is 12 of 12 comparisons in the same direction, including held-out puzzles, which have far less noise than training puzzles (§3 says held-out puzzle differences are "of another order"). This deserves to be a finding with a caveat, not dismissed.
10. **The summary drops the caveat on gradient conflict.** Summary item 6 says "We find no sign of gradient conflict." §4.1 and §7.3 then concede that near-zero cosines are expected anyway in 1.7B dimensions, so the test is weak. The summary should carry the caveat. A math–math baseline would make the test informative: the cosine between two independent math minibatches. Without it, "≈0.005" has nothing to be compared with.
11. **Muon confidence differs across sections.** §6.1 says "These are correlations over 16 blocks per run, not proof of a cause" and "The data do not show why Muon answers get longer". §7.3 then says "This loss of signal, not interference between tasks, explains the largest Muon effects". Conclusion 3 says the results "reflect this collapse". Meanwhile §6.4 says the Muon rate "may be near the edge of stability". The simplest reading, that the learning rate is too high, belongs in the summary. At present it appears only in a limitations subsection.
12. **"Missing learning signal" is framed both ways.** §1.1 lists it as one of four *sources of interference*. §7.3 concludes it is "not interference between tasks". Present it from the start as a competing explanation for a slowdown, which another task could trigger or not.
13. **The √s derivation assumes a uniform share across weights.** The derivation in §1.2 needs the math share to be the same in every coordinate, but s is a whole-model sum. This may be why the measured value sits above √s. The report says "we have not analysed why" without naming this obvious candidate.
14. **The update-size–learning puzzle lacks its obvious control.** The report says "A two- to three-fold smaller math update goes with only a few points less math success." The direct test is math-only Adam at about 0.4× the learning rate. It was not run, and it is not listed in §11. The report already has supporting evidence it does not use: SOAP moves the policy 7× less than Adam yet learns math best.
15. **Mixed shared and separate ratios.** §5.3 gives "SOAP mixed round takes 1.6–2.3 times" and §7.5 gives "A shared-state round takes … 1.6–2.3 times for SOAP". From Table 6, shared-state alone is 1.84–2.29; the 1.6 comes from separate-state.
16. **One unexplained pattern in Figure 3.** The Adam separate-state seed-0 math clip rate rises from about 10% to about 53% around rounds 64–100. This is the same run that the stall rule flags from round 89 (12.9 points deep). The text gives only the 15.0% average.

## 4. Figures

| Figure | Readable? | Caption tells what to see? | Matches text? |
|---|---|---|---|
| 1 Adam curves | Yes, but busy. There are three line weights (thin per-round, medium per-seed trailing mean, thick seed mean), and the caption mentions only two. The repeat is not identifiable. | Yes. | Yes. It visibly shows mid-training gaps (~8–10 points) larger than the "few points" in the text. |
| 2 Signal | Yes. | Yes. | Yes. The 41% line and the Muon divergence are clear. |
| 3 Mechanism | Hard. Y-scales differ by 10× across columns, and the SOAP middle panel is squashed by one outlier (−0.0019). The Muon separate-state seed-0 cosine line jumps across a gap (rounds ~64–112), which is unexplained. "Fallback (AdamW) tensors only" is unexplained. | Partly. It should say the middle row for Muon covers only the 18% AdamW weights. | Mostly. The late rise in the Adam separate-state seed-0 math clip is not discussed. |
| 4 Norm ratio | Yes, clear. | Yes. Add why Muon is missing. | Yes. The numbers check against the plot. |
| 5 Held-out | Yes. | Yes. | Yes. The repeat is absent, though it is central to the held-out noise claim. |
| 6 Tokens (Adam) | Yes. | Yes. | Yes. The y-axis is a trailing mean; the caption could say so. |
| 7 SOAP curves | Yes. | "The three conditions stay close on math" understates the visible seed-0 shared-state dip around round 88, which the text calls beyond noise. | Mostly. |
| 8 Muon curves | Yes. | Yes. | Yes. |
| 9 Paired effects | Cluttered: 6 markers plus 3 bars per group. Its labels differ from the text's terms. | The caption says the intervals understate the uncertainty, but the figure still shows only those intervals. Add a shaded ±noise-gap band. That is the rule the text actually uses. | The numbers match. The terminology does not. |
| 10 SGD | Yes. | Minimal. | The appendix never says the obvious: SGD at this rate did not learn math at all (flat ~4%). |

**Missing figure.** The noise standard is the report's "broadest lesson", but no figure shows the original and the repeat overlaid. That figure would persuade more than any table.

## 5. Too long or repetitive: what could go (target 6,000–9,000 from ~11,700)

- **Three-fold repetition by optimizer.** Sections 4, 5 and 6 each repeat the same template: learning, signal, alignment and clipping, weight movement, stalls, separate states, generalization, cost, limitations. Section 7 then re-summarises them, Section 9 re-summarises again, and the Summary does it a fourth time. For example, the √s numbers (0.35–0.48 vs 0.32–0.36) appear in the Summary, §4.1 and §7.3. The 26.9-point puzzle noise appears four times. Reorganising by research question would cut ~1,500 words: noise, effect on training math, held-out, mechanisms, Muon collapse, separate states, cost. Keep one summary and one conclusions list; they are now near duplicates.
- **Cost.** Tables 3, 6 and 9 duplicate Appendix A, and §7.5 repeats them again. Keep Appendix A and one paragraph (~400 words saved).
- **Section 8 (Phase B).** It has no training data, yet runs ~1,000 words plus Table 11. Compress it to one paragraph: what was planned, why it stopped, the one useful fact that truncation at 30,720 tokens is ~4%, and that the data are kept. Move Table 11 to an appendix or drop it (~700 words saved).
- **Stall analysis.** Cut it to one sentence, or move it to an appendix (~400 words).
- **Limitations.** §§4.4, 5.4, 6.4, 10 and 11 overlap heavily, and §11 repeats §8.4. Merge them into one Limitations section and one short "Not done" list (~400 words).
- **The 1–96 horizon.** It is justified only by "an earlier report". Drop it from all tables and text.
- **Appendix C.** It contains local venv paths, export folder names and "These commands were run on 15 December 2026". Reduce it to two sentences on what is reproducible and what was not kept.
- **Administrative detail.** "cancelled by the study owner", "on the owner's instruction", "The owner set 80 rounds to fit the budget and the time", "the compute cluster went offline", and the Phase C/D labels all fall under the owner's own "remove administrative details" rule.

## 6. Top 5 changes, in priority order

1. **Restructure by research question, not by optimizer.** Collapse §§4–7 and §9 into one pass: noise, then effect on training math (all optimizers in one table), held-out, mechanisms, Muon, separate states, cost. Keep one summary. This fixes most of the length and the "experiment log" feel.
2. **Fix how the noise rule is applied.** State which seed-0 Adam math-only copy is the reference, and show what changes with the other copy. Report effects as multiples of the noise gap rather than as knife-edge labels. Use the same horizon logic (mean over rounds) for held-out and training. Add a figure that overlays the original and the repeat.
3. **Tighten the claims to match the evidence.** Add the caveat to "no gradient conflict" in the summary, and name the math–math cosine baseline. Put "Muon rate is likely near instability" in the summary. Drop "restore math learning" where no loss was shown. Reconcile "a few points at most" with the 10–13-point transient gaps. Promote the 12/12 lower-puzzle-success-with-separate-states pattern to a stated finding with a caveat.
4. **Define the measures precisely, once, in §2.** Give the formula for the math part of the update and what "size" is, and the decay used for s. Say which answers training success is measured on, and what "no math gradient" means with the ~35% expected baseline. Define the drift metric and its grid. Name the separate-state step-size confound next to the state/clip confound.
5. **Cut the low-value detail.** Remove the stall analysis, the per-optimizer cost tables, the 1–96 horizon, Phase B's screening table, and the per-block number strings. Also remove the administrative and internal references: the owner, the earlier report, the venv paths, the dates. Make the figure labels match the text's terms (Figure 9 especially) and fix the Figure 3 annotations.