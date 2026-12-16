## Cold-reader review: `reports/final/report.md`, second reading

### 1. What the study found, and how sure the authors are

The authors trained Qwen3-1.7B (thinking mode off) with GRPO on hard math. They compared math-only runs with runs that also trained on hard puzzles, under Adam, SOAP and Muon, with two seeds each. Two training runs that differed only by GPU nondeterminism ended about 5 points apart in math training success, so the authors use this gap as the noise threshold. No effect of puzzles on math training success clears that threshold. Adam shows a small slowdown on both seeds. SOAP's two seeds disagree. Muon looks faster with puzzles, but only because its math-only runs collapse. Adding puzzles does not lower held-out math at round 128. With a shared Adam state, the math update shrinks two- to three-fold, close to the pre-registered √s prediction in mid-training, yet math learning barely changes. The authors find no average gradient conflict, but they call this test weak. Muon's failure fits a loss of learning signal (answers get longer and are cut off) more than interference between tasks. The authors are openly cautious: two seeds, one noise repeat, one learning rate per optimizer, and Phase B produced no training data. The hedging matches the evidence.

### 2. The ten places where I got lost

**1. The Summary's noise tiers do not match Section 3.**
> "below about 1.5 times, it is 'at the noise level'. Most effects here are at or below that level."

Section 3 defines three tiers: below 1× is "within noise", 1–1.5× is "at the noise level", above 1.5× is "beyond noise". The Summary merges the first two. Its items then mix "0.62 times" with "within noise" before the reader knows the scale.
Replace with: "We express each single-seed effect as a multiple of this gap. Below 1 times it is *within noise*, from 1 to 1.5 times it is *at the noise level*, and above 1.5 times it is *beyond noise*."

**2. "Puzzle skill transfers" is ambiguous** (Summary item 4, Section 4.6, Section 7).
In an interference paper, "transfer" suggests puzzles → math. The report means training puzzles → held-out puzzles of the same four task types, which is ordinary generalisation.
Replace with: "Puzzle skill generalises to held-out puzzles (3.2% → 39.6–52.0%)."

**3. The noise gap mixes means and maxima without saying so** (Section 3).
> "The **noise gap** is the repeat's difference for the same measure and horizon … 3.98 points (rounds 1–64) … 7.7 points for one 16-round block; 8.2 points for one 8-round block … 4.3 points for held-out math"

The training gaps are means over rounds. The 8.2 is the *largest* 8-round block difference (Figure 1). The 4.3 is the round-128 held-out difference, which is also the largest. Yet Section 4.6 compares round-64 held-out effects with 4.3, although the repeat differed by only −0.4 at round 64. "Same horizon" is therefore not what happens. The run of six numbers in one sentence is also hard to hold in mind.
Fix: give a small table with columns Measure | Gap | How computed (mean over rounds / largest block / round-128 value). Add one sentence that the largest-block and held-out gaps are applied at every block or evaluation.

**4. The learning-rate paragraph (Section 2.5) cannot be followed.**
> "extended in factor-3 steps (1.2e-5, 3.6e-5) while the closest rate was at the edge. A rate was stable if its largest update and largest per-round probe change stayed within 10 times the Adam reference"

"At the edge" (of what?) and "10 times the Adam reference" (Adam's value of what, at which rate?) are undefined. The paragraph says SOAP sits below matched drift. It never says whether Muon at 1.2e-5 sits above or below Adam's drift. That matters, because the report later blames Muon's collapse on its rate.
Replace with: "We extended the grid by factors of 3 while the best-matching rate was the largest one tested. A rate counted as stable if, in the pilots, its largest update and its largest per-round drift stayed within 10 times Adam's values at 2e-6, and training success never fell by more than 10 points." Then add one sentence: "At 1.2e-5, Muon's drift is X times Adam's."

**5. Update sizes in Section 2.4 have no unit and an unexplained window.**
> "In rounds 1–48, its mean size is 0.026 against 0.018 with a shared state (Adam), 0.039–0.041 against 0.027–0.029 (SOAP) and 0.104–0.106 against 0.079 (Muon)."

The reader does not know that this is the L2 norm of the weight change per update (defined only later, in Section 2.6), nor why rounds 1–48. Six numbers make one point. The last sentence of the paragraph ("Without puzzle-only runs…") is on a different topic.
Replace with: "Because the two full updates are added, the total update is about 1.3–1.45 times larger than with a shared state (L2 norm of the weight change, rounds 1–48)." Move the puzzle-only sentence to Limitations.

**6. A result sits at the end of the noise section** (Section 3, "Puzzle noise").
> "On held-out puzzles, shared-state runs, and Adam and SOAP separate-state runs, lead math-only by 12 points or more from round 64 on."

This is a finding, not a noise measurement. The comma structure also makes it hard to parse.
Move it to Section 7 or delete it. Tables 1–4 already show it.

**7. The stall paragraphs bury the reader in numbers** (Sections 4.1, 4.5, 5.1, 6.4).
> "The stall rule flags seed 0 from rounds 49, 65 and 113, at most 7.0 points deep (0.85 times the stall noise), and seed 1 from rounds 25, 41 and 73, 10.2 points deep (1.24 times)"

Section 3 already shows that the stall rule fires on pure noise. After that, the stall analysis cannot carry weight. Section 5.1 adds "8.1, 4.1 and 1.1 points in the last three 16-round blocks; 8.1 is 1.05 times the single-block gap".
Fix: reduce each section to one sentence, for example: "No stall is deeper than the stall noise, except Adam separate-state seed 0 (1.6 times, from round 89)." Put the detail in an appendix table.

**8. Section 7.2's opening sentence is tangled.**
> "For Adam and SOAP seed 0, math training success is lower with puzzles, yet held-out math at round 128 is equal or higher in all four Adam and SOAP pairs, beyond noise for Adam seed 0 (at the noise level against the repeat) and SOAP seed 0."

The reader cannot tell whether "seed 0" applies to Adam. Adam seed 1 is also lower (−5.08).
Replace with: "Math training success is lower with puzzles in three of the four Adam and SOAP pairs. Yet held-out math at round 128 is equal or higher in all four. The held-out lead is beyond noise for Adam seed 0 and SOAP seed 0. Against the Adam repeat, the Adam lead falls to the noise level."
In addition, Section 2.6 should say that after round 8, training success is measured on items the model has already trained on. Without that sentence, the second explanation here ("math-only training may fit the training items more closely") comes from nowhere.

**9. The Muon momentum argument skips a step** (Sections 6.2 and 6.3).
> "even in rounds 65–104 of seed 0, when that run had no math gradient at all."

With momentum 0.95 and about 160 updates without a gradient, the momentum decays by a factor of about 10⁻⁴. A reader then asks how momentum can still give a full-size update. The answer is that orthogonalisation rescales any non-zero momentum to a fixed size. The text implies this but never says it.
Add: "Muon rescales even a nearly vanished momentum to full size, so the weights keep moving at full size."
Also: "After round 104 it falls, to 0.86, 0.46 and 0.31" — say that these are the last three 8-round blocks. In Section 6.3, "a Muon update with no math gradient" — say which runs (math-only?). In a shared-state run, such an update still carries a puzzle gradient.

**10. "Which gap?" in Section 5.3, and leftover internal shorthand.**
> "Part of the seed-1 gap may be noise: in rounds 81–96, the first attempt … scored 70.1%"

The paragraph is about math, but this gap is the *puzzle* gap. Write "the seed-1 puzzle gap".
Similar shorthand elsewhere:
- Section 11, "7 of 24 math screening parts": "parts" is never defined. Section 8 uses "1,590 of 1,804 candidates"; use that.
- The Section 11 "Possible with existing logs" list names data ("Gradient sums for 30 layer groups") rather than the question each analysis would answer.
- Appendix C contains internal paths and IDs (`boi-A-export9`, `~/.venvs/qis-analysis`). The writing standard excludes these.

Smaller items:
- The Summary uses "math–math baseline" and "√ prediction" before defining them. Add half a clause to each.
- Section 2.6 justifies the switch from the pre-registered horizon (rounds 1–64) to rounds 1–128 with "because all runs completed". That is weak. Say instead that both horizons are reported and agree in sign.
- "8.2" means both the block noise gap in points and a clip rate in percent (Section 4.3). Section 3 gives the math-only clip rate as 7.8%, Section 4.3 as 8.2%. Say which run or average each number is.

### 3. Unsupported claims and contradictions

1. **The Adam seed-0 verdict depends on the reference, and the Summary hides this.** Section 3: against the repeat, the effect is −7.88 points (1.6 times the gap). Under the report's own rule, that is *beyond noise*, but Section 3 does not use that label. The Summary ("size is not resolved") and Conclusion 1 ("neither effect is beyond noise") state the original-reference reading without a qualifier. Add: "against the repeat, seed 0 would be beyond noise."
2. **Summary item 5 overstates the fit.** "Shrinks the math update about as predicted" holds only for rounds 9–64. Section 4.4 says √s is only a lower bound, with gaps of 0.15–0.32 in rounds 1–8 and 0.09–0.25 in rounds 65–128. "This … shrinkage costs only a few points" is causal, but the control that would test it (Adam math-only at a lower learning rate) was not run. Write "goes with" and add "in mid-training only".
3. **The puzzle claim for separate states is in tension with Section 3.** Section 3 refuses noise judgements on single-seed puzzle training differences (26.9-point noise). Section 7.3 nevertheless calls "separate states lower puzzle success … in all six pairs" a finding, and Summary item 7 states it without timing. "All six" holds only at the chosen time points. In Figure 6, SOAP separate-state seed 0 leads shared-state on held-out puzzles from round 16 to round 96 and trails by only 1.5 points at round 128. Adam seed 0 also leads early. Fix: say "at round 128 / rounds 113–128", and present the pattern as a sign count over six pairs, not as an established effect.
4. **Figure 5 and Section 6.2 disagree.** Figure 5's caption omits Muon because "its update can be split by task on only 18% of its weights". Yet Section 6.2 reports the exact separate-state Muon math-update ratios (0.86–1.06). Either plot Muon separate-state, or limit the caption's reason to shared-state runs.
5. **The clip-cancellation argument is incomplete** (Section 4.3). A constant scale cancels only if it stays constant over the second moment's long memory (β2 = 0.999, roughly 1,000 updates). Figure 4 shows the shared-clip binding rate falling from about 95% to about 60% over training. That is exactly the variation that does not cancel. Soften: "partly cancels".
6. **An observation the text does not mention.** In Figure 4 (Adam, bottom row), the separate-state seed-0 *math* clip rises to about 50% after round 80. This coincides with that run's stall from round 89 (Section 4.5). The text gives only the 15.0% average. This is worth one sentence as a possible cause.
7. **Figure 6's caption disagrees with Section 6.5.** The caption says Muon's held-out math "peaks by round 32". Section 6.5 says the math-only runs peak at round 16, which matches the figure.

### 4. Figures

| Fig. | Does the caption say what to see? | Matches figure and text? |
|---|---|---|
| 1 Noise repeat | Yes, clear takeaway | Yes: every block is positive, the largest is about 8.2, the held-out range −1.8 to +4.3 checks out. |
| 2 Adam curves | Yes | Mostly. The caption says dashed/dotted lines are 8-round means and thick lines are seed means. The in-figure footnote says "Thick: 8-round trailing mean" and mentions "vertical tick" marks that the caption omits. Align them; the ticks at round 128 are clutter when every run completed. |
| 3 Signal | Yes | Yes. Section 6.2's "from 31%" fits seed 0 only; seed 1 starts lower. |
| 4 Mechanism | Mostly | The gap in the Muon separate-state seed-0 cosine line (rounds of about 64–112, drawn as a straight segment) is not explained. Presumably the cosine is undefined when there is no math gradient; say so. |
| 5 Update size | Yes | Values match Section 4.4. The reason for omitting Muon conflicts with Section 6.2 (see 3.4). |
| 6 Held-out | Yes | "Peaks by round 32" vs round 16 (see 3.7). Otherwise correct. |
| 7 Cost vs tokens | Yes | Yes. |
| 8 SOAP curves | Yes | Yes: the seed-0 dip at rounds 81–96 is visible. |
| 9 Muon curves | Yes | Yes. |
| 10 Paired effects | Partly | The x-axis labels say "interference / intervention / residual". The text uses "effect of puzzles / effect of separate states / remaining effect", and avoids calling anything interference. The legend says "window" and "all shared rounds"; the text says "horizon" and "rounds 1–128". Relabel the figure in the text's terms. The plotted values match Table 4. |
| 11 SGD | Yes | Yes. The in-figure note shows that three runs never started; Appendix B says only "incomplete". Say "two of six runs started". |

### 5. Verdict

The report is ready to deliver after targeted fixes. It does not need another structural rewrite. The structure works: summary → question → methods → noise standard → one section per optimizer → cross-optimizer comparison → Phase B → conclusions and limitations. The noise-first framing is the report's strongest feature, and the claims are honestly hedged. What remains is local:

- number density in the stall and per-block passages (Sections 4.1, 5.1, 6.2, 6.4, 7.2);
- the learning-rate paragraph (Section 2.5);
- a few ambiguous or undefined terms ("transfers", the noise-gap definitions, "parts");
- three consistency fixes:
  - the Adam seed-0 verdict against the repeat;
  - the timing of the separate-state puzzle claim;
  - the Figure 5 and Figure 10 labels.

Each fix is a sentence-level or caption-level edit.
