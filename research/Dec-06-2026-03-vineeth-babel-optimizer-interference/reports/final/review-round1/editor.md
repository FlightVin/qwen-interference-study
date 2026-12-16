# Copy edit of `reports/final/report.md`: the full set of edits

## What this edit does

- **Length.** The report is 11,728 words today. The plan below brings it to about 8,900–9,000 words, appendix tables included. I counted each replacement block with `wc -w`. The main text (Summary to Section 12) comes to about 8,000 words. The appendices come to about 1,000, of which about 700 are tables.
- **How the cut works.** The biggest saving comes from reorganising the results by research question instead of by optimizer (Task 5). This removes the old Section 7 and seven of the eleven results tables. Each finding is then stated in one place.
- **What is kept.** No finding, number, caveat or negative result is removed.
- **What I checked.** I checked held-out and signal numbers against `reports/intermediate/build/out/heldout.json` and `signal.json`. I checked figure content against `figures.py` and the PNGs.
- **Files.** I edited nothing in the repository and ran no git commands. All text is below.

---

## Task 1. Terminology: one term per concept

| Concept | Names found in the report | Use this |
|---|---|---|
| Primary outcome | "math training success", "math success" (Sections 6.1 and 7; figure y-axis), "math learning" used as the measure ("lose most of their math learning") | **math training success** for the measure. Use "math learning" only for the process. |
| Puzzle outcome | "puzzle training success", "puzzle success" (7 times), "puzzle skill" | **puzzle training success**. Use "puzzle skill" only in interpretive sentences. |
| Held-out measure | "held-out pass@1", "held-out math", "held-out math pass@1", "held-out puzzle pass@1", "held-out puzzle success", "held-out puzzles" | **held-out math success** and **held-out puzzle success**. Define once (2.7) as pass@1, because the figures say pass@1. |
| Math and puzzles, one shared state | "shared-state", "shared state", "with a shared state", "with puzzles", "shared", "puzzle-trained" | **shared-state run / condition**. Keep "shared optimizer state" for the mechanism only. Never use "with puzzles" for one condition, because it also covers separate-state runs. |
| Math and puzzles, separate states | "separate-state", "separate states", "separate optimizer states", "separate" | **separate-state run / condition**. Keep "separate optimizer states" for the mechanism only. |
| Both conditions with puzzles | "mixed runs", "puzzle-trained runs", "with puzzles" | **mixed runs**, defined once in 2.5. |
| Shared-state − math-only | "effect of puzzles", "Puzzles (shared − math-only)", "interference" (Figure 9 label), "slowdown" | **effect of puzzles**. Use "slowdown" only for a negative value. |
| Separate-state − shared-state | "effect of separate states", "Separate states (separate − shared)", "intervention" (figure) | **effect of separate states** |
| Separate-state − math-only | "remaining effect", "Remaining", "residual" (figure) | **remaining effect** |
| The repeat's difference | "the repeat's gap", "the gap", "the noise", "held-out noise", "panel noise", "largest single-block gap of the repeat" | **noise gap**, always with its measure (e.g. "the 4.3-point held-out noise gap"). Use **the repeat** for the run itself. |
| Verdict words | "a little larger", "a little larger than the noise", "a little more than the noise", "a little beyond noise", "about twice", "about twice the noise" | Use three phrases only: **within noise**, **a little beyond noise**, **about twice the noise gap**. |
| One optimizer step | "update", "step" ("full-size step", "Muon steps are full size", "update size per step"), figure label "steps with clipping" | **update**. Section 2.4 already defines round = 4 updates. |
| Update-size ratio | "relative math update size", "math part of the update", "relative size", heading "Weight movement" | **relative math update size** for the ratio; **math update** for the math part. Drop the "Weight movement" headings. |
| Learning signal | "learning signal", "math signal", "signal", "usable signal" | **math learning signal** on first use in a section; "signal" is fine after that. |
| Optimizer rescaling | "the optimizer's transform", "Adam's transform", "SOAP's transform", figure label "pre-step transform" | **the optimizer's transform**. It is never defined today: define it in 2.7. |
| Clipping | "clipping binds", "clip binds", "the cap" | **the clip binds**. Keep "cap" only in the plain-language bullet in 1.1. |
| Muon decline | "collapse", "lose their math learning", "stop improving", "decline", "degraded reference", "lose most of their learning signal" | Define **collapse** once (Section 4). Then use "collapse" and "collapsing reference". |
| Averaging range | "horizon", "pre-registered window", "full run", "headline horizon", figure label "all shared rounds" | **horizon**. Rounds 1–128 is "the main horizon". |
| Item groups | "split" (2.3), "item set", "set" | **item set** |
| Phase B extra items | "expansion pool" (8.2, 11), "reserve pool" | **reserve pool** |
| Two-seed average | "seed mean", "mean of the two seeds" | **seed mean** |
| Noise source | "GPU nondeterminism", "GPU noise" (11.7), "chance" | **GPU nondeterminism**. Keep "chance" only in the opening question of Section 3. |
| Phase A setting | "Phase A", "thinking off", "thinking mode off" | **thinking mode off** |
| Answer cap | "length limit", "answer length limit", "the limit" | **length limit**, defined in 2.4 |

---

## Task 2. Cuts and merges

### 2a. Cut list (old line numbers)

| # | Passage (start) | Action |
|---|---|---|
| C1 | Line 3 "**Final report.** All data in this report are final…" | Replace with: "This report covers Phase A of the study (thinking mode off), which is complete. Phase B (thinking mode on) stopped during item screening, before any training run." |
| C2 | Summary, lines 7–29 | Replace with block R1. |
| C3 | 2.5 table "\| Comparison \| Definition \| Question \|" and the list above it | Replace with block R2 (prose). |
| C4 | 2.6 table "\| Optimizer \| Main settings \| Learning rate \|" | Replace with block R3 (prose). |
| C5 | 2.7 "We also report rounds 1–64, the pre-registered window, and rounds 1–96, the horizon of an earlier report." | Replace with: "We also report rounds 1–64, the pre-registered horizon, and rounds 1–96." The words "an earlier report" point to an internal document. |
| C6 | 2.7 "**Intervals.** Our bootstrap intervals…" | Delete here. Its content moves into Section 3 (R4). |
| C7 | Section 3 table "\| Measure \| Gap of the repeat over the original \|" | Replace with prose (R4). |
| C8 | Sections 4, 5, 6 and 7 (lines 206–571) | Replace with blocks R5–R10 (new Sections 4–9). This deletes Tables 1–10 and merges per-optimizer text that repeats. |
| C9 | 4.4, 5.4, 6.4 "Limitations specific to …" | Delete. Merged into the new Section 12 (R13). |
| C10 | Tables 3, 6, 9 (cost per optimizer) | Delete. Appendix A already gives every run; the prose keeps the ratios. |
| C11 | Table 10 and the 7.1 bullets | Delete. These findings are already stated per optimizer. |
| C12 | 7.4 "Separate states were meant to test…" | Merged into new Section 8 (R9). |
| C13 | Section 8 (Phase B), lines 573–620 | Replace with R11. 8.3 and 8.4 become short paragraphs. |
| C14 | Section 9 Conclusions | Keep, lightly edited (R12). |
| C15 | Section 10 Limitations and Section 11 Incomplete work | Merge into R13. Item 11.1 repeats 8.4 word for word in substance. |
| C16 | Appendix A | Add Table A1 (Tables 1, 4 and 7 merged) and keep the old A1 as A2 (R14). |
| C17 | Appendix C "These commands were run on 15 December 2026." | Replace with: "On the final rerun, the Phase A tables reproduced byte for byte and all 11 tests passed." This removes a revision date. |
| C18 | Appendix C data list (four bullets) | Merge into one sentence (R15). |

Two notes on items kept in the appendices:

- The run IDs and paths in the Appendix C code block are a reproducibility recipe, so I kept them there. No internal ID remains in the main text.
- The 1–96 horizon now appears only where its verdict differs from rounds 1–128, plus in Table 1 and Figure 4.

### 2b. Replacement text

Figure captions are in Task 4. Insert each at the `[Figure N]` marker.

**R1 — Summary (replaces lines 5–29; about 470 words)**

> ## Summary
>
> Reinforcement learning (RL) often trains a language model on several tasks at once. A common concern is that one task slows the learning of another. We test this concern on Qwen3-1.7B, trained with GRPO on hard math problems. We ask whether adding hard, unrelated logic puzzles slows math learning, through which mechanism, and whether the answer depends on the optimizer: Adam, SOAP or Muon.
>
> For each optimizer and each of two seeds, we train three runs from the same weights. **Math-only** runs train on math alone. **Shared-state** runs train on math and puzzles, with one optimizer state and one gradient clip for both tasks. **Separate-state** runs give each task its own optimizer state and its own clip. All runs see the same math items in the same order, for 128 rounds (512 updates).
>
> **Noise sets the standard for every result.** We trained one Adam math-only run twice, with the same seed, data and code. GPU nondeterminism alone made the two copies differ by 4.85 percentage points ("points") in math training success. They also differed by up to 4.3 points in held-out math success. We call a single-seed effect "beyond noise" only if it exceeds this gap. Most effects in this study are of similar size.
>
> The main findings:
>
> 1. **Adam: puzzles go with slightly slower math learning on the training items.** Shared-state runs trail math-only by 3.03 and 5.08 points. Only the second seed is beyond noise, and only a little.
> 2. **SOAP: the two seeds disagree** (−3.25 and +1.12 points, both within noise).
> 3. **Muon: puzzles go with faster math learning** (+7.04 and +6.79 points, a little beyond noise). But the Muon math-only runs collapse after 32–48 rounds. Against this degraded reference, the result does not show that puzzles help.
> 4. **Held-out math shows no cost of puzzles, and puzzle skill transfers.** At round 128, shared-state runs match or exceed math-only in all four Adam and SOAP pairs, three of them beyond noise. Their held-out puzzle success reaches 39.6–52.0%, against 3.2% before training.
> 5. **The shared Adam state shrinks the math update as predicted, but math learning barely changes.** In rounds 9–64, the math update is 0.35–0.48 of its math-only size; the pre-registered prediction is 0.32–0.36. Before and after this period, the two diverge. A two- to three-fold smaller update costs only a few points of math training success.
> 6. **We find no sign of gradient conflict.** The math and puzzle gradients are nearly orthogonal under every optimizer.
> 7. **Separate optimizer states restore the size of the math update for Adam and SOAP, but not math learning in a consistent way.** Both Muon separate-state runs lose almost all their math learning.
> 8. **Puzzle results are much noisier than math results.** Restarting one run with identical settings changed its puzzle training success by 26.9 points in one 16-round block. Its math training success changed by 2.6 points.
> 9. **Phase B (thinking mode on) stopped during item screening.** It produced no training data and supports no claim about thinking mode.

**R2 — 2.5 Conditions and comparisons (replaces lines 126–140)**

> We compare three conditions:
>
> - **Math-only.** Each update uses only math answers.
> - **Shared-state.** Each update adds the math and puzzle gradients. One clip applies to the sum, and one optimizer state serves both tasks.
> - **Separate-state.** The tasks share the network but nothing else. Each task's gradient has its own clip and its own optimizer state. The two task updates are then added, with the same learning rate as in the other conditions.
>
> We call the shared-state and separate-state runs together the **mixed runs**.
>
> Each comparison pairs two runs with the same optimizer and seed:
>
> - The **effect of puzzles** is shared-state minus math-only. A negative value means slower math learning with puzzles.
> - The **effect of separate states** is separate-state minus shared-state. It asks whether separate states remove a slowdown.
> - The **remaining effect** is separate-state minus math-only. It asks whether a slowdown remains.
>
> We have no puzzle-only runs, so we cannot say whether math slows puzzle learning.

**R3 — 2.6, first paragraph (replaces lines 144–150)**

> All optimizers use a constant learning rate, no weight decay, and the clip at norm 1.0. Adam uses moment decay rates of 0.9 and 0.999 and the reference learning rate, 2e-6. SOAP uses the same decay rates, refreshes its rotation every 10 updates, and uses 4e-6. Muon uses momentum 0.95, scales its update to the size of an AdamW update, and uses 1.2e-5.

Also change two definitions in 2.7:

- **Held-out pass@1** → "**Held-out success.** After every 16 rounds, each run answers every held-out math and puzzle item 16 times. Held-out success (pass@1) is the mean success over these answers: the chance that one sampled answer is correct."
- **Gradient alignment** → "**Gradient alignment** is the cosine between the math and puzzle gradients. We measure it on the raw gradients and after the optimizer's transform, the rescaling that the optimizer applies before the update. A cosine near −1 means conflict; near 0 means no relation."

**R4 — Section 3 (replaces lines 177–204; 515 words)**

> ## 3. How large is run-to-run noise?
>
> Every comparison in this study rests on one question: how much do two runs differ when only chance differs? Two seeds per condition cannot answer this well, so we trained a direct control.
>
> **The repeat.** We ran one Adam math-only run a second time, with the same seed, items, code and GPU type. Only GPU nondeterminism differs: a GPU does not always add numbers in the same order, and sampling amplifies the tiny differences. We call the second copy **the repeat**.
>
> The repeat is ahead of its original in every 16-round block, by 1.2 to 7.7 points. Its mean lead in math training success grows with the horizon:
>
> - 3.98 points over rounds 1–64;
> - 4.62 points over rounds 1–96;
> - 4.85 points over rounds 1–128.
>
> On held-out math, the difference ranges from −1.8 to +4.3 points across evaluations. On common-panel math at round 128, it is 6.4 points. The copies also differ in answer length. At round 128, the repeat truncates 5% of its held-out math answers and the original truncates 22%.
>
> A bootstrap interval over rounds puts the repeat's lead at 3.74 to 6.24 points. It excludes zero, although only GPU nondeterminism differs. Our bootstrap intervals, over rounds and over held-out items, capture only round-to-round and item-to-item variation. They omit GPU nondeterminism and seed variation. An interval that excludes zero is therefore no evidence of an effect here, and we do not use these intervals to judge effects.
>
> **The noise rule.** We call the repeat's difference for a given measure and horizon the **noise gap**. A single-seed effect is **beyond noise** only if it exceeds the noise gap. We call it "a little beyond noise" below twice the gap, and "about twice the noise gap" near twice the gap. For held-out math, we use the largest gap at any evaluation (4.3 points). For a single 16-round block, and for stall depths, we use 7.7 points.
>
> **Puzzle noise.** The repeat trains no puzzles, so it gives no noise gap for puzzles. A different event gave one:
>
> - One SOAP separate-state run had to restart from round 1 after the storage failure.
> - Both attempts had the same seed, items, settings and item schedule, and they matched in round 1.
> - Their code differed only in how checkpoints are saved, which does not change training.
> - In rounds 81–96, the attempts differ by only 2.6 points in math training success (33.9% against 36.5%).
> - In the same rounds, they differ by 26.9 points in puzzle training success (43.2% against 70.1%).
>
> GPU nondeterminism alone thus produced a 26.9-point difference in puzzle training success. We therefore make no noise judgement for single-seed differences in puzzle training success between two mixed runs. On held-out puzzles, shared-state runs exceed math-only runs by a larger margin: 12 points or more at round 64 and later.
>
> **One assumption.** The repeat is a single pair of Adam math-only runs. We assume that its noise gap also holds for SOAP, Muon and the mixed runs, but we do not know whether it does. A mean of two seeds is less noisy than one seed, but one repeat cannot measure how much less. We therefore judge single seeds, not seed means.

**R5 — New Section 4 (replaces the learning and stall parts of 4.1, 5.1 and 6.1, and 7.1; about 1,000 words with captions)**

> ## 4. Does puzzle training slow math learning?
>
> This section answers the first research question with the primary outcome, math training success. Figures 1–3 show the training curves. Table 1 and Figure 4 give the paired effects. Appendix A gives the outcomes of every run.
>
> | Horizon | Adam, seed 0 | Adam, seed 1 | SOAP, seed 0 | SOAP, seed 1 | Muon, seed 0 | Muon, seed 1 | Noise gap |
> |---|---|---|---|---|---|---|---|
> | Rounds 1–64 | −1.51 | **−5.92** | −1.76 | +0.38 | +2.87 | **+4.66** | 3.98 |
> | Rounds 1–96 | −2.39 | **−6.01** | −3.46 | +1.18 | **+5.60** | **+6.81** | 4.62 |
> | Rounds 1–128 | −3.03 | **−5.08** | −3.25 | +1.12 | **+7.04** | **+6.79** | 4.85 |
>
> *Table 1. Effect of puzzles on math training success (shared-state − math-only), in points. Bold values are a little beyond noise; all others are within noise. No effect reaches twice the noise gap.*
>
> [Figure 1]
>
> **Adam.** All Adam runs learn math steadily, from about 5% in rounds 1–16 to 24–40% in rounds 113–128 (Figure 1). The shared-state runs trail math-only on both seeds and at every horizon. Seed 0 is always within noise, and seed 1 is always a little beyond it. The direction thus agrees across seeds, but the size is not resolved. Meanwhile, shared-state puzzle training success rises from about 10% to 78–79%.
>
> The gap does not close in the same way on both seeds. Over the last three 16-round blocks, it grows from 2.3 to 6.5 points on seed 0 and shrinks from 4.5 to 0.9 points on seed 1. All these block gaps are within the 7.7-point single-block noise gap.
>
> [Figure 2]
>
> **SOAP.** SOAP reaches the highest math training success in the study: 41–44% in rounds 113–128 in every run (Figure 2). The two seeds disagree, and every effect of puzzles is within noise.
>
> - **Seed 0.** Math training success is lower with puzzles at every horizon. The gap opens and then closes: 8.1, 4.1 and 1.1 points in the last three 16-round blocks. The 8.1-point gap is a little beyond the single-block noise gap.
> - **Seed 1.** Math training success is higher with puzzles. The shared-state run leads math-only by 1.3 to 3.2 points in every block from round 49 to round 112. The two runs are equal in rounds 113–128.
>
> Shared-state puzzle training success reaches 84.2% (seed 0) and 64.6% (seed 1).
>
> [Figure 3]
>
> **Muon.** Muon behaves very differently (Figure 3). Its math-only runs improve for 32–48 rounds and then decline. Its shared-state runs climb higher, to a best 16-round block of 18–21%, and decline late. Its separate-state runs lose their math learning almost entirely (Section 8). We call this loss of math learning a **collapse**.
>
> Over rounds 1–128, puzzles go with faster Muon math learning on both seeds (+7.04 and +6.79 points), a little beyond noise. Over rounds 1–64, the seed-0 effect (+2.87) is still within noise. These effects are measured against a collapsing math-only reference, so they do not show that puzzles help (Section 7). Muon also learns the puzzles less well: shared-state puzzle training success reaches only 34.2% and 51.3% in rounds 113–128.
>
> **Stalls.** A stall is a period in which the shared-state run stops gaining and trails math-only (Section 2.7). For Adam, the stall rule flags both seeds. Seed 0 stalls from rounds 49, 65 and 113, at most 7.0 points deep, with a recovery in rounds 81–88. Seed 1 stalls from rounds 25, 41 and 73, 10.2 points deep, and recovers in rounds 89–96. Only the seed-1 depth exceeds the 7.7-point noise gap. The looser threshold pair also flags both seeds; the stricter pair flags seed 1 only. For SOAP, the rule flags one 7.2-point stall on seed 0 (rounds 73–88, recovery in rounds 97–104), which the other threshold pairs do not flag. It flags no stall for SOAP seed 1, or for the Muon shared-state runs, which stay ahead of math-only.
>
> [Figure 4]
>
> **Answer to the first question.** Of the six single-seed effects of puzzles over rounds 1–128, only three are beyond noise, each only a little: Adam seed 1 and both Muon seeds. The Muon effects rest on a collapsing reference. The pre-registered hypothesis was that Adam shared-state runs learn math more slowly. The data agree in direction on both seeds and at all three horizons, but do not establish the size. The seed means are −4.06 points for Adam, −1.07 for SOAP and +6.92 for Muon. For the reason given in Section 3, we do not judge them against the noise gap.

**R6 — New Section 5 (replaces 4.2, 5.2, 6.2 and 7.2; 741 words with caption)**

> ## 5. Held-out math and puzzles
>
> Training success uses the 64 items the model trains on. Held-out success uses 64 other items of the same kind that the model never trains on. The two measures do not agree.
>
> [Figure 5]
>
> **Adam and SOAP.** At round 128, held-out math success in all four shared-state pairs matches or exceeds math-only (Figure 5). Three of the four differences are beyond the 4.3-point noise gap:
>
> - **Adam seed 0:** 16.0% against 7.3% (+8.7 points, about twice the noise gap). The shared-state run also leads by 8.9 points at round 96. It leads a little beyond noise at rounds 64 (+4.8), 80 and 112.
> - **SOAP seed 0:** 15.4% against 8.4% (+7.0, a little beyond noise).
> - **SOAP seed 1:** 11.1% against 6.2% (+5.0, a little beyond noise). It also leads a little beyond noise at rounds 80 (+4.9), 96 (+4.4) and 112 (+6.4).
> - **Adam seed 1:** 10.4% against 10.2% (+0.2). In mid-training, this shared-state run was lower: −4.7 points at round 48 (a little beyond noise) and −3.3 points at round 64 (within noise).
>
> For Adam and for SOAP seed 0, the two measures therefore point in opposite directions. Math training success is lower with puzzles, but held-out math success is equal or higher. Two explanations are possible, and we have tested neither:
>
> - Puzzle training may improve general answer habits, such as format or length, that help on new items.
> - Math-only training may fit the training items more closely.
>
> Training success is the pre-registered primary outcome. We report both measures and do not choose between them.
>
> **Muon.** Muon improves held-out math only early:
>
> - Both math-only runs peak at round 16, at 8.0% and 7.6%.
> - They fall below the starting level of 4.1% from round 48 (seed 0) and round 64 (seed 1), and end at 1.6% and 1.3%.
> - The shared-state runs end at 3.8% and 2.0%.
>
> At round 16, the mixed runs are mostly below math-only. From round 48, shared-state seed 0 leads math-only by 2–3.5 points, and seed 1 stays within about 2 points. All these differences are within noise, except one: at round 16, the separate-state seed-0 run is 4.4 points below math-only.
>
> **Truncation.** Truncated answers score zero, so held-out success mixes skill with answer length. Answer length depends strongly on the training path, even within one seed.
>
> - At round 128, Adam truncates 21–23% of held-out math answers in the shared-state runs and 22–28% in the math-only runs. The repeat truncates only 5%.
> - At round 64, the Muon math-only and shared-state runs truncate 20–41%, against 2–21% for Adam and SOAP.
>
> Truncation alone does not explain Muon's low held-out math. In the Muon math-only runs, truncation peaks at 44–47%. For seed 0, it then falls from 44% at round 112 to 3% at round 128, yet held-out math does not recover.
>
> **Held-out puzzles.** Puzzle skill learned in training transfers to new puzzles. At round 128, held-out puzzle success reaches 39.6–52.0% in the Adam and SOAP shared-state runs, and 28.3–45.4% in their separate-state runs. The Adam math-only runs end at 3.2% and 4.4%, close to the 3.2% before training. The SOAP math-only runs stay between 1.2% and 6.7% at every evaluation. The Muon shared-state runs peak at 26.2% and 38.5% but end at 15.0% and 20.9%.
>
> **Common panel.** The common panel tests unscreened, easier items. Before training, the model scores 13.3% on panel math and 3.7% on panel puzzles. At round 128, shared-state panel math is 2.1–8.8 points above math-only for Adam and SOAP. Only Adam seed 0 and SOAP seed 1 (+8.8 each) exceed the 6.4-point panel noise gap, and only a little. With puzzle training, panel puzzle success rises to 20–27% for Adam and SOAP [author: name the runs; see Q3]. The Muon shared-state seed-0 run falls to 3.5% panel math at round 128.
>
> **Optimizer levels.** Adam and SOAP raise held-out math from 4.1% to 6.2–16.0% at round 128. Muon gains early and then loses the gain. Three limits apply to this comparison. The learning rates match policy drift, not reward. SOAP runs below matched drift, yet reaches held-out math as high as Adam's. And the length limit acts unequally across optimizers.

The separate-state held-out results move to Section 8 (R9).

**R7 — New Section 6 Mechanisms (replaces the alignment, clipping, update-size and signal parts of 4.1, 5.1 and 6.1, and 7.3; about 1,100 words with captions)**

> ## 6. Mechanisms
>
> We now return to the four possible sources of interference.
>
> ### 6.1 Gradient conflict: no evidence
>
> For every optimizer, the cosine between the math and puzzle gradients stays close to zero, before and after the optimizer's transform (Figure 6). For Adam, it averages about 0.005 on the raw gradients and about 0.0004 after the transform. For SOAP, its run average after the transform is 0.0001 or less in size. For Muon, it is about 0.01 on the raw gradients.
>
> The test is weak, however. With 1.7 billion weights, near-zero cosines are expected even for related tasks. Whole-model cosines also cannot exclude conflict in a few layers or on a few updates.
>
> [Figure 6]
>
> ### 6.2 Shared clip: active, but not separated from the state
>
> The shared clip binds far more often with puzzles:
>
> - **Adam:** on 78.4% of shared-state updates, against 8.2% of math-only updates. On average, it scales the summed gradient by 0.64.
> - **SOAP:** on 60.7% against 11.9%.
> - **Muon:** on 51.0% against 5.3%.
>
> The puzzle gradient drives this. With separate clips, the math gradient alone binds on 15.0% (Adam), 10.5% (SOAP) and 2.6% (Muon) of updates. The puzzle gradient binds on 68.6%, 54.4% and 35.3%.
>
> This clipping may matter less than it seems. Adam and SOAP divide by the root of their second moment, so a constant scale on all gradients cancels out. The clip changes their update only when its scale varies from one update to the next. Our separate-state condition changes the state and the clip together, so it cannot tell the two apart.
>
> ### 6.3 Shared optimizer state: a large effect on update size, a small effect on learning
>
> [Figure 7]
>
> A shared state shrinks the Adam math update two- to three-fold (Figure 7). Its relative size moves in three phases:
>
> - **Rounds 1–8:** 0.51–0.68, well above √s (about 0.36).
> - **Rounds 9–64:** 0.35–0.48, against a prediction of 0.32–0.36, so 0.01–0.14 above it.
> - **Rounds 65–128:** 0.48–0.70. √s rises more slowly, to 0.35–0.53, so the gap grows to 0.09–0.25.
>
> The square-root prediction thus fits the middle of training, but not the start or the end. We have not analysed why.
>
> With separate states, the Adam math update is 0.91–1.22 of its math-only size, so separate states restore it, as predicted. SOAP shows the same pattern with less shrinkage: 0.51–0.80 with a shared state, 0.83–1.25 with separate states. We pre-registered the prediction for Adam only, so we make no √s comparison for SOAP.
>
> The prediction also assumed that a smaller math update means slower math learning. That link is weak:
>
> - A two- to three-fold smaller math update goes with only a few points less math training success.
> - Restoring the full update with separate states does not consistently restore math learning (Section 8).
> - Held-out math does not fall at all (Section 5).
>
> In these runs, the size of the math update alone does not set the speed of math learning. We have not tested why learning responds so weakly to update size.
>
> For Muon, the shared-state update cannot be split exactly by task, so its relative math update size is unknown. In the separate-state runs, the split is exact. There, the Muon math update stays at 0.86–1.06 of its math-only size through round 104, on both seeds. For seed 0, this holds even in rounds 65–104, when the run had no math gradient at all. Only in the last 24 rounds of seed 0 does it fall, to 0.86, 0.46 and 0.31.
>
> The separate-state Muon update is also larger overall, as we predicted before the runs. Each task's update is scaled to full size, and the two are added. In rounds 1–48, the total update size is about 0.10–0.11, against about 0.08 in the shared-state and math-only runs.
>
> ### 6.4 Learning signal: decisive for Muon only
>
> [Figure 8]
>
> Puzzles do not starve Adam or SOAP of math learning signal (Figure 8). Informative math groups rise in every run:
>
> - **Adam:** from 41–46% in rounds 1–16 to 55–66% in rounds 113–128.
> - **SOAP:** from 41–54% to 55–65%.
>
> The rise reflects learning: as items move away from zero success, more groups have mixed outcomes. By rounds 113–128, updates with no math gradient fall to 12–20% in the Adam math-only runs. They fall to 9–11% in the Adam shared-state runs, and to 16–17% in the SOAP math-only runs.
>
> Muon, in contrast, loses its math learning signal:
>
> - **Math-only runs.** Updates with no math gradient rise from 31% in rounds 1–16 to 88% (seed 0) and 55% (seed 1) in rounds 97–112. Over the same rounds, informative math groups fall from 41% to 6% and from 45% to 26%.
> - **Answer length in the math-only runs.** Truncation of math training answers rises from 2% in rounds 1–16 to 59% in rounds 97–112 (seed 0) and 48% in rounds 81–96 (seed 1).
> - **Shared-state runs.** They lose signal more slowly. Updates with no math gradient rise from 25–28% to 53–61% by rounds 113–128.
> - **Separate-state runs.** They lose it fastest. At their worst, 100% (seed 0) and 95% (seed 1) of updates have no math gradient.

**R8 — New Section 7 (replaces "Why does Muon lose its math learning?" and "What this means…" in 6.1; about 430 words)**

> ## 7. Why does Muon lose its math learning?
>
> We examined the training logs for the order of events in the Muon collapse. This analysis came after the results were known, so it is exploratory.
>
> **Is the Muon update smaller when there is no math signal?** No. Within each 16-round block, a Muon update with no math gradient is 0.97–1.07 times the size of an update with one. For Adam and SOAP, the ratio is 0.71–0.98. Because Muon scales every update to a fixed size, momentum from earlier updates moves the weights as far as a new gradient does. This matters late in Muon training, when up to 88–100% of updates have no math gradient. Pooled over whole runs, the ratios are closer: 0.87–1.00 for Muon, 0.82–0.89 for Adam and SOAP. But pooling mixes early and late rounds, so the per-block ratio is the fair comparison.
>
> **Do answers grow longer before or after the signal fades?** Before. In the Muon math-only runs, math answers grow by about 1,500–1,700 tokens from rounds 1–16 to rounds 17–32. They grow from 2,604 to 4,095 tokens on seed 0, and from 2,463 to 4,144 tokens on seed 1. Over the same rounds, the share of updates with no math gradient changes by only +7 and −8 points.
>
> Across 8-round blocks, neither measure clearly predicts a later rise in the other, under any optimizer. But the two measures move differently by optimizer:
>
> - In the Muon runs, they rise together (rank correlation 0.37–0.92).
> - In the Adam and SOAP math-only runs, they move in opposite directions (−0.75 to −0.18).
>
> Adam answers also get longer, but Adam math success rises, so its share of updates without a math gradient falls.
>
> The data fit this order of events:
>
> 1. Muon answers get longer early.
> 2. Truncated answers score zero, so more math groups are all wrong, and fewer updates carry a math gradient.
> 3. When the signal is gone, Muon still moves the weights at full size, with no math gradient to correct the direction.
>
> The data do not show why Muon answers get longer early. The fixed update size alone cannot be the cause, because Muon updates are full size from the start, also while the math signal is strong. These are correlations over 16 blocks per run, not proof of a cause. A test needs new runs: for example, Muon at a lower learning rate, or Muon that skips the update when the math gradient is zero.
>
> **What this means for the effect of puzzles.** Two untested explanations fit the positive Muon effect. First, in a shared-state run, the puzzle gradient still moves the weights when the math gradient is zero. Second, the math-only reference may be so degraded that almost any change looks like help. Either way, the result does not show that puzzles help math.

**R9 — New Section 8 (replaces the "Separate states" paragraphs of 4.1, 5.1 and 6.1, and 7.4; about 560 words)**

> ## 8. Do separate optimizer states help?
>
> Separate states were meant to test whether the shared optimizer state causes the slowdown. They restore the size of the math update for Adam and SOAP (Section 6.3). But they give no consistent answer for math learning.
>
> **Adam.**
>
> - **Seed 1.** Separate states are 5.62 points above shared-state over rounds 1–128 (+6.82 over rounds 1–96), a little beyond noise. This run is level with math-only (+0.53).
> - **Seed 0.** Separate states are 1.11 points below shared-state and 4.14 points below math-only, both within noise. The stall rule flags this run against math-only from round 89, 12.9 points deep, with no recovery by round 128.
>
> The seeds disagree, so we cannot say that separate states remove the slowdown. On held-out math at round 128, the separate-state runs differ from math-only by +1.8 and −1.6 points, within noise.
>
> **SOAP.**
>
> - **Seed 0.** Separate states are 4.83 points above shared-state over rounds 1–128, just within the 4.85-point noise gap. Over rounds 1–96, the same comparison (+5.59) was a little beyond noise. This run is close to math-only (+1.57).
> - **Seed 1.** Separate states make no difference: −1.03 points against shared-state, +0.09 against math-only.
>
> The rule flags no stall in either SOAP separate-state run. On held-out math at round 128, the separate-state runs are +4.0 and +2.7 points above math-only, within noise. The seed-0 run is a little beyond noise at rounds 48, 80, 96 (+6.1) and 112.
>
> **Muon.** Both Muon separate-state runs collapse:
>
> - **Seed 0** falls to 2.7% math training success in rounds 49–64, and to 0% from round 65 to round 112. Its share of truncated math answers rises from 16% in rounds 33–48 to 58%, then to 85–95%. At round 128, it scores 0.0% on held-out math, with 99% of answers truncated.
> - **Seed 1** falls through 9.9%, 5.3%, 2.1% and 0.9% in the four blocks of rounds 49–112, then reaches 2.3% in rounds 113–128. From round 81, 55–79% of its math answers are truncated. At round 128, it scores 0.7% on held-out math, with 42% truncated.
>
> Separate states are thus 10.17 and 9.18 points below shared-state over rounds 1–128. That is about twice the noise gap for seed 0, and a little beyond noise for seed 1. But both runs are close to math-only (−3.12 and −2.39 points, within noise), which also collapses. The stall rule flags both against math-only: from round 57 (8.8 points deep) and from round 81 (8.4 points deep). This collapse resembles the math-only collapse, but starts earlier. The negative effect of separate states may therefore reflect the collapse, not a cost of separate states as such.
>
> **Puzzles.** In all six pairs, puzzle success is lower with separate states than with a shared state. This holds on training puzzles in rounds 113–128 and on held-out puzzles at round 128 (Appendix A). Given the puzzle noise (Section 3), we do not judge these differences one by one. One of them may itself be noise. In rounds 81–96, the first attempt of the SOAP separate-state seed-1 run scored 70.1% in puzzle training success, above the shared-state run's 58.5%.
>
> We therefore treat the separate-state condition as exploratory.

**R10 — New Section 9 Cost (replaces 4.3, 5.3, 6.3 and 7.5; about 300 words with caption)**

> ## 9. Cost
>
> A mixed round samples twice as many answers as a math-only round. Puzzle answers are shorter than math answers: about 1,200–1,400 tokens against 3,200–3,700 in the Adam shared-state runs. A shared-state round therefore takes only 1.2–1.7 times as long as a math-only round for Adam. It takes 1.6–2.3 times as long for SOAP, and 1.2–1.4 times for Muon.
>
> Answer length explains most of the other differences:
>
> - **SOAP.** We have not analysed why the SOAP ratio is larger. Its puzzle answers vary widely, from 739 to 2,252 tokens on average across its two shared-state runs.
> - **Muon.** Muon math answers are the longest, about 4,000–5,000 tokens in the math-only runs. Muon shared-state puzzle answers average about 2,200–2,400 tokens, 1.6–2 times as long as Adam's.
> - **Muon separate-state.** These runs cost the most (42.0–48.2 GPU-hours each), because most of their math answers reach the length limit.
>
> For Adam and SOAP, separate states cost about as much as a shared state.
>
> [Figure 9]
>
> At an equal number of generated tokens, math-only runs reach higher math training success, because mixed runs spend part of their tokens on puzzles (Figure 9). The mixed runs buy a large puzzle skill with this extra compute.
>
> Checkpoints with weights, optimizer states and diagnostic buffers took about 20–126 GB per run. The separate-state SOAP runs, which keep two full SOAP states, needed the most. Phase A used 586.2 GPU-hours for training and held-out evaluation, including the SGD runs. Appendix A gives the cost of each run.

**R11 — Section 10 Phase B (replaces Section 8; about 560 words)**

> ## 10. Phase B: thinking mode (screening only)
>
> Phase B was designed to test whether the Phase A results hold in thinking mode. Thinking makes answers much longer and changes which items are hard. This could change the learning signal, the role of truncation and the size of any interference.
>
> Phase B kept the Phase A design: the same model, 19 runs, optimizers, learning rates and item-selection rule. Two settings changed:
>
> - **Length limit: 30,720 tokens.** We chose it before screening, from pilot runs on development items only. At 16,384 tokens, 44% of pilot math answers were truncated. At 30,720 tokens, 4.2% were (1.2% for puzzles). Pilot math answers averaged about 15,600 tokens, about eight times as long as in Phase A. This limit, plus a prompt of at most 2,048 tokens, fits the model's 32,768-token context.
> - **Training length: 80 rounds.** Longer answers make each round several times more expensive. The forecast for Phase B at 80 rounds, including screening, was about 3,300–5,500 GPU-hours, against 586 for all of Phase A. The learning rate is constant, so rounds 1–80 follow the Phase A schedule exactly. Phase B results would therefore compare directly with rounds 1–80 of Phase A.
>
> Because thinking changes which items are hard, every Phase B item needed a fresh screen. Puzzle difficulty levels were also chosen again on development items.
>
> **What was completed.** Phase B screened most of its items with the Phase A rule (Section 2.3):
>
> - **Puzzles: complete.** 1,443 items (597 training, 846 held-out), 68,176 answers, 0.36% truncated.
> - **Math: mostly complete.** 1,590 of 1,804 candidate items (671 of 769 training, 919 of 1,035 held-out), 61,632 answers. Of these, 4.5% were truncated, close to the pilot's 4.2%; the truncated answers are concentrated in a few items.
> - **Reserve pool: started.** One math training bin was projected to run short, so screening of a reserve pool began, as the pre-registered rule requires. We screened 53 of its 463 items (1,360 answers, 3.9% truncated).
>
> [old Table 11 unchanged, renumbered Table 2; rename the row "Math, training (with expansion pool)" to "Math, training (with reserve pool)"; caption: "Table 2. Phase B eligible items by number of successes k in 64 answers. The k = 0 counts precede the grader check of zero-success items, which can only lower them."]
>
> **What the screening shows.** With thinking mode on and a 30,720-token limit, truncation is low. Hard items are plentiful: every item set has far more k = 0 items than it needs. The scarce bin is k = 5, the items the model solves 5 times in 64. Three of the four item sets filled it. Math training reached 8 of 10, including one item from the reserve pool.
>
> **What was not done.** The compute cluster was taken offline, and all jobs were stopped. The following steps did not happen:
>
> 1. finishing the math screen and filling the last training bin;
> 2. the grader check of zero-success items;
> 3. final item selection and fresh baseline sampling;
> 4. all 19 training runs and their evaluations.
>
> **This report therefore makes no claim about thinking mode.** The screening data, with every sampled answer, are kept for later use (Appendix C).

The 8.4 detail "by further expansion or, failing that, by moving its slots to the neighbouring bin" is a procedure, not a finding. If you want to keep it, put it after step 1.

**R12 — Section 11 Conclusions.** Keep the old Section 9 with these edits:

- Item 1: replace "against a degraded reference" with "against a collapsing reference".
- Item 2: replace "the loss of math signal dominates" with "the loss of math learning signal dominates".
- Item 3: replace "gain math signal" with "gain math learning signal".
- Last paragraph: replace "to measure them" with "to measure such effects".
- Drop the opening "We return to the four research questions." The numbered questions already say it.

**R13 — Section 12 Limitations and open work (replaces 4.4, 5.4, 6.4, 10 and 11; about 450 words)**

> ## 12. Limitations and open work
>
> - **Few seeds, one noise reference.** Each condition has two seeds, and our intervals include neither seed variation nor GPU nondeterminism. The noise standard rests on one pair of Adam math-only runs; we assume it holds elsewhere. It does not measure puzzle noise, which one restart shows can be large.
> - **Resumed runs.** Resumed runs used full fp32 checkpoints with their optimizer state. Because of GPU nondeterminism, a resumed run follows the same distribution as the original, not the same path.
> - **Length limit.** Truncation changes at different rates for each optimizer and run, so held-out success mixes skill and answer length.
> - **Learning rates.** Each optimizer has one rate, matched by policy drift. SOAP moves the model about seven times less than Adam, and its next rate was unstable. Muon runs one grid step below a rate that was unstable in the pilots, and its math-only collapse resembles that instability. We tested no other rates, schedules or Muon variants.
> - **Design.** The separate-state condition changes the optimizer state and the clip together. Without puzzle-only runs, we cannot say whether math slows puzzle learning.
> - **Mechanism tests.** The square-root test uses one learning rate and two seeds, and applies to Adam only; √s is not defined in SOAP's rotated coordinates. All diagnostics are whole-model values, and single layers are not analysed.
> - **Scope.** All results are for Qwen3-1.7B with thinking mode off. No setting was tuned on held-out items.
>
> **Work not done.** Phase B stopped before training. Phases C and D (Qwen3-4B) were cancelled, and SGD was dropped mid-study (Appendix B). We ran no puzzle-only runs and no further seeds. We ran no repeats for SOAP, Muon or the mixed conditions, and no new runs to test the Muon collapse.
>
> **Analyses the existing logs allow.** These logs exist but were not analysed:
>
> - Gradient replays of the separate-state runs under all four combinations of shared or separate state and clip. These would separate the state from the clip.
> - Replay updates that attribute the Muon update to each task. These would give the Muon shared-state math update size.
> - Gradient sums for 30 layer groups, for every update of every run.
> - The overlaps between failed runs and their restarts, which could improve the noise estimate.
> - Per-update policy drift, answer entropy, and a finite-change check of the update direction.
> - Per-answer lengths, which would allow a finer test of the Muon order of events.

**R14 — Appendix A, Outcomes and cost per run.** Put Tables 1, 4 and 7 into one Table A1 with an Optimizer column.

- For Muon, write the math column as "start → end (best X)", e.g. "7.1 → 6.6 (best 9.5)".
- Caption: "*Table A1. Outcomes per run, in %. Training success is the mean over a 16-round block; 'best' is the best 16-round block. The Muon separate-state seed-0 run has one correct math answer in rounds 113–128 (0.05%).*"
- Keep the old Table A1 as Table A2, with its caption unchanged.

**R15 — Appendices B and C.**

- **Appendix B.** Replace the bullets with one paragraph: "One shared-state run is complete; its held-out math fell from 5.4% at round 16 to 1.0% at round 128, and its held-out puzzle success rose to 32.9%. The math-only run stopped at round 111; by round 96, 75% of its held-out math answers were truncated. A second shared-state run has 80 usable rounds."
- **Appendix C.** Apply C17. Turn the data bullets into one sentence: "They include per-update logs with per-layer gradient sums for 30 layer groups (28 decoder layers, the shared embedding and output layer, and the final normalisation layer); per-group rewards, held-out evaluations, item schedules and run-start records; every Phase B screening answer with its status, token count and text; and the candidate item pools with their assignment to item sets." In the build paragraph, replace "Muon collapse check (Section 6.1)" with "Muon order-of-events analysis (Section 7)".

---

## Task 3. The 25 worst sentences, rewritten

Rewrites 1–4, 13–16 and 18–25 are already part of blocks R1–R9. I list them so you can apply them on their own if you keep the current structure.

1. **L7.** "We train Qwen3-1.7B with GRPO, a reinforcement-learning method, on hard math problems. We ask whether adding hard, unrelated logic puzzles to the same training makes math learning slower, through which mechanism, and whether…" → "We test this concern on Qwen3-1.7B, trained with GRPO on hard math problems. We ask whether adding hard, unrelated logic puzzles slows math learning, through which mechanism, and whether the answer depends on the optimizer: Adam, SOAP or Muon."
2. **L17.** "…so the copies differ only by GPU nondeterminism. Even so, the second copy is 4.85 points higher in math training success over rounds 1–128, and up to 4.3 points different on held-out math." → "GPU nondeterminism alone made the copies differ by 4.85 points in math training success over rounds 1–128, and by up to 4.3 points in held-out math success."
3. **L23.** "**Muon: puzzles go with faster math learning (+7.04 and +6.79 points), a little beyond noise.** But the Muon math-only runs stop improving after 32–48 rounds and lose most of their learning signal. Against this degraded reference, the result does not show that puzzles help." → "**Muon: puzzles go with faster math learning** (+7.04 and +6.79 points, a little beyond noise). But the Muon math-only runs collapse after 32–48 rounds. Against this degraded reference, the result does not show that puzzles help."
4. **L25.** "In rounds 9–64, the math part of the update is 0.35–0.48 of its math-only size; the pre-registered square-root prediction gives 0.32–0.36. Later, the two move apart." → "In rounds 9–64, the math update is 0.35–0.48 of its math-only size; the pre-registered prediction is 0.32–0.36. Before and after this period, the two diverge." The old text says "Later" only, but rounds 1–8 diverge too.
5. **L50.** "Let **s** be the math share of the second moment. If puzzles raise the second moment by a factor 1/s, the math update shrinks by the factor **√s**." → "Let **s** be the math share of the shared second moment. Puzzles then raise the second moment by the factor 1/s. Because Adam divides by its square root, the math update shrinks by the factor **√s**."
6. **L50, last sentence.** "We pre-registered this square-root prediction for Adam before training." → "We pre-registered this **square-root prediction** for Adam: we fixed it in writing before training." This defines "pre-registered" where it first appears.
7. **L99.** "To measure difficulty, we screen each candidate item: the starting model samples up to 64 answers, stopping early at the sixth success. … An item is eligible when it has all 64 answers and k ≤ 5…" → "To measure difficulty, we **screen** each candidate item. The starting model samples up to 64 answers and stops early at the sixth success. … An item is **eligible** when all 64 answers were sampled and k ≤ 5, a success rate of at most 7.8%."
8. **L101.** "From the eligible items, a seeded random draw selects 64 items per split. The draw aims for 11, 11, 11, 11, 10 and 10 items with k = 0, 1, 2, 3, 4 and 5." → "A seeded random draw then selects 64 eligible items for each item set. It aims for 11 items each with k = 0 to 3, and 10 items each with k = 4 and 5."
9. **L124.** "Each went on from a full fp32 checkpoint with its optimizer state, or restarted from round 1. A round that ran twice counts once, from its second run." → "Each either resumed from a full fp32 checkpoint with its optimizer state, or restarted from round 1. When a round ran twice, we keep only its second run."
10. **L152.** "Short pilot runs on training items measured policy drift: how much each optimizer changes the model's output probabilities on a fixed set of probe answers. For each optimizer, we chose the stable rate whose drift…" → "Instead, we matched **policy drift**: how much an optimizer changes the model's output probabilities on a fixed set of probe answers. Short pilot runs on training items measured it. For each optimizer, we took the stable rate whose drift was closest to that of Adam at 2e-6."
11. **L167.** "In a shared-state run, we split the update exactly into a math part and a puzzle part, using diagnostic copies of the first moment that do not change training. The split is exact for Adam and SOAP, but for Muon only on…" → "In a shared-state run, we split each update into a math part and a puzzle part. Diagnostic copies of the first moment, which do not affect training, make this split exact for Adam and SOAP. For Muon, the split is exact only on the 18% of weights that use AdamW."
12. **L173.** "…trails math-only by at least 5 points in both. … **Recovery** is the first block after the first stall with a gap below 5 points." → "…trails math-only by at least 5 points in each block. … **Recovery** is the first block, after the first stall, in which the gap falls below 5 points."
13. **L196.** "It excludes zero, yet nothing but chance differs. An interval that excludes zero is thus not evidence of an effect here." → "It excludes zero, although only GPU nondeterminism differs. In this study, an interval that excludes zero is therefore no evidence of an effect."
14. **L198.** "We say 'a little larger' when it is less than twice the gap, and 'about twice' near twice the gap." → "We call it 'a little beyond noise' below twice the gap, and 'about twice the noise gap' near twice the gap." Then use only these phrases everywhere.
15. **L202.** "The differences between puzzle-trained and math-only runs on held-out puzzles are of another order: 12 points or more at round 64 and later." → "On held-out puzzles, shared-state runs exceed math-only runs by a larger margin: 12 points or more at round 64 and later." This also fixes a scope error (Q1).
16. **L244.** "In rounds 81–96, 97–112 and 113–128, shared-state trails math-only by 2.3, 3.5 and 6.5 points on seed 0, and by 4.5, 3.6 and 0.9 points on seed 1." → "Over the last three 16-round blocks, the gap grows from 2.3 to 6.5 points on seed 0 and shrinks from 4.5 to 0.9 points on seed 1."
17. **L246.** "Updates with no math gradient become rare by rounds 113–128: 12–20% of updates…" → "By rounds 113–128, updates with no math gradient fall to 12–20% in the math-only runs and 9–11% in the shared-state runs." "Rare" overstates 12–20%; the starting level was 25–33%.
18. **L272.** "More important is what the shrinkage does *not* do. The math update is two to three times smaller with puzzles, yet math training success is only a few points lower." → "The prediction also assumed that a smaller math update means slower math learning. That link is weak: a two- to three-fold smaller math update goes with only a few points less math training success."
19. **L360.** "Shared-state seed 1 is ahead of math-only in every 16-round block from rounds 49 to 112 (by 1.3 to 3.2 points), and equal in rounds 113–128." → "On seed 1, the shared-state run leads math-only by 1.3 to 3.2 points in every block from round 49 to round 112. The two runs are equal in rounds 113–128."
20. **L406.** "A weak or missing gradient thus still produces a full-size step, driven by momentum. This property turns out to dominate the Muon results." → "A weak or missing gradient thus still produces a full-size update, driven by momentum. This property dominates the Muon results."
21. **L454.** "(Pooled over whole runs, the ratios are closer: … The pooled ratio mixes early and late rounds, so the per-block ratio is the fair comparison.)" → "Pooled over whole runs, the ratios are closer: 0.87–1.00 for Muon, 0.82–0.89 for Adam and SOAP. But pooling mixes early and late rounds, so the per-block ratio is the fair comparison." This removes the parentheses.
22. **L456.** "Across 8-round blocks, neither measure clearly predicts a later rise in the other, in Muon or in Adam and SOAP. But in Muon runs the two rise together (rank correlation 0.37–0.92), while in the Adam and SOAP math-only runs they move in opposite directions (−0.75 to −0.18)." → "Across 8-round blocks, neither measure clearly predicts a later rise in the other, under any optimizer. But the two measures move together in the Muon runs (rank correlation 0.37–0.92). In the Adam and SOAP math-only runs, they move in opposite directions (−0.75 to −0.18)."
23. **L541.** "On held-out items, puzzles go with no loss at round 128: held-out math is higher with puzzles by more than the noise for Adam seed 0, SOAP seed 0 and SOAP seed 1. At round 96, …" → "For Adam and for SOAP seed 0, the two measures point in opposite directions. Math training success is lower with puzzles, but held-out math success is equal or higher." The per-pair details then sit in one list (R6).
24. **L545.** "With puzzles, panel puzzle success rises to 20–27% for Adam and SOAP." → "In the [shared-state / mixed] runs, panel puzzle success rises to 20–27% for Adam and SOAP." The author must say which (Q3).
25. **L567.** "Only Adam seed 1 gains beyond noise (+5.62 points over shared-state). SOAP seed 0 gains +4.83, just below the gap. Both Muon runs lose beyond noise, because they collapse. In all six pairs, puzzle success with separate states is lower…" → Split into the per-optimizer paragraphs of R9. Each sentence then carries one verdict, and "because they collapse" becomes the stated hedge "may therefore reflect the collapse". The old wording claims a cause that Section 6.1 itself treats as uncertain.

Also fix these sentences:

- **L582.** "The owner set 80 rounds to fit the budget and the time." This is an administrative detail. Delete it (R11).
- **L591.** "The math screen ran in 24 parallel parts. Seventeen finished and seven stopped part-way." → Keep this in Section 12 only if needed. R11 drops it, because the 1,590 of 1,804 count already says the screen is incomplete.

---

## Task 4. Figures

**Internal codes.** The rendered PNGs contain no "HR" or "HRsep" labels; those codes exist only inside `figures.py`. The figures do contain short labels that the report never defines:

| Figure | Undefined label |
|---|---|
| Figure 9 (paired effects) | "interference", "intervention", "residual", "all shared rounds", "seed mean (bar; colour = window)" |
| Figure 3 (mechanism) | "pre-step transform", "fallback (AdamW) tensors only", "steps with clipping" |
| Figure 4 (update size) | "√(math share of 2nd moment), Adam" |
| Figures 1, 7, 8, 10 (curves) | in-image footnote "Vertical tick: last valid round of a run" |

The captions below define each of these.

**The repeat is in no figure.** `figures.py` draws only runs named `A-{opt}-{cond}-s{seed}` and never the `-rep` run. The math-only seed-0 line in the cost figure ends at about 53M tokens, which matches the original (414,664 tokens/round × 128), not the repeat (about 43M). The captions of the Adam curves, held-out and cost figures should say "The repeat is not shown."

**Legibility.** All ten PNGs are legible at 200 dpi. The smallest text is the in-image footnotes (7.5 pt) and the Muon "fallback" note in the mechanism figure (7 pt). Both are readable but small. In the mechanism figure, one early SOAP point (about −0.0019) sets the scale of the SOAP middle panel. It is legible, but it squeezes the other points; the caption warns that the y-scales differ.

**Citations.** Old Figures 1, 7, 8 and 9 are never cited in the running text; only their image lines name them. The replacement text cites every figure.

Each entry below gives the old number → new number (Task 5 order). It then lists the checks against criteria (a)–(d) and the new caption.

**Old Fig 1 → new Fig 1 (`curves_adam.png`).**
- (a) Legible.
- (b) The old caption says "Thick lines show 8-round trailing means". This is wrong: the figure has three line weights, and the thickest is the seed mean.
- (c) "Trail math-only … for most of training" matches; the orange line is below blue from about round 25.
- (d) Needed.
- Caption: *"Figure 1. Adam: math training success (top) and puzzle training success (bottom, mixed runs only) per round. Faint lines: single rounds. Dashed (seed 0) and dotted (seed 1) lines: 8-round trailing means. Thick solid lines: seed mean, smoothed the same way. The repeat is not shown. Shared-state runs (orange) trail math-only (blue) on math for most of training, while their puzzle training success rises to about 80%."*

**Old Fig 7 → new Fig 2 (`curves_soap.png`).**
- (a)–(c) Match.
- (d) Needed.
- Caption: *"Figure 2. SOAP, drawn as in Figure 1. The three conditions stay close on math; shared-state seed 0 (dashed orange) dips below math-only in rounds 81–96. Puzzle training success differs widely between runs."*

**Old Fig 8 → new Fig 3 (`curves_muon.png`).**
- (a)–(c) Match.
- (d) Needed.
- Caption: *"Figure 3. Muon, drawn as in Figure 1. Math-only runs (blue) stop improving after about 40 rounds and then decline. Separate-state runs (green) fall to near zero after about round 48. Shared-state runs (orange) stay highest on math."*

**Old Fig 9 → new Fig 4 (`paired_effects.png`).**
- (a) Legible. The legend says "colour = window", but the markers are grey shades.
- (b) The old caption defines neither the x-labels nor the legend's "all shared rounds".
- (c) The bars show seed means, which the text says it does not judge. Values match Tables 2, 5 and 8 (e.g. Adam seed 1 at rounds 1–64 is −5.92; Muon seed 0 effect of separate states at rounds 1–128 is −10.17).
- (d) Needed. It is now the only place that shows every comparison at every horizon.
- Caption: *"Figure 4. All paired effects on math training success, in points. The x-axis uses short names: 'interference' is the effect of puzzles (shared-state − math-only); 'intervention' is the effect of separate states (separate-state − shared-state); 'residual' is the remaining effect (separate-state − math-only). Marker shade gives the horizon: light grey for rounds 1–64, dark grey for rounds 1–96, black for rounds 1–128 ('all shared rounds'). Circles show seed 0, squares seed 1, and horizontal bars the seed mean, which we do not judge (Section 3). Error bars are 95% bootstrap intervals over rounds. They omit GPU nondeterminism and seed variation, so they understate the uncertainty; compare each effect with the noise gap of about 4–5 points instead. Values below zero mean slower math learning in the first-named condition."*

**Old Fig 5 → new Fig 5 (`heldout.png`).**
- (a) Legible.
- (b) The old caption says "Muon improves it only up to round 16". The data disagree. Muon shared-state seed 1 peaks at round 32 (6.7%; `heldout.json`). Muon separate-state seed 0 never rises above the 4.1% starting level (3.6% at round 16).
- (c) The text values match `heldout.json`: Adam seed 0 is +8.7 at round 128 and +4.8 at round 64; SOAP seed 1 is +4.9, +4.4 and +6.4 at rounds 80, 96 and 112.
- (d) Needed.
- Caption: *"Figure 5. Held-out evaluation every 16 rounds. Top: held-out math success (pass@1). Middle: held-out puzzle success. Bottom: share of held-out math answers truncated at the length limit. The star and dotted line mark the starting model. The repeat is not shown. Adam and SOAP improve held-out math over training. In Muon, held-out math rises at most briefly, up to round 16–32, and then falls below the starting level."*

**Old Fig 3 → new Fig 6 (`mechanism.png`).**
- (a) Legible, but the y-scales differ between panels.
- (b) The old caption does not say that the Muon post-transform cosine covers only the AdamW weights, or that the math-only runs appear only in the bottom row.
- (c) The text says the SOAP post-transform cosine is "0.0001 or less in size". One plotted block (shared-state seed 1, rounds 1–8) is about −0.0019, so the text must mean the run average. Say so ("its run average"; R7 does). The text "about 0.005 / 0.0004" for Adam is consistent as an average; single blocks reach 0.035 raw and 0.005 after the transform.
- (d) Needed.
- Caption: *"Figure 6. Gradient alignment and clipping per 8-round block. Top: cosine between the raw math and puzzle gradients in the mixed runs. Middle: the same cosine after the optimizer's transform (axis label 'pre-step transform'); for Muon, only on the 18% of weights that it updates with AdamW ('fallback tensors'). Bottom: share of updates in which the clip binds ('steps with clipping'); for separate-state runs, the clip on the math gradient alone. The y-scales differ between panels; every cosine stays below 0.07 in size. The clip binds far more often when math and puzzles share it."*

**Old Fig 4 → new Fig 7 (`norm_ratio.png`).**
- (a) Legible.
- (b) The old caption does not say why Muon is absent, or that the black crosses come in one line per seed.
- (c) All quoted ranges match the plot: Adam shared-state 0.51–0.68, then 0.35–0.48, then 0.48–0.70; √s 0.32–0.36 rising to about 0.53; SOAP 0.51–0.80 and 0.83–1.25; Adam separate-state 0.91–1.22.
- (d) Needed.
- Caption: *"Figure 7. Relative math update size per 8-round block: the size of the math part of the update, divided by the update size of the paired math-only run (1 = no shrinkage). Black crosses show the square-root prediction √s for Adam, one line per seed (legend: 'math share of 2nd moment'). Muon is not shown, because its update can be split by task on only 18% of the weights. Adam shared-state runs (orange) fall close to the prediction by round 9, stay there until round 64, and rise above it later. SOAP shared-state runs shrink less. Separate-state runs (green) stay near 1."*

**Old Fig 2 → new Fig 8 (`signal.png`).**
- (a)–(b) Match.
- (c) "Become rare" overstates the data (Task 3, item 17). The block values match `signal.json`: Muon math-only seed 1 is 55% with no math gradient and 26% informative in rounds 97–112.
- (d) Needed.
- Caption: *"Figure 8. Math learning signal per 16-round block. Top: share of updates with no math gradient. Bottom: share of informative math groups; the dash-dot line marks the 41% expected from the starting model. Adam and SOAP gain signal as they learn. Muon loses it, fastest in the separate-state runs."*

**Old Fig 6 → new Fig 9 (`cost_tokens_adam.png`).**
- (a)–(c) Match.
- (d) Useful but optional: it supports one sentence. Keep it, or move it to Appendix A to save space.
- Caption: *"Figure 9. Adam: math training success (8-round trailing mean) against the number of tokens generated before each round, for math and puzzles together. The repeat is not shown. At equal token counts, math-only runs (blue) lead on math."*

**Old Fig 10 → new Fig 10 (`curves_sgd.png`).**
- (a) Legible. The in-image footnote lists the missing runs.
- (b)–(c) Match Appendix B: the math-only tick is at round 111, and the shared-state seed-1 tick is at round 80.
- (d) Fine in the appendix.
- Caption: *"Figure 10. SGD with momentum (exploratory), drawn as in Figure 1. A vertical tick marks the last round of an incomplete run. Only three runs exist: math-only seed 0 (to round 111), shared-state seed 0 (complete) and shared-state seed 1 (to round 80)."*

---

## Task 5. Structure

**What is wrong with the current order.** Sections 4, 5 and 6 repeat one template per optimizer: Learning, Signal, Alignment, Weight movement, Stalls, Separate states, Generalization, Cost, Limitations. Section 7 then restates the same findings across optimizers. The Conclusions restate them a fourth time after the Summary. This causes three problems:

- Most of the 11,700 words and 13 tables come from this repetition.
- The three-optimizer figures (signal, mechanism, update size, held-out) are first cited inside the Adam section, so the reader meets SOAP and Muon panels before those optimizers are introduced.
- Limitations are spread over five places.

**Proposed order: by research question.**

| New section | Content | Comes from |
|---|---|---|
| Summary | R1 | Summary |
| 1 Introduction | unchanged, light edits | 1 |
| 2 Methods | R2, R3, edits in 2.7 | 2 |
| 3 How large is run-to-run noise? | R4 (absorbs 2.7 "Intervals") | 3 |
| 4 Does puzzle training slow math learning? | Table 1 and Figures 1–4; per-optimizer paragraphs; stalls; answer to RQ1 | learning parts of 4.1, 5.1, 6.1; 7.1; Tables 2, 5, 8, 10 |
| 5 Held-out math and puzzles | Figure 5; truncation; common panel; optimizer levels | 4.2, 5.2, 6.2, 7.2 |
| 6 Mechanisms (6.1 conflict, 6.2 clip, 6.3 shared state and √s, 6.4 learning signal) | Figures 6–8 | mechanism parts of 4.1, 5.1, 6.1; 7.3 |
| 7 Why does Muon lose its math learning? (exploratory) | order-of-events analysis | 6.1 |
| 8 Do separate optimizer states help? | RQ4, including separate-state held-out results | separate-state parts of 4.1, 4.2, 5.1, 5.2, 6.1; 7.4 |
| 9 Cost | Figure 9 | 4.3, 5.3, 6.3, 7.5 |
| 10 Phase B (screening only) | Table 2 | 8 |
| 11 Conclusions | answers RQ1–RQ4 and the lesson about noise | 9 |
| 12 Limitations and open work | merged | 4.4, 5.4, 6.4, 10, 11 |
| App. A Outcomes and cost per run | Table A1 (Tables 1, 4, 7 merged), Table A2 (old A1) | 4.1, 5.1, 6.1, App. A |
| App. B SGD; App. C Reproducibility | trimmed | App. B, C |

**Why this order works.** Sections 4–8 follow research questions 1–4 in order, so each finding is stated once. Section 3 has to come before Section 4, because every verdict depends on it. Muon gets its own short Section 7, because its story (collapse, not interference) differs from Adam's and SOAP's. Phase B stays before the Conclusions, which therefore cover only Phase A.

**Renumbering.**

- Figures: 1 Adam curves, 2 SOAP curves, 3 Muon curves, 4 paired effects, 5 held-out, 6 mechanism, 7 update size, 8 signal, 9 cost, 10 SGD.
- Tables: 1 effect of puzzles (new), 2 Phase B bins, A1 outcomes, A2 cost.
- Section cross-references: "Section 6.1" in Appendix C becomes Section 7; "Section 7.2" (L384) is gone; "Section 8" in 1.4 becomes Section 10; "Sections 2–7" in 1.4 becomes "Sections 3–9".

---

## Queries for the author (possible factual issues; I changed no number)

- **Q1. A claim that is too broad (L202).** The report says held-out puzzle gaps between "puzzle-trained" and math-only runs are "12 points or more at round 64 and later". This holds for every shared-state run and for the Adam and SOAP separate-state runs. It does not hold for Muon separate-state. Seed 0 is +7.5 points at round 64 and +4.6 at round 128 (11.1 vs 3.6; 7.4 vs 2.8). Seed 1 is +10.2 at round 128. Source: `heldout.json`. R4 restricts the claim to shared-state runs.
- **Q2. Stall depths and the noise gap.** Stall depths are measured on 8-round blocks (`analysis.py` `stall_summary`). The report judges them against the 7.7-point gap of 16-round blocks. Shorter blocks are noisier, so this comparison is lenient. Consider saying so in Section 3 or Section 12.
- **Q3. Which runs (L545).** "With puzzles, panel puzzle success rises to 20–27% for Adam and SOAP". Does this cover shared-state runs only, or all mixed runs?
- **Q4. Old Figure 5 caption.** The Muon held-out peak is at round 32 for shared-state seed 1, not round 16 (see Task 4). The new caption fixes this.
- **Q5. An observation the report does not mention (not a requested change).** In old Figure 3 (bottom left), the math-clip binding rate of Adam separate-state seed 0 rises from about 10% to about 50% in rounds 89–112. This is the same period as its 12.9-point stall.
