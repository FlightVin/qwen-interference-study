
---

# Follow-up appendices (study 02, 2026-11-24)

These four appendices report a follow-up study, `Nov-23-2026-02-vineeth-modal-interference-r128` ("study 02"), run
on 2026-11-23 and 2026-11-24 at the owner's instruction. They are named Follow-up Appendix A to D so that they do
not clash with Appendices A to D above. The body of this report is unchanged, except one paragraph in Section 1 and
dated notes in Sections 6, 7 and 10. Every rule below was written in study 02's `artifacts/DECISIONS.md` before the
run it judges. The protocol is the same as in this report: Qwen3-1.7B, GRPO, AdamW with fp32 state, the same
hyperparameters, data order and sampling seeds, A100-80GB, per-round and W&B logging. Study 02 used no new seeds
from scratch, no new companion and no new Adam variant. Only seeds 2 and 3 were continued, so every comparison has
two seeds.

## Follow-up Appendix A. The larger held-out set and the round-64 re-evaluation

**Question.** Section 6 found no measurable held-out slowdown or repair with 32 held-out problems. With about 300
held-out problems, is either visible at round 64?

**Pre-set rule (D3, written before any evaluation on the large set).** For each seed, take the pass@1 difference in
points on the large set (8 attempts per problem). Δ is the mean over seeds 2 and 3. The standard error combines the
spread between seeds, fixed in advance at σ_seed = 1.75 points from this report's five seeds, and the spread over
problems from a paired bootstrap (10,000 draws): SE = √(σ_seed²/2 + SE_prob²). The verdict is **present** if
Δ ≥ 1.5 points, the 95% interval excludes zero and both seeds are positive; **against** if the interval is below
zero; **not detected** if it includes zero; **unresolved** otherwise. With two seeds, the smallest gap this design
detects with 80% power is about 3.7 points. A sensitivity line uses σ_seed = 3 points. A stop rule (D4) ended the
study at step 1 only if both gaps were "present".

**Result.** Both gaps are **not detected** at round 64. Both seeds are positive for both gaps, in the direction of
the hypothesis, but the gaps are about 1.3 and 1.6 points, well below the 3.7 points that two seeds can detect.

| Comparison, round 64 (pass@1 points) | Seed 2 | Seed 3 | Mean Δ | 95% interval (D3) | Verdict | Problems only (these two runs) |
|---|---|---|---|---|---|---|
| hard math alone − shared state (slowdown) | +1.16 | +1.41 | +1.29 | [−1.29, +3.86] | not detected | [+0.42, +2.14] |
| separate states − shared state (repair) | +1.54 | +1.74 | +1.64 | [−0.94, +4.22] | not detected | [+0.75, +2.53] |
| separate states − hard math alone | +0.37 | +0.33 | +0.35 | [−2.27, +2.98] | not detected | [−0.66, +1.35] |

The interval that resamples only problems excludes zero for the slowdown and the repair. That statement is about
these two pairs of training runs: on unseen problems they differ by 1–2 points in the hypothesised direction. It is
not a statement about training runs in general, which needs the seed term. The σ_seed = 3 line gives the same
verdicts.

**Evidence.**

*The large held-out set.* It has 301 Omni-MATH problems from the same source as the 32 training problems. All have
1–8 correct of 128 base-model attempts (0.8–6.3%) and at most 10% truncated attempts. The set contains this report's
32 held-out problems, 174 problems from the earlier screening that were in the band, and 95 problems from a new
screening. A problem is excluded if it is a training problem, or if half or more of its 8-word sequences occur in a
training problem or a MATH-500 check problem (D1, D2). The band is wider than the earlier 2–4 of 128 because that band
had only 118 problems in 1,780, and a new source would cost about $0.50 per accepted problem. A hand check of 20
graded base answers found no grading fault, and a scan of all 10,240 new screening attempts found no wrong grade of an
answer equal to the gold answer after normalisation. Fresh base-model pass@1 on the old 32 problems (2.34%) and on
the other 269 (2.28%) is the same (difference 95% interval [−1.97, +1.64]), so the two groups have the same
difficulty. SHA-256 of the problem list: `dce8620f…beeb4b`.

*Pass@1 at round 64 (points).* Base model 2.28. Hard math alone 4.19 / 5.36, shared state 3.03 / 3.94, separate states
4.57 / 5.69 (seed 2 / seed 3). All setups are within about 3.5 points of the base model.

<img src="figures/appx-a-heldout-slowdown.png" alt="Figure A.1" width="70%">

*Figure A.1. Held-out slowdown, hard math alone minus shared state, on the 301-problem set. Grey points: seeds 2
(square) and 3 (triangle). Black: mean of the two seeds with its 95% interval under rule D3. At round 64 both seeds
are positive; at rounds 96 and 128 (Follow-up Appendix B) seed 2 is negative. Every interval includes zero.*

<img src="figures/appx-a-heldout-repair.png" alt="Figure A.2" width="70%">

*Figure A.2. Held-out repair, separate states minus shared state, drawn as in Figure A.1. Every interval includes
zero.*

## Follow-up Appendix B. The extension to round 128

**Question.** Section 6 suggested that a longer horizon might show a held-out effect. Do the slowdown and the repair
appear on unseen problems at rounds 96 and 128 (HX)? Does the training-set gap grow from rounds 49–64 to rounds
113–128 (HG)?

**Pre-set rules.** The held-out comparisons use D3 (Follow-up Appendix A) at rounds 96 and 128. HG had no numeric
rule; it is reported as a description. Each continuation started from the round-64 checkpoint of this report
(weights and Adam state, SHA-256 verified on the Volume) and had to pass an exact-resume check on its first round:
the data schedule equals the record for rounds 1–64, the likelihood probes equal the round-64 record (relative
difference below 10⁻³), and the optimizer step is 256.

**Result.**
- **Held-out (HX): not detected at both rounds, and against the hypothesis in seed 2.** In seed 2 the shared-state
  run scores above both hard math alone and separate states at rounds 96 and 128. Seed 3 keeps the hypothesised
  order at round 128. The seeds disagree in sign, so any held-out effect is smaller than the spread between seeds.
- **Training-set gap (HG): it does not grow. The slowdown gap shrinks in both seeds.** From rounds 49–64 to rounds
  113–128, hard math alone minus shared state falls from +10.8 to −3.8 points in seed 2 and from +14.8 to +9.8 in
  seed 3. Separate states minus shared state falls from +14.4 to −0.5 in seed 2 and rises from +10.0 to +11.8 in
  seed 3.
- **The step cut stays.** The shared state's hard-math step stays at 0.33–0.58 of the step of hard math alone in
  every block of rounds 65–128, in both seeds. In seed 2 this cut no longer goes with slower training success.

| Comparison (pass@1 points) | Round | Seed 2 | Seed 3 | Mean Δ | 95% interval (D3) | Verdict | Problems only |
|---|---|---|---|---|---|---|---|
| slowdown (hard alone − shared) | 96 | −2.66 | +0.00 | −1.33 | [−3.95, +1.29] | not detected | [−2.29, −0.35] |
| slowdown | 128 | −4.65 | +1.83 | −1.41 | [−4.08, +1.26] | not detected | [−2.49, −0.31] |
| repair (separate − shared) | 96 | −3.24 | +1.12 | −1.06 | [−3.68, +1.56] | not detected | [−2.04, −0.06] |
| repair | 128 | −3.41 | +2.91 | −0.25 | [−2.95, +2.45] | not detected | [−1.41, +0.93] |
| separate − hard alone | 96 | −0.58 | +1.12 | +0.27 | [−2.38, +2.92] | not detected | [−0.79, +1.33] |
| separate − hard alone | 128 | +1.25 | +1.08 | +1.16 | [−1.56, +3.88] | not detected | [−0.02, +2.41] |

The σ_seed = 3 line gives "not detected" everywhere. The problems-only intervals of the slowdown exclude zero on the
negative side at both rounds: for these two pairs of runs, the shared state is ahead on unseen problems after round
64. This comes from seed 2 alone.

**Evidence.**

*Exact resume.* Every first resumed round passed the check: likelihood difference 0.0, schedule equal to the record,
optimizer step 256. Four runs were stopped by their time limit, and one run restarted after a container loss; each
was continued from its last checkpoint (Follow-up Appendix D), and each continuation passed the same check at its first round (rounds 97, 105, 113, 129).

*Training success.* Figures B.1 and B.2 show hard-math training success per 8-round block for each seed.

<img src="figures/appx-b-train-success-s2.png" alt="Figure B.1" width="70%">

*Figure B.1. Seed 2: hard-math training success per 8-round block, rounds 1–128. Rounds 1–64 are this report's runs;
rounds 65–128 continue them. After round 64 the shared-state run (orange) catches up with hard math alone (blue),
which stays near 15–20%, and with separate states (green) by about round 100. The rescue run (yellow) is in Follow-up
Appendix C.*

<img src="figures/appx-b-train-success-s3.png" alt="Figure B.2" width="70%">

*Figure B.2. Seed 3, drawn as in Figure B.1. Hard math alone and separate states reach 31–36%; the shared state rises
to about 24% but stays below them through round 128.*

<img src="figures/appx-b-train-gap.png" alt="Figure B.3" width="70%">

*Figure B.3. The training-set slowdown, hard math alone minus shared state, per 8-round block. In seed 2 it falls
below zero after round 88; in seed 3 it stays positive but shrinks after round 96.*

| Training gap, block mean (points) | Seed | Rounds 49–64 | Rounds 113–128 | Change |
|---|---|---|---|---|
| hard alone − shared | 2 | +10.84 | −3.81 | −14.65 |
| hard alone − shared | 3 | +14.84 | +9.77 | −5.08 |
| separate − shared | 2 | +14.36 | −0.49 | −14.84 |
| separate − shared | 3 | +9.96 | +11.82 | +1.86 |

*Why the gap shrinks is not tested.* In seed 2, hard math alone stops improving after about round 50 while the
shared-state run keeps improving at its smaller step. This report found that learning here is carried by a few
problems that take off at random times (Section 4.6), so two seeds cannot separate a general effect from these runs'
histories.

*Truncation.* The share of held-out answers cut at the 8,192-token limit grows with training: 0.4–15.6% at round 64,
1.4–27.6% at round 96 and 6.4–40.2% at round 128 (Figure B.4). Separate states truncate most. A cut answer counts as
wrong, so pass@1 is a lower bound on what the longer answers contain. This is exploratory and is not part of any
rule.

<img src="figures/appx-b-truncation.png" alt="Figure B.4" width="80%">

*Figure B.4. Share of held-out answers cut at 8,192 tokens, per run and evaluation round.*

## Follow-up Appendix C. The rescue run

**Question.** Is the damage of the shared state reversible? Take the shared-state run at round 64 and continue it
with separate Adam states, both started as copies of the shared first and second moments. If its hard-math step and
its training-success gain match hard math alone at the same success level, the slowdown is a pure step-size effect.
If it stays slow with a full-size step, low success has become its own obstacle (HR).

**Pre-set rule (D5, written before the rescue runs).** Per seed, with block success placed at the block midpoints
and interpolated linearly:
1. s0 is the shared-state run's block success in rounds 57–64.
2. t* is the first round at which hard math alone reaches s0.
3. Gains over 64 rounds: rescue G_r = b_rescue(124.5) − s0; hard alone at the same level G_h = b_h(t* + 64) − s0;
   shared state continued G_u = b_u(124.5) − s0.
4. R is the rescue's per-gradient hard step over rounds 73–128 divided by that of hard math alone over its matched
   window, rounds t* + 12.5 to t* + 67.5.
5. Verdict: **step not full-size (rule not applicable)** if R < 0.7; **pure step-size effect** if R ≥ 0.7 and
   G_r ≥ G_h − 4; **low success is its own obstacle** if R ≥ 0.7, G_r < G_h − 4 and G_r ≤ G_u + 4; **partial
   recovery** otherwise.

Rounds 65–72 are reported on their own, in case of a short-lived effect of the switch.

**Result. The rule does not apply in either seed: the hard-math step did not return to full size.** R is 0.47 in
seed 2 and 0.61 in seed 3, below 0.7. The question of the rescue (step size against low success) is therefore not
answered. In training success the rescue is not above the shared state continued unchanged (Figure C.2).

| Seed | s0 | t* | G_r (rescue) | G_h (hard alone) | G_u (shared continued) | R | Verdict |
|---|---|---|---|---|---|---|---|
| 2 | 5.66 | 29.8 | +14.06 | +9.96 | +18.95 | 0.47 | step not full-size |
| 3 | 7.81 | 24.5 | +13.09 | +21.20 | +16.41 | 0.61 | step not full-size |

**Evidence.**

*Start check.* Both rescue runs passed the exact-resume check at round 65 (likelihood difference 0.0, schedule equal
to the record, optimizer step 256). Both new Adam states were copies of the shared state.

*Rounds 65–72.* There is no short-lived effect in either direction. Hard-math training success was 10.6 / 9.2% for
the rescue, against 8.0 / 11.1% for the shared state continued and 20.5 / 19.1% for separate states (seed 2 / seed
3). The rescue's step was 0.51 / 0.69 of hard math alone. Easy-puzzle success stayed at 91.4 / 92.0%, against 94.7 /
89.7% for the shared state in rounds 57–64.

<img src="figures/appx-c-step-ratio.png" alt="Figure C.1" width="70%">

*Figure C.1. Hard-math step per gradient-carrying step, divided by that of hard math alone in the same block (mean of
seeds 2 and 3). Separate states (green) stay near 1. The shared state (orange) stays near 0.4. The rescue (yellow)
starts at about 0.6 and rises slowly, to 0.53 (seed 2) and 0.86 (seed 3) in rounds 121–128. The dotted line is the
0.7 threshold of rule D5.*

<img src="figures/appx-c-rescue-success.png" alt="Figure C.2" width="70%">

*Figure C.2. Hard-math training success of the rescue (yellow, stars) and of the shared state continued unchanged
(orange, squares), seed 2 (solid) and seed 3 (dashed), from rounds 57–64. The rescue does not pull ahead of the
shared state in either seed.*

*A likely reason, not tested.* Both separate states start as copies of the shared second moment, which the easy
puzzles' larger gradients dominate. With β2 = 0.999 that average forgets with a time constant of about 1,000
optimizer steps, and rounds 65–128 are only 256 steps. So the hard-math state keeps most of the puzzles' large
divisor, and its step recovers slowly. This agrees with Section 4.8 (with β2 = 0.999 the divisor is close to a
whole-run average). A rescue that resets the hard-math second moment, or starts it from hard-math gradients only,
would test this. That is a new Adam variant, which study 02 excluded.

*Held-out, secondary (D3 at round 128, D12).* All three comparisons are **not detected**. The
rescue minus the shared state continued is −1.20 points (seed 2 −0.79, seed 3 −1.62; 95% interval [−3.80, +1.39]).
The rescue minus hard math alone is +0.21 (+3.86, −3.45; [−2.40, +2.82]), and the rescue minus separate states is
−0.96 (+2.62, −4.53; [−3.63, +1.72]). Rescue pass@1 is 7.35 / 3.90 points, with 16.2 / 1.6% of answers truncated.
Like the training-set result, the held-out result gives no sign that the switch to separate states helped.

## Follow-up Appendix D. Cost, deviations and what remains open

**Cost.** Study 02 cost $171.35 by the harness estimate (run time × list price; container start-up, image builds
and storage are not included). The budget was $140, raised by the owner to $185 before step 3 (D9). The forecast
before any run was $99 expected and $142 worst case (D6).

| Part | Jobs | Cost (USD) |
|---|---|---|
| Step 1: screening for the large set (incl. $11.1 for the hung job) | `s02-hx-screen` | 14.47 |
| Step 1: round-64 large-set evaluations | `s02-hx64-s{2,3}` | 9.03 |
| Step 2: six training continuations, rounds 65–128 | `s02-x128-*` (11 jobs) | 87.73 |
| Step 2: large-set evaluations at rounds 96 and 128 | `s02-hx128-s{2,3}` (4 jobs) | 32.27 |
| Step 3: two rescue runs | `s02-rescue-s{2,3}` | 24.09 |
| Step 3: rescue large-set evaluation, round 128 | `s02-hx-rescue` | 3.65 |
| Tests, hashing, W&B export (CPU) | `s02-tests`, `s02-*-hashes`, `s02-wbx-*` | 0.11 |
| **Total (estimate)** | | **171.35** |

Modal's own metered cost for the study was $171.70 at 23:00 EST on 2026-11-24 (it lags by up to an hour). Storage
on the Volume is not included; the checkpoints were deleted after the laptop copy was verified.

The overrun against the forecast has three causes:
- **Slower late rounds.** Rounds 65–128 took 140–200 s each, against 135–148 s measured early in this report's runs,
  because answers grow longer. Large-set evaluations took 19–55 minutes per model at rounds 96 and 128, against 23–30 minutes at
  round 64.
- **Time limits set too short.** Four training runs and two evaluation jobs were stopped by their time limit and
  continued from their last checkpoint. The rounds after that checkpoint and the start-up were paid twice, about $5
  in all.
- **One hung screening job.** The answer grader called a symbolic simplification without a time limit and hung for
  2.5 hours ($11.1). A 10-second limit was added to the extra exact numeric check that follows Math-Verify; if that
  check times out, Math-Verify's verdict stands.

**Deviations from the instruction.**
1. *Eligible problems and band (D1, D2).* "No overlap with any screening problem" was read as "never trained on and not
   a near-duplicate"; base-model screening alone does not make a problem seen. The band was widened from 2–4 to 1–8
   correct of 128. The literal readings needed a new problem source.
2. *Continuations.* Runs stopped by a time limit were continued from their last 8-round checkpoint, not run in one
   job. Every continuation passed the exact-resume check, so the computation is the same as one uninterrupted run.
   W&B therefore holds two versions of 11 rounds (done after the last checkpoint, then redone; 7 of them differ); the analysis
   uses the per-round log, which holds each round once.
3. *Rescue held-out evaluation.* The rescue was evaluated on the large set at round 128 only, not also at round 96,
   to keep the reserve (D10–D12).
4. *Budget.* Raised from $140 to $185 by the owner for step 3 (D9).

**What remains open.**
1. **Held-out effect.** Two seeds cannot detect a gap below about 3.7 points, and the observed gaps are 0–2 points
   with seeds that disagree in sign after round 64. The seed spread dominates; more seeds, not more problems or more
   attempts, would help most. With σ_seed = 1.75, about 9 seeds would detect a 2-point gap.
2. **Why the training gap shrinks.** In seed 2 the shared state catches up while its step stays cut. Whether this is
   a general late-training effect or these runs' history needs more seeds.
3. **Reversibility.** The rescue did not restore the step, so whether the slowdown is a pure step-size effect is
   still open. A rescue that resets the hard-math second moment would answer it.
4. **Truncation.** Up to 40% of held-out answers hit the 8,192-token limit at round 128, so held-out pass@1 at late
   rounds partly measures answer length.
