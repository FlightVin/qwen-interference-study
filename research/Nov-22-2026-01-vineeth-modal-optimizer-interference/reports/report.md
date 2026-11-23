# Report — study s01: does Adam's shared state make word puzzles slow hard math under GRPO?

Status: **final draft of 2026-11-23 13:40 EST**, after the final audit (F32) and all re-evaluations (F33, F34).
Every number comes from `artifacts/FINDINGS.md` (F-numbers) or `reports/tables/`; every claim states its seeds.
"Exploratory" means one seed or a rule chosen after seeing the data; "confirmed" means the pre-set test of
PROJECT.md section 2 was met. Where the pre-set rule and the numbers disagree, both are reported and the rule's
verdict stands.

## 1. Answer in brief

**Two measures of learning, and what was tested.** *Training success* is the reward on the 32 hard problems the
model trains on, each revisited every 8 rounds: it measures fit to those problems. *Held-out pass@1* is measured on 32
unseen hard problems of the same source; at the end every final model was re-evaluated with 64 attempts per problem
(F33). Every pre-set hypothesis test (H1–H7, PROJECT.md section 2) was defined on update size and on training success.
Held-out performance was supporting evidence with no pass or fail rule, so the held-out result neither confirms nor
refutes the mechanism. The held-out comparison and its power are given below the list.

1. **The slowdown is real on the training problems.** With easy word puzzles, hard-math training success in rounds
   33–48 was 3.6–5.9% against 9.7–14.5% for hard math alone, in all five seeds (gap 6.1–8.6 points; 9.2–14.8 in
   rounds 49–64, seeds 2–4). On held-out problems the slowdown is not measurable at 48–64 rounds (below).
   (F14, F18, F24, F30, F33)
2. **The mechanism is the one proposed: Adam's shared divisor cuts the hard task's step.** The hard part of each
   update in the joint run was 0.13–0.38 of its size alone; per real-gradient step 0.21–0.26 (D2). This follows the
   law *hard step ≈ solo step × √(hard share)* within a factor of 2 in 87 of 90 shared-state blocks across old and new
   runs and three companions (section 9). Pre-set H1: confirmed in seeds 2 and 4 (follow-up seed 5 too); seeds 3 and
   6 miss only through an artifact of the first Adam step. (H1; F14, F16, D23, F29, F32)
3. **The step cut alone is enough to stall learning.** Hard math alone, with its learning rate cut each round to the
   joint run's hard step, stalled like the joint run (within 1.2 points, three runs, two seeds). Pre-set test met in
   seed 3; seed 2 agrees but fails the per-block validity check. Hard success here sits near a floor, so this shows the
   cut is sufficient for a stall, not that nothing else acts. (H2; F21, F26, F27)
4. **Hard learning is sensitive to a smaller step on real-gradient steps.** Per real-gradient step, cuts to 0.21–0.50
   of hard-alone stalled learning (u, yoked, lr × ½); keeping it at 0.95 while skipping zero-gradient steps did not;
   doubling it gained nothing and cost 9 points of MATH-500. One seed for the dose runs. (F19, F25, F28, D2;
   exploratory)
5. **Separate Adam states restore the hard step in every seed and training-set learning on average; the pre-set
   test is undecided.**
   - Step restored: 0.86–1.07 of hard-alone per real-gradient step, all five seeds (D2).
   - Training success, rounds 33–48, means over seeds 2–6: separate states 13.1%, alone 11.9%, shared 4.6%; recovery
     of the gap 2.19, 1.02, 0.33, 1.33, 1.13 (F30). Same picture at the final weights: +9.6 points over the shared
     state (F33).
   - Held-out: there was no measurable held-out deficit to repair (below).
   - Pre-set H3 (seeds 2–4): **undecided**. Its success component is met (2 of 3 seeds), but its validity check fails
     in seeds 2 and 3, and so does its puzzle condition: easy-puzzle training success 7–8 points below puzzles-only
     training (held-out puzzles within 5 points or above). (F32)
6. **Seed 4, where separate states did not recover, looks like chance (exploratory).** Its hard step was restored
   and its informative groups were as frequent as hard-alone's. The problem it was starting to learn was hit by a
   gradient spike from one wrong answer's token (a property of the loss that hit hard-alone runs too) and regressed.
   That event explains 16 of the 51-answer gap; the rest is spread over problems. (F31, D6)
7. **With hard puzzles the same mechanism acts, more weakly.** The hard puzzles cut the hard step less (R ≈ 0.3, per
   real-gradient step 0.29–0.36) and slowed hard math less (3.9 and 5.8 points); separate states restored the step
   (0.95–1.00). Re-evaluated at round 48 with many attempts, separate states score +8.6 points above the shared state
   on the training problems (mean of 2 seeds, interval [+4.0, +14.1]) and +0.3 on held-out problems ([−0.9, +1.7]).
   The "never solved" premise was false: the hard puzzles were learned from 9% to about 55%. Pre-set H5 undecided.
   (H5; F13, F22, F34)

**Held-out problems: what the study shows and what it does not.** Final weights, 32 held-out problems × 64
attempts, five seeds (`reports/tables/heldout.md`, F33). Pass@1 differences in points:

| comparison | per seed (s2, s3, s4, s5, s6) | mean | 95% interval, problems resampled | 95% interval, seeds then problems |
|---|---|---|---|---|
| hard alone − shared state (the slowdown) | −0.2, −0.0, +3.4, +3.5, −0.1 | +1.30 | [+0.58, +2.08] | [−0.30, +3.13] |
| separate states − shared state (the repair) | +0.7, +0.1, −2.0, +3.7, +1.1 | +0.72 | [−0.02, +1.50] | [−1.02, +2.57] |
| same models, training problems: hard alone − shared | +6.2, +15.5, +9.5, +9.2, +8.1 | +9.69 | [+5.31, +14.61] | [+5.59, +14.51] |
| same models, training problems: separate − shared | +12.9, +8.8, −2.3, +15.8, +13.0 | +9.63 | [+5.47, +14.12] | [+2.83, +15.72] |

- *Reading.* On held-out problems the slowdown itself is not measurable at 48–64 rounds: hard alone exceeds the
  shared state by +1.3 points on average, in 2 of 5 seeds. There was therefore no held-out deficit for separate
  states to repair, and their +0.7 points is neither a repair nor a failure to repair.
- *Power.* With 32 problems, 64 attempts per problem and 5 seeds, the smallest difference this comparison detects
  with 80% power (two-sided α = 0.05) is about 1.1 points when problems are the unit, and 2.5–3.4 points when seeds
  are treated as a random factor. Effects the size of the training-set gaps (~10 points) would have been seen
  clearly; effects of 1–2 points, the size observed, cannot be told apart from none. Attempt sampling contributes an
  SE of 0.28–0.30 of the 0.39–0.40 total, so more attempts alone would help little; more problems and more seeds would
  help more.
- *Limit.* The interference and its repair are established on the problems the model trains on. Whether they matter
  for generalization to unseen problems is open.
- *What would settle it (future work).* A longer horizon: the midway report of the main study saw held-out differences
  at 128 rounds (owner, §15), against 48–64 here. More held-out problems (hundreds, so that a 1-point difference
  is detectable). More seeds (the seed-to-seed spread dominates the uncertainty).

**North star, plainly.**
- *Easy puzzles — met for training-set performance.* Adam's shared state slows hard math on the problems it trains
  on: it cuts the hard step about four- to five-fold, and that cut alone reproduces the stall. Separate optimizer
  states give the full step back, keep the puzzles learning (somewhat below puzzles-only training), and over five
  seeds bring training-set learning to the level of hard math alone. Beside this: in seed 4 separate states did not
  recover (item 6), and the pre-set H3 rule is undecided because its validity check and puzzle condition fail in seeds
  2 and 3 (F32). *Not shown for held-out performance:* at 48–64 rounds neither the slowdown nor its repair is
  measurable on unseen problems (above).
- *Hard puzzles.* The same mechanism, weaker: cut to about 0.3, slowdown 4–6 points in on-policy training success;
  separate states restore the step and lift training-problem performance by +8.6 points (two seeds, re-evaluated);
  on held-out problems +0.3 points, not measurable. Pre-set H5 undecided.
- *Credit.* Separate per-task optimizer states are AdaTask's method (section 10); what is new here is the measured
  mechanism and law in GRPO post-training of a language model.

## 2. The question and the account

In the main study, easy word puzzles trained together with hard math slowed GRPO learning on the math while the two
tasks' gradients were perpendicular. The account: Adam divides each weight's step by the running size of that
weight's gradients. With one shared state, that size includes the puzzles' larger gradients (2–3 against ~0.5 before
clipping), so the hard task's step shrinks by about √(hard share). Separate Adam states per task should remove the
cut. PROJECT.md section 2 turns this into seven tests (H1–H7), each with a decisive update-size test and a supporting
success test.

## 3. Method

Qwen3-1.7B (pinned revision), GRPO, 4 hard problems + 4 puzzles × 16 attempts per round, 4 optimizer steps per round,
AdamW lr 2e-6 (β 0.9/0.999), global gradient-norm clip 1.0, loss divided by 32 in every run, 48 rounds (64 for `h`,
`u`, `usep` and the yoked runs; owner, 2026-11-22). All Adam state fp32 (F10). One A100-80GB per run. Seeds 2, 3, 4
for the core (5, 6 as follow-up); 2 or 1 seed elsewhere. Code ported from phase 2 with exact per-task gradients and
an exact update split (IMPLEMENTATION-LOG); 26 unit tests, including the separate-state equivalence test, pass.
Deviations from PROJECT.md: one, found by the final audit and recorded late (D31). Modal assigned either of two
A100-80GB variants (PCIe, SXM4), and arms of one seed sometimes ran on different variants. At identical weights and
sampling seeds the two variants give bit-identical samples (10 of 10 pairs, `reports/tables/diagnostics.md` D7), so the
variant did not change the computation. Additions: rounds 49–64 (owner), `hyoked` to 64 rounds (D20), a
step-1-excluded view of R (D23, exploratory), follow-ups F-dose and F-core-more (D25, D26), owner-requested extensions
(held-out re-evaluation, seed-4 analysis, hard-puzzle re-evaluation; D27–D29), and the audit's diagnostics (F32).

## 4. Results per hypothesis

| # | Claim | Verdict | Seeds | Key numbers |
|---|---|---|---|---|
| H1 | hard step ≈ solo step × √(hard share) | **supported** (s2, s4); undecided s3 (step-1 artifact only). Follow-up: s5 supported, s6 undecided (same artifact) | 3 (+2) | R 0.13–0.38 per block; R/S within [½, 2] in 34 of 36 blocks of seeds 2–6 with step 1 excluded (misses: block 1 of s4 and s6, 2.46 and 2.47) |
| H2 | the step cut suffices | **supported** in the valid seed (s3, rounds 33–48); s2 consistent, formally invalid | 2 (3 runs) | yoked − u: −0.6 (s3), −0.9 and −1.2 (s2) |
| H3 | separate states remove the slowdown | **undecided** on both windows by the full pre-set rule: the success component is met on 33–48 (2 of 3 seeds) but the validity check fails in s2, s3 and the puzzle condition fails in s2, s3 (F32) | 3 (+2) | recovery 2.19 / 1.02 / 0.33 (33–48); 1.32 / 0.67 / −0.16 (49–64); follow-up 1.33, 1.13 |
| H4 | β2's memory keeps the cut | **undecided** (no late block by the pre-set rule) | 1 | β2 0.95 does not lift the cut; puzzles keep arriving |
| H5 | holds for a hard companion | **undecided** (each seed fails a different condition) | 2 | R(uh) ≈ 0.3; R(uhsep) 0.85–1.13; gaps 3.9, 5.8 |
| H6 | alone, Adam boosts a sparse task | **supported** on update size | 1 | update per arrival lower in 6/6 blocks; distance 0.70 × h |
| H7 | clipping and step sharing are not the cause | **supported** | 1 | R 0.11/0.22 (no clip), 0.20/0.37 (one group per step) |

Details: F14–F27. Figures: `reports/figures/J_hard_panels.png` (hard success per block, four comparisons),
`R_vs_S.png`, `U_hard.png`, `hard_share.png`, `heldout_pass1.png`.

## 5. Competing explanations (`reports/tables/competing.md`)

- **Behaviour.** In rounds 33–48 the shared-state runs give hard answers of 2.3–2.7k tokens; hard-alone runs vary more
  (2.0–4.7k) and separate-state runs are longest (3.1–4.3k; `diagnostics.md` D10). The yoked runs, with no puzzles,
  give the same short answers as `u`, so the puzzles do not teach them; they follow the small step (F21, F27). Long
  answers are truncated at 8,192 tokens and earn nothing: among non-truncated attempts usep's success rises to
  19.9/16.0/7.8/17.6/12.1% (raw 16.9/14.6/7.6/14.6/11.5) and h-s5's to 15.4% (raw 12.1); u is unchanged (≤ 1.2%
  truncated) (D1). The cap therefore penalises the arms that learn; the ordering of arms does not change.
- **Direct effect of puzzle updates on hard math.** The probe likelihood cannot answer this: it *falls* when hard math
  is learned (h seeds 2–6: −0.04 to −0.18 over 48 rounds, F12, D10), so puzzles-alone's −0.008 shows neither harm nor
  its absence. The valid evidence is behavioural and causal: hard math alone with the shared-state step size
  (`hyoked`) stalls like `u` (H2), and with separate states the puzzle updates are still applied in full yet hard
  learning matches hard-alone on average (F30). A small direct effect cannot be excluded.
- **Total step size.** Separate states take a ~1.4× larger total step (4.7–5.0 vs 3.3–3.9), but the puzzle part is
  nearly the same in `u` and `usep` (3.13–3.24 vs 3.15–3.69, rounds 1–48), so the extra total step is the restored
  hard step itself (audit). Separate states also clip each task separately; these runs cannot separate the clip from
  the state (F29).
- **Seed variation.** The noise floor N (largest seed spread among h, u, usep in rounds 33–48) is 9.3 points, set by
  `usep` (7.6–16.9%). h spans 9.7–14.5%. Take-off time of hard learning varies by seed. Sampling noise at identical
  weights: arms whose sampling batch differs (h vs u) already differ by up to 3 of 64 correct answers at round 1 (D7).
  Within-seed bootstraps over problems (audit, rounds 33–48): h − u > 0 in 5 of 5 seeds; usep − u > 0 in 4 of 5.

## 6. What the study teaches about optimizer coupling

*Draft.* (1) Under Adam, two tasks with perpendicular gradients are coupled through the shared per-weight divisor; the
task with the smaller gradients takes a step cut by about √(its share). (2) In sparse-reward GRPO on hard problems the
step on real-gradient steps sits near a threshold. Measured per real-gradient step against hard-alone (D2): 0.21–0.34
(u, hyoked) and 0.50 (lr × ½) stall learning; 0.95 (hevent) does not; 2.09 (lr × 2) gains nothing. One seed for the
dose runs; the main-study Related run (cut to ~0.45 in block sums) did not stall, so the threshold is not sharp. (3) The cut does not fade when the companion is mostly solved,
because a companion at 85–90% success still produces mixed groups in most steps (F17). (4) Removing the shared
divisor restores the step but not, in every seed, the learning: something else, or seed-to-seed take-off variance
larger than three seeds resolve, remains. With five seeds the second reading holds: usep's mean equals h's and the low
seed is explained by a chance event (F30, F31). (5) Learning in sparse-reward GRPO is carried by a few problems that
"take off"; which ones is random per run, so seed-to-seed spread is large and single-seed comparisons mislead.

## 7. Optimizer choices for GRPO, ranked

1. **Separate second moments per task (or per reward source)** — tested. Restores the hard step in every seed
   (per real-gradient step 0.86–1.07 of hard-alone, D2); restores training-set learning on average over five seeds
   (recovery ≥ 1 in 4 of 5); held-out: no measurable slowdown to repair at 48–64 rounds (section 1). Costs one extra Adam state (+13.8 GB here).
2. **Watch the effective step on real-gradient steps, not total movement** — tested (F19, F25, F28, one seed). A 2×
   smaller learning rate stalls hard learning; a 2× larger one gains nothing and costs general math; skipping
   zero-gradient steps (half the movement) does not stall it. The protocol's lr sits near the best value, so any
   mechanism that shrinks the step of one task (a shared divisor) pushes it into the stalled region.
3. **Clipping per task instead of one global clip** — tested as part of separate states; a global clip is not the cause
   (H7) and removing it makes the cut stronger.
4. **Shorter β2 memory** — tested (one seed): no benefit while the companion keeps producing gradients.
5. **Stepping only on arrivals** — tested (one seed): halves weight movement, learning about unchanged.
6. **Loss averaging (per-token mean)** — predicted only: it makes short answers produce larger gradients (puzzles 2–3 vs
   math ~0.5), which sets the share; changing it was out of scope.

## 8. Limits

Five seeds for the core (three for the pre-set tests, two follow-up), one or two elsewhere; no pooled test. 48–64
rounds. One model size (Qwen3-1.7B), two puzzle companions and one math companion (main study). The pre-set validity
checks were stricter than the run-to-run variation of hard-gradient arrivals, so H2 (seed 2) and H3 are "invalid" or
"undecided" by rule while the success numbers agree with the account; we report both and do not override the rule.
Probe likelihoods measure distance from the base model's answer style, not skill (F12). Training success is fit to
32 problems revisited every 8 rounds; the held-out re-evaluation (64 attempts, section 1) is the measure of ability.
Individual in-training evaluations at 8 attempts do rise above base (h-s4 9.8% at round 64, usep-s2 9.4% at round 40,
base 2.3%), but single evaluations are noisy. Answers longer than 8,192 tokens earn nothing, which penalises the arms
that learn most (D1). Hard success sits near a floor (base 2.3%; u, hyoked, hlr05 at 2–6%), so H2 shows that the cut is
sufficient for a stall, not that nothing else acts. Most analyses beyond the pre-set tests were chosen after seeing the
data and are exploratory (D2–D9 of `diagnostics.md`, the law offset, the seed-4 account). One deviation: GPU variants
(D31).

## 9. The quantitative law (owner instruction 2026-11-23, §13)

This section can be read on its own. Numbers come from `reports/tables/law.md` (built by `reports/build/law.py`
from the harvested round records and from `reports/old_runs/old_runs.json`); figure `reports/figures/law_R_vs_S.png`.

**The law.**   *hard step in a joint run ≈ hard step alone × √(hard share)*

- *Hard step*: the size (L2 norm) of the hard-math part of the update the optimizer applies to the weights, summed
  over the 32 optimizer steps of an 8-round block. In a run trained on hard math alone, the whole update is the hard
  step. In a joint run, the applied update is split exactly into a hard part and a puzzle part (IMPLEMENTATION-LOG).
- *Hard share*: of all the squared gradient norms that entered the optimizer from the first step up to the end of the
  block (after gradient clipping), the fraction that came from hard math: Σ‖g_hard‖² / (Σ‖g_hard‖² + Σ‖g_companion‖²).
- *R* is the measured ratio (hard step of the joint run / hard step of hard math alone, same seed, same block, same
  optimizer settings); *S* = √(hard share) is the prediction. The law says R ≈ S.

**Derivation.** Adam updates weight i by −lr · m̂ᵢ / (√v̂ᵢ + ε), where m is a running mean of the gradient and v a
running mean of its square (β1 = 0.9, β2 = 0.999). With two tasks the gradient is gᵢ = g_hard,ᵢ + g_comp,ᵢ.
(1) m is linear, so m = m_hard + m_comp: the hard part of the update is −lr · m̂_hard,ᵢ / √v̂ᵢ. (2) v is not linear:
vᵢ = v_hard,ᵢ + v_comp,ᵢ + 2·mean(g_hard,ᵢ g_comp,ᵢ). If the two tasks' gradients are perpendicular and unrelated, the
cross term averages to about zero, so vᵢ ≈ v_hard,ᵢ + v_comp,ᵢ. (3) Alone, the hard task's update is
−lr · m̂_hard,ᵢ / √v_hard,ᵢ. Jointly it is divided by √(v_hard,ᵢ + v_comp,ᵢ) instead, i.e. multiplied by
√(v_hard,ᵢ / (v_hard,ᵢ + v_comp,ᵢ)), the square root of the hard share *in weight i*. (4) If both tasks spread their
squared gradients over the weights in similar proportions, every weight's share equals the global share, and the hard
step shrinks by √(hard share). With β2 = 0.999 and at most 256 steps, v is close to the cumulative mean, hence the
cumulative share. Assumptions: (a) near-perpendicular gradients (measured |cosine| between the two tasks' gradients on steps
where both arrive: median 0.014–0.020, 90th percentile ≤ 0.046, signed mean within ±0.008, in `u` seeds 2–6, `uh` seeds
2–3 and `ub2`; `diagnostics.md` D9). These cosines are ~600–800× the chance scale for random directions in 1.7e9
weights, so the gradients are not unrelated, but they are small enough for the cross term to be negligible; (b) similar spread over the weights; (c) ε negligible (√v̂ ≈ 2e-6 ≫ 1e-8);
(d) the hard gradients themselves are comparable in the two runs (they come from different policies, so the test is
per block, not per step).

**Worked example (round numbers).** A hard-math gradient has norm 0.5 and arrives on one step in three (most hard
groups have all answers wrong and give no gradient); a puzzle gradient has norm 2.5 and arrives on every step. Over
three steps the hard squared norm is 0.25 and the puzzle squared norm 3 × 6.25 = 18.75. The hard share is
0.25 / 19 = 0.013, √0.013 = 0.11: in the joint run the hard step is about one ninth of its size alone. (Clipping
changes little: it scales both parts of a step by the same factor.) The measured values in this study are close to
these: hard gradient median 0.44–0.49 on 36–41% of steps, puzzle gradient 2.63–3.26 on 82–84% of steps (`u` seeds 2–6,
rounds 1–48; `diagnostics.md` D10), S = 0.05–0.12 in block 1.

**Test.** Every run with an update split: the main study's Unrelated (easy puzzles) and Related (other math) runs,
seed 1, 16 blocks of 128 rounds (the only old seed with the split); and this study's shared-state runs with easy
puzzles (`u` seeds 2–6, `ub2`, `unoclip`, `ualt`) and hard puzzles (`uh` seeds 2–3). Separate-state runs (`usep`
seeds 2–6, `uhsep` seeds 2–3) are included as the case "share = 1, predicted R = 1". The full table (run, seed, block,
R, R without step 1, S, R/S) is `reports/tables/law.md`, 138 rows. Per run and seed, first Adam step excluded:

| run (companion) | seed | blocks | S range | R/S range | median R/S | R/S within [½, 2] | R > S | corr(R, S) |
|---|---|---|---|---|---|---|---|---|
| main study Unrelated (easy puzzles) | 1 | 16 | 0.12–0.34 | 0.99–1.69 | 1.28 | 16/16 | 15/16 | 0.93 |
| main study Related (other math) | 1 | 16 | 0.41–0.55 | 0.80–1.17 | 0.94 | 16/16 | 3/16 | 0.58 |
| `u` (easy puzzles) | 2 | 8 | 0.12–0.23 | 0.97–1.59 | 1.42 | 8/8 | 7/8 | 0.73 |
| `u` | 3 | 8 | 0.10–0.26 | 1.08–1.80 | 1.27 | 8/8 | 8/8 | 0.89 |
| `u` | 4 | 8 | 0.05–0.24 | 1.39–2.46 | 1.60 | 7/8 | 8/8 | 0.95 |
| `u` | 5 | 6 | 0.10–0.20 | 1.47–1.89 | 1.57 | 6/6 | 6/6 | 0.94 |
| `u` | 6 | 6 | 0.11–0.20 | 1.02–2.47 | 1.37 | 5/6 | 6/6 | 0.14 |
| `ub2` (easy, β2 0.95; ref. `hb2`) | 2 | 6 | 0.13–0.20 | 1.14–1.72 | 1.51 | 6/6 | 6/6 | 0.98 |
| `unoclip` (easy, no clip; 12 rounds) | 2 | 2 | 0.09–0.11 | 1.18–2.03 | – | 1/2 | 2/2 | – |
| `ualt` (easy, one task per step; 12 rounds) | 2 | 2 | 0.24–0.25 | 0.82–1.44 | – | 2/2 | 1/2 | – |
| `uh` (hard puzzles) | 2 | 6 | 0.29–0.32 | 1.01–1.50 | 1.15 | 6/6 | 6/6 | 0.67 |
| `uh` | 3 | 6 | 0.26–0.31 | 0.78–1.23 | 1.06 | 6/6 | 3/6 | 0.69 |
| `usep` (separate states; predicted R = 1) | 2–6 | 36 | 1 | R 0.72–1.34 | 0.83–1.03 | 36/36 | – | – |
| `uhsep` (separate states; predicted R = 1) | 2–3 | 12 | 1 | R 0.85–1.13 | 0.93–0.98 | 12/12 | – | – |

**How well it holds.** (Step size only; exploratory in the sense of PROJECT.md: the pre-set H1 test used a band
[½·S, 2·S] and R ≤ 0.5, and was met in seeds 2 and 4 — confirmed there — and in seed 3 only without step 1.)
- Within a factor of 2 in 87 of the 90 shared-state blocks with the first Adam step excluded (85 of 90 with it).
  The three misses are block 1 of `u` seeds 4 and 6 (R/S 2.46, 2.47, when S is smallest, 0.05 and 0.11) and the
  second 4-round block of `unoclip` (2.03). How many early steps are excluded matters and was chosen after seeing the
  data: excluding the first 4 steps, the convention of the old-run analysis (round 1), leaves every shared-state block
  of this study within 2× (`diagnostics.md` D3). All 48 separate-state blocks are within 0.72–1.34 of the predicted 1.
  For `ub2` (β2 = 0.95) the right prediction is the β2-weighted share; against it R/S is 1.09–1.55 instead of 1.14–1.72
  (D4).
- R/S ranges from 0.78 to 2.47 (step 1 excluded). Across runs the law follows the share over a tenfold range of S
  (0.05 to 0.55): easy puzzles R = 0.11–0.51, hard puzzles 0.21–0.47, Related math 0.39–0.57 (step 1 excluded; figure).
- Within a run, R correlates with S across blocks at 0.58–0.98 in 9 of 10 runs with ≥ 6 blocks; `u` seed 6 gives 0.14
  (S varies only from 0.11 to 0.20 there). Part of this is a shared time trend (both rise over blocks): block-to-block
  changes correlate at −0.19 to 0.91 (D5). The stronger evidence is across runs, where S differs tenfold.
- **Systematic offset.** For easy puzzles R is *above* S in almost every block (median R/S 1.27–1.60 per run): the law
  overstates the cut by about a third. For hard puzzles the offset is small (1.06–1.15); for Related math R is slightly
  below S (median 0.94). The offset grows as the companion's share grows. A layer-resolved prediction (shares per layer
  group, weighted by where the hard step goes) changes S by only 1–6% (`law.md`), so the uneven spread is not between
  layers; it may be within layers (for example puzzle gradients concentrated in weights the hard task barely uses —
  this would raise the hard task's per-weight share above the global one). Untested.
- **The step-1 artifact.** At the very first Adam step, v̂ = g² exactly, so the update is ±lr in every weight and the
  split into hard and puzzle parts is ill-conditioned: where the two gradients nearly cancel in a weight, both parts
  become large and opposite. In blocks that contain step 1 this inflates R: main-study Related block 1 R = 1.80 (0.40
  without round 1), `u` seed 3 0.79 (0.19), seed 4 0.44 (0.13), seed 6 1.13 (0.27) (DECISIONS D23, F29). It is a
  property of the split, not of learning; the pre-set H1 verdict keeps it, this section shows both.

**What the law does not claim.** It predicts the size of the hard step, not how much hard math is learned. What a
given step cut did to learning in these runs (hard training success, rounds 33–48, seed 2 unless stated):
- Hard math alone with its learning rate cut each round to the joint run's hard step (`hyoked`, R ≈ 0.2): 2.7% and
  2.4% (two runs) vs 3.6% joint and 9.7% alone; seed 3: 5.3% vs 5.9% and 14.5% — the cut reproduces the slowdown
  (F21, F26, F27; H2 confirmed in seed 3).
- Constant learning rate ×0.5 (`hlr05`): 3.8% — stalled; ×2 (`hlr2`): 8.1% (no gain, MATH-500 −9 points) (F25, F28;
  one seed).
- Skipping the optimizer step whenever no hard gradient arrives (`hevent`): the total hard movement roughly halves
  (distance from the base 0.75 vs 1.07) but the step on real-gradient steps is unchanged (0.95 of h, D2) and success is
  8.5% vs 9.7% (F19, one seed). Per real-gradient step the cuts were: `u` 0.21–0.26, `hyoked` 0.23–0.34, `hlr05`
  0.50 — all stalled; `hlr2` 2.09 — no gain (D2).
- Main-study Related: the hard step was cut to ~0.45 (R = 0.39–0.48 in blocks 2–8; 0.39–0.57 over all 16 blocks),
  yet hard success equalled or beat hard-alone
  (rounds 49–128: 26.3% vs 24.0%, seed 1; F6). This does **not** contradict the law (the step was cut as predicted),
  but it shows that a cut does not imply a slowdown. It sits uneasily with `hlr05`, where a halved learning rate did
  stall learning; the two differ in seed, horizon (128 vs 48 rounds), and in that Related's companion is itself math,
  whose updates may move hard math forward. One seed each; unresolved.
- Separate states restored the step in every seed (R ≈ 1) and hard learning on average over five seeds, not in each
  seed (F30, F31). Held-out problems: section 1 and F-heldout.

**Who pays and why.** In a shared state the task whose squared gradient norms sum to less loses most of its step; the
other task's step is barely touched (its share is near 1). Here hard math pays because (i) its per-step gradient norm is
about one fifth of the puzzles' (median 0.41–0.53 vs 1.84–2.83 before clipping), and (ii) it produces a gradient on
fewer steps (36–54% vs 72–86%): a group contributes only if its 16 answers are mixed, and hard math has 1.5–2.2 mixed
groups of 4 per round against 2.9–3.4 for puzzles (`u`, `uh`, `usep` seeds 2–3, rounds 1–48). Why the per-step norm is
smaller is not established: hard answers are ~10× longer (2,300–3,500 vs 210–420 tokens) and the loss averages token
terms within each answer (GRPO's per-answer mean, then ÷ 32), which would shrink the gradient of long answers if their
token terms point in different directions — but Wu et al. (section 10) report no meaningful relation between response
length and gradient size across their tasks, so this explanation is a hypothesis (predicted only).

**Limits.** One model (Qwen3-1.7B), one optimizer setting (AdamW, β2 0.999, lr 2e-6, global clip 1.0; one run at β2
0.95), three task pairs (easy puzzles, hard puzzles, other math), 12–128 rounds. Five seeds for `u`, two for `uh`,
one each for the main-study runs, `ub2`, `unoclip` and `ualt`. No pooled statistics. Confirmed (pre-set test): the
step cut in `u` seeds 2 and 4 (H1). Exploratory: the size of the offset, the cross-share agreement (old runs, hard
puzzles, `ub2`, `unoclip`, `ualt`), the layer-resolved check, and every statement on learning other than H2 seed 3.
Related work on the same idea: section 10 (AdaTask states the qualitative mechanism; no paper we read gives the law).

## 10. Related work (owner instruction 2026-11-23, §13)

**How the papers were read.** Each paper was fetched on 2026-11-23 by a web-fetch agent, which reported quotes and
section numbers. For every paper, the arXiv HTML full text could be read verbatim only in part, and no PDF body could
be decoded. Statements below rest only on the verbatim parts; the coverage is given per paper. Claims about parts
that were not read verbatim are not used.

1. **AdaTask** — Yang et al., "AdaTask: A Task-Aware Adaptive Learning Rate Approach to Multi-Task Learning", AAAI
   2023 (arXiv 2211.15055 v2; HTML read through Appendix C, about 80 of 96k characters). It argues that with a shared
   adaptive optimizer, a task with larger accumulated squared gradients "would dominate both the overall accumulative
   gradients and the learning rate", so that a task trained jointly gets "a much smaller learning rate … than in
   training [it] alone" and "may be optimized much slower" (Introduction; Section 3, RQ3). Its fix keeps, for every
   shared parameter, a separate squared-gradient accumulator per task for AdaGrad and RMSProp, and for Adam also a
   separate first moment per task; the update is the sum of the per-task updates (Section 4, Eq. 5–7, Algorithm 2).
   Evidence is supervised multi-task learning: a synthetic two-task regression, CityScapes depth and segmentation (MTAN,
   Adam), and two recommendation datasets, three seeds each (Tables 1–4); for example, on CityScapes the dominated depth
   task's error falls (Abs Err 0.0152 → 0.0128) and the average relative gain is +9.34% (Table 1). It gives no
   quantitative law for how much a task's step shrinks, and it has no RL or language-model experiments. Our `usep`
   is AdaTask's Adam variant (one m and one v per task, updates summed), plus a per-task gradient clip.
2. **Imbalanced gradients** — Wu et al. (Meta), "Imbalanced Gradients in RL Post-Training of Multi-Task LLMs" (arXiv
   2510.19178 v2; HTML read through Section 5 and Limitations; appendices not verbatim). With GRPO on Qwen2.5-3B/7B and
   Llama-3.2-3B over math, code, Countdown, FinQA and arithmetic tasks sampled uniformly, the average squared gradient
   norm differs strongly between tasks, "up to 33×" (Arithmetic, Figure 1), and "differences in gradient magnitude
   across tasks cannot be attributed to differences in learning gains" (Section 3.1). Sampling tasks in proportion to
   gradient size does not help on average (Table 1). Within a task the gradient norm tracks the advantage, but the paper
   finds "no meaningful" relation with prompt or response length (Section 4), and it concludes the imbalance "likely
   stems from inherent differences between tasks" (Section 5). The readable text names no optimizer and does not
   discuss Adam's state; its learning-rate reading ("effectively trained as if its learning rate were 5.7× higher",
   Section 2) is the plain-SGD view. Under a shared Adam state our law gives the opposite reading: a task with a
   33× larger squared gradient, arriving as often, would leave the other task √(1/34) ≈ 0.17 of its step (section 9).
   Their finding on length cautions against our length explanation of gradient size (section 9).
3. **SFT conflicts, RL coexists** — Zhu et al., "SFT Conflicts, RL Coexists: A Theoretical and Empirical Analysis of
   Multi-Task Learning Paradigms for LLMs" (arXiv 2608.03573 v2; HTML read verbatim for the abstract, Sections 1–3,
   part of 4, and Appendices C.2.2–E.1; Section 5–7, Table 3 and the training details not verbatim). With GRPO on
   DeepSeek-R1-Distill-Qwen-1.5B (math, science, logic, code), cross-task gradient cosine similarity under RL is
   "negligible, averaging around 10⁻⁵" against 10⁻¹–1 under SFT (Section 3, Observation 2), and they bound RL
   interference by the product of within-group variances: "interference in RL is variance-limited" (abstract; Appendix
   C.2.2). Their remedy is to train tasks separately and merge the weight changes (Parallel-RL, Table 6). The text read
   never mentions Adam or adaptive denominators. Their measure of interference is first-order and built on raw
   gradients; our runs show that nearly perpendicular gradients (median |cos| ≈ 0.02) still couple through the shared
   second moment, which a cosine-based measure cannot see. Parallel-RL, by training tasks separately, also separates
   their optimizer states — a confound the paper does not discuss in the parts read.
4. **MT-GRPO** — Ramesh et al., "Multi-Task GRPO: Reliable LLM Reasoning Across Tasks" (arXiv 2602.05547; v1 HTML
   read through Section 8; appendices not verbatim; v3, ICML 2026, not read). Joint GRPO "often leads to imbalanced
   outcomes, with some tasks dominating optimization while others stagnate" (abstract). The method reweights tasks
   toward the worst task and its improvement (Section 3, Eq. 5–8), with a sampler that keeps the intended task ratio
   after zero-gradient groups are filtered (Section 5). The explanation offered is task-dependent rates of
   zero-gradient prompts: "the task producing informative gradients more frequently will contribute disproportionately
   to parameter updates" (Section 5). Evidence: Qwen-2.5-3B on Countdown, Zebra and ARC (ReasoningGym); worst-task
   accuracy +16% over GRPO and +6% over DAPO in the nine-task setting (Section 6.2). Adam's state is not analysed, and
   the readable text does not test per-task optimizer states. Their arrival-rate argument is one of the two inputs of
   our hard share (section 9); reweighting a task's loss by z also multiplies its squared gradients by z², so under a
   shared Adam state reweighting acts on the step only through the square root of the share (predicted, untested).
5. **Loss aggregation: λ-GRPO, Dr. GRPO, DAPO** — Wang et al., "λ-GRPO: Unifying the GRPO Frameworks with Learnable
   Token Preferences" (arXiv 2510.06870 v2; read through Section 4); Liu et al., "Understanding R1-Zero-Like Training:
   A Critical Perspective" (Dr. GRPO, arXiv 2503.20783 v2; read through the start of Section 3.2); Yu et al., "DAPO"
   (arXiv 2503.14476 v2; read through Section 4.2). GRPO averages token losses within each answer (weight 1/|oᵢ|), so
   every answer carries the same total weight whatever its length; Dr. GRPO argues this favours short correct answers
   and penalises long wrong ones less ("This arises from dividing by |oᵢ|", Section 3.1) and removes the
   normalisation; DAPO averages over all tokens of the group, so longer answers carry more weight (token-level loss,
   Section 3.3; +1 point AIME24 in its ablation, Table 1). λ-GRPO writes all three as one weighting f(oᵢ) of the
   token-mean objective (f = μ/|oᵢ| for GRPO, 1 for DAPO, μ for Dr. GRPO; Eq. 7–10) and learns a length preference.
   None of the three discusses gradient size per task or the optimizer's state. This study uses the GRPO per-answer
   mean; under DAPO's token-level aggregation the long hard answers would carry more weight, which should raise the
   hard share and so the hard step (predicted only; section 7, item 6).
6. **Ray interference** — Schaul, Borsa, Modayil, Pascanu, "Ray Interference: a Source of Plateaus in Deep
   Reinforcement Learning" (arXiv 1904.11455; HTML read except Appendices B.5–C). Plateaus arise when (a) components of
   the objective interfere negatively and (b) performance and learning progress are coupled, as in on-policy RL, where
   "improvement in one component forces learning to stall or regress for the other components" (Section 1). Evidence
   is analytical and simulated, in small contextual bandits; deep-RL plateaus (Atari) are a hypothesis (Section 4).
   Interference is defined on raw gradients (cosine < 0, Definition 1); the optimizer is not analysed (one appendix
   figure compares optimizers without discussion). Our mechanism needs no negative cosine: it couples perpendicular
   gradients through the shared normaliser. The two can coexist; the coupling ingredient (b) is present in our runs too
   (a stalled task produces fewer mixed groups and so fewer gradients).
7. **POPE** — Qu, Setlur, Smith, Salakhutdinov, Kumar, "POPE: Learning to Reason on Hard Problems via Privileged
   On-Policy Exploration" (arXiv 2601.18779; HTML read through Appendix F). On Qwen3-4B-Instruct with GRPO, adding easy
   problems to hard ones lowers hard-set performance: pass@1 13.55 → 8.22 and pass@16 32.89 → 23.81 (Table 2), which
   the paper attributes to ray interference: "optimization focuses on already-solvable problems in a way that actively
   inhibits progress on harder ones" (abstract). The fix guides exploration on hard problems with prefixes of oracle
   solutions. The optimizer and per-task gradient sizes are not discussed (learning rate 1e-6, Appendix E). This is the
   same phenomenon we study, with easy and hard problems of one domain; whether part of it is the shared-state step cut
   is not known — their easy problems are math, more like our Related case, where the cut was milder (S ≈ 0.45).
8. **Further multi-task methods read.** *PopArt* (Hessel et al., arXiv 1809.04474; read through Section 4): in
   multi-task deep RL the update size scales with each task's return scale ("both updates depend linearly on the scale
   of returns"), so high-return games dominate; PopArt normalises value targets per task. The readable text does not
   discuss the optimizer's statistics. *PCGrad* (Yu et al., arXiv 2001.06782; read through Section 4): it projects
   gradients only when they conflict ("when gradients do not conflict, we do not change the gradients", Section 2.3),
   so it leaves perpendicular gradients, our case, unchanged, and the result is then passed to Adam unchanged.
   *GradNorm* (Chen et al., arXiv 1711.02257; read through Section 5.4): it tunes loss weights so that task gradient
   norms move toward a common target; it uses Adam and states it is "insensitive to the optimizer chosen" (Section
   5.1). Balancing raw gradient norms would also equalise Adam's share, so GradNorm would act on our mechanism
   indirectly (predicted, untested).

| Paper | What it shows | What we add, or where we differ |
|---|---|---|
| AdaTask (2023) | Shared adaptive state lets the large-gradient task shrink the others' learning rate; separate per-task m and v fix it (supervised MTL) | The same mechanism measured in GRPO on an LLM; a quantitative law (√share) tested per block; a causal test (`hyoked`); the fix is theirs |
| Wu et al. (Imbalanced gradients) | Up to 33× squared-gradient imbalance across tasks in GRPO, not explained by learning gains | How a shared Adam state turns an imbalance into a step cut for the small task; measured cut and learning cost |
| Zhu et al. (SFT conflicts, RL coexists) | RL task gradients nearly orthogonal; interference variance-limited | Orthogonal gradients still interfere through the optimizer's second moment |
| MT-GRPO | Tasks with more zero-gradient groups get under-trained; reweighting protects the worst task | Arrival rate enters our share; the step cut also needs gradient size, and acts even at equal weights |
| λ-GRPO, Dr. GRPO, DAPO | Loss aggregation sets how answers of different length are weighted | Aggregation may set the gradient-size ratio between tasks and so the share (not tested) |
| Ray interference | Plateaus from negative interference plus on-policy coupling | A coupling that needs no negative cosine |
| POPE | Easy problems mixed in stall hard problems in GRPO | One candidate mechanism, step size via the shared state (tested here only for puzzles and other-math companions) |
| PopArt, PCGrad, GradNorm | Scale-driven dominance (PopArt, GradNorm); conflict-driven interference (PCGrad) | PCGrad is a no-op for perpendicular gradients; per-task normalisation of the optimizer state is the direct fix |

**What is and is not new here.**
- *Already in prior work.* That a shared adaptive optimizer state lets the task with larger gradients shrink the
  others' effective learning rate, and that per-task accumulators (and, for Adam, per-task first moments) fix it, is
  AdaTask's argument and method (Section 3, RQ3; Section 4). Separate optimizer states are AdaTask's idea, not ours.
  Large gradient-size differences between tasks in multi-task GRPO are documented by Wu et al.; the role of
  zero-gradient groups by MT-GRPO; the slowing of hard problems by easy ones in GRPO by POPE; near-orthogonal RL task
  gradients by Zhu et al.
- *Not found in the papers we read.* (i) None of papers 1–3 attributes a slowdown in RL post-training to Adam's shared
  second moment: AdaTask is supervised, Wu et al. and Zhu et al. do not mention Adam's state in the parts read. (ii) No
  paper states a quantitative law for the step: AdaTask's argument is qualitative, and Wu et al.'s √33 ≈ 5.7 is a
  plain-gradient analogy, not a law for adaptive optimizers. (iii) No paper tests separate optimizer states in RL
  post-training of a language model. (iv) We found no causal test that a step cut alone reproduces the slowdown
  (`hyoked`). (v) We found no prior statement that perpendicular task gradients still interfere through the optimizer
  in GRPO. Each of these is limited by the search: eight papers and the three multi-task methods above, read in part
  through a fetch agent, with no systematic literature search. A paper on adaptive optimizers in multi-task RL that we
  did not read could contain any of them.
- *Where prior work cautions us.* Wu et al. find no relation between response length and gradient size, which weakens
  our length explanation of why hard math has small gradients (section 9). The main-study Related run and POPE's
  same-domain easy problems both suggest that the size of the step cut does not alone predict how much learning is
  lost (section 9).
