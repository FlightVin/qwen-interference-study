# Report — study s01: does Adam's shared state make word puzzles slow hard math under GRPO?

Status: **draft of 2026-11-23 10:00 EST.** Sections marked *pending* wait for the owner-requested held-out
re-evaluation (F-heldout) and the hard-puzzle follow-up.
Every number comes from `artifacts/FINDINGS.md` (F-numbers) or `reports/tables/`; every claim states its seeds.
"Exploratory" means one seed or a rule chosen after seeing the data; "confirmed" means the pre-set test of
PROJECT.md section 2 was met.

## 1. Answer in brief

**Scope of "learning" in this report.** Hard success is training reward on the same 32 hard problems, each revisited
every 8 rounds: it measures fit to those problems. On 32 held-out problems the arms differ in the same direction but by
only ~1.6 points (mean pass@1 over rounds 40–64: h 5.1, u 3.5, usep 5.1%; base 2.3%; noise ±2), within noise (F29).
Every statement below about slowing or restoring learning is about training fit.

1. **The slowdown is real and grows.** With easy word puzzles, hard-math training success in rounds 33–48 was 3.6,
   5.9 and 5.2% against 9.7, 14.5 and 12.6% for hard math alone (seeds 2, 3, 4). In rounds 49–64 the gap widened in
   every seed (10.8, 14.8, 9.2 points). (F14, F18, F24)
2. **The mechanism is the one we proposed: Adam's shared divisor cuts the hard task's step.** In the joint run the
   hard part of each update was 0.13–0.38 of its solo size in every block of every seed, within a factor of two of
   √(hard share of the squared gradient), once the first Adam step is set aside. Confirmed in seeds 2 and 4; seed 3
   fails the pre-set rule only through an artifact of that first step (which also lifts block 1 of seed 4).
   (H1; F14, F16, D23, F29)
3. **The step cut alone is enough to cause the slowdown.** Hard math trained alone, with its learning rate cut each
   round to the joint run's hard step, stalled exactly like the joint run: within 1.2 points in three runs over two
   seeds. Pre-set test met in seed 3; seed 2 agrees but fails the per-block validity check twice through chance in
   arrival counts. (H2; F21, F26, F27)
4. **Hard learning here is very sensitive to a smaller step, not to a larger one.** Halving the learning rate stalled
   hard learning about as much as the five-fold cut (3.8% vs 9.7%); doubling it gained nothing (8.1%) and cost 9
   points of MATH-500 (one seed). What matters is the step taken when a real hard gradient arrives, not total
   movement: skipping zero-gradient steps halved the movement without stalling learning. (F19, F25, F28, exploratory)
5. **Separate Adam states per task restore the hard step in every seed and hard learning on average.** Rounds
   33–48: recovery 2.19, 1.02, 0.33 of the gap (seeds 2, 3, 4) — the pre-set test (≥ 2 of 3 seeds) is met; rounds
   49–64 (seeds 2–4 only): 1.32, 0.67, −0.16 — undecided. Two added seeds (follow-up, rule set before they ran)
   recover 1.33 and 1.13. Over seeds 2–6 hard success in rounds 33–48 averages 13.1% with separate states, 11.9%
   alone and 4.6% with a shared state; every shared-state run is below every other run. The puzzles learned as well
   as in the shared-state run. (H3; F18, F23, F24, F30)
6. **The one seed that did not recover (seed 4) is chance, not a second mechanism.** Its hard step was restored and
   its informative groups were as frequent as hard-alone's; it lost the problem it was starting to learn after a
   gradient spike from one wrong answer's token (a loss property that hit hard-alone runs too). (F31, logs only)
7. **With hard puzzles the same picture holds, more weakly.** The hard puzzles cut the hard step less (R ≈ 0.3) and
   slowed hard math less (3.9 and 5.8 points); separate states again restored the step (R 0.85–1.13). The "never
   solved" premise was false: the hard puzzles were learned from 9% to about 55% success. Pre-set verdict undecided.
   (H5; F13, F22)

**North star, plainly.** For easy puzzles: yes, on the training problems. Adam's shared state is what slows hard
math (it cuts the hard step about five-fold, and that cut alone reproduces the slowdown); separate optimizer states
give the full step back, keep the puzzles learning, and over five seeds bring hard learning to the level of hard math
trained alone (one seed of five lagged, by chance). For hard puzzles: the same mechanism, weaker — the cut is to
about 0.3 and the slowdown 4–6 points; separate states restore the step and most of the learning in two seeds; the
pre-set test is undecided. *Held-out problems: pending F-heldout.*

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
Deviations from PROJECT.md: none in the controls. Additions: rounds 49–64 (owner), `hyoked` to 64 rounds (D20), a
step-1-excluded view of R (D23, exploratory), follow-ups F-dose and F-core-more (D25, D26).

## 4. Results per hypothesis

| # | Claim | Verdict | Seeds | Key numbers |
|---|---|---|---|---|
| H1 | hard step ≈ solo step × √(hard share) | **supported** (s2, s4); undecided s3 (step-1 artifact only) | 3 | R 0.13–0.38 per block; in [0.5·S, 2·S] in all blocks once step 1 is excluded |
| H2 | the step cut suffices | **supported** in the valid seed (s3, rounds 33–48); s2 consistent, formally invalid | 2 (3 runs) | yoked − u: −0.6 (s3), −0.9 and −1.2 (s2) |
| H3 | separate states remove the slowdown | **supported** on 33–48 (2 of 3); **undecided** on 49–64 (1 of 3) | 3 | recovery 2.19 / 1.02 / 0.33; 1.32 / 0.67 / −0.16 |
| H4 | β2's memory keeps the cut | **undecided** (no late block by the pre-set rule) | 1 | β2 0.95 does not lift the cut; puzzles keep arriving |
| H5 | holds for a hard companion | **undecided** (each seed fails a different condition) | 2 | R(uh) ≈ 0.3; R(uhsep) 0.85–1.13; gaps 3.9, 5.8 |
| H6 | alone, Adam boosts a sparse task | **supported** on update size | 1 | update per arrival lower in 6/6 blocks; distance 0.70 × h |
| H7 | clipping and step sharing are not the cause | **supported** | 1 | R 0.11/0.22 (no clip), 0.20/0.37 (one group per step) |

Details: F14–F27. Figures: `reports/figures/J_hard_panels.png` (hard success per block, four comparisons),
`R_vs_S.png`, `U_hard.png`, `hard_share.png`, `heldout_pass1.png`.

## 5. Competing explanations (`reports/tables/competing.md`)

- **Behaviour.** The shared-state runs give shorter hard answers (2.3–2.7k tokens vs 2.2–4.3k). The yoked runs, with
  no puzzles, give the same short answers, so the puzzles do not teach them; they follow the small step (F21, F27).
  Separate-state runs give the longest answers and the most truncation (s2: 15–21% of hard attempts hit 8,192
  tokens in blocks 5–8), which caps their success; but the seed that failed to recover (s4) had the least truncation.
- **Direct effect of puzzle updates on hard math.** Small: training puzzles alone changed the likelihood of the stored
  hard solutions by −0.008 over 48 rounds (hard training: −0.04 to −0.15).
- **Total step size.** Separate states take a ~1.4× larger total step (4.7–5.0 vs 3.3–3.9); their hard part equals
  hard-alone's. Not separated from the recovery by these runs.
- **Seed variation.** The noise floor N (largest seed spread among h, u, usep in rounds 33–48) is 9.3 points, set by
  `usep` (7.6–16.9%). h spans 9.7–14.5%. Take-off time of hard learning varies by seed.

## 6. What the study teaches about optimizer coupling

*Draft.* (1) Under Adam, two tasks with perpendicular gradients are coupled through the shared per-weight divisor; the
task with the smaller gradients takes a step cut by about √(its share). (2) In sparse-reward GRPO on hard problems the
step on real-gradient steps sits near a threshold: a 2× cut stalls learning in 48 rounds (F25), so a companion with
5× larger gradients is enough to stop the hard task. (3) The cut does not fade when the companion is mostly solved,
because a companion at 85–90% success still produces mixed groups in most steps (F17). (4) Removing the shared
divisor restores the step but not, in every seed, the learning: something else, or seed-to-seed take-off variance
larger than three seeds resolve, remains. With five seeds the second reading holds: usep's mean equals h's and the low
seed is explained by a chance event (F30, F31). (5) Learning in sparse-reward GRPO is carried by a few problems that
"take off"; which ones is random per run, so seed-to-seed spread is large and single-seed comparisons mislead.

## 7. Optimizer choices for GRPO, ranked

1. **Separate second moments per task (or per reward source)** — tested. Restores the hard step exactly in every
   seed; restores learning in 2 of 3 seeds (33–48). Costs one extra Adam state (+13.8 GB here).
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

Five seeds for the core (three for the pre-set test, two follow-up), one or two elsewhere; no pooled test. 48–64 rounds. One model size, two task
pairs. The pre-set validity checks were stricter than the run-to-run variation of hard-gradient arrivals, so several
verdicts are "invalid" or "undecided" by rule while the numbers agree with the account. Probe likelihoods measure
distance from the base model's answer style, not skill (F12). Held-out hard-math pass@1 stayed within the noise of one
evaluation (±0.04) in every run, so all learning claims rest on training success.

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
cumulative share. Assumptions: (a) perpendicular, unrelated gradients (measured |cosine| between the two tasks' gradients
on steps where both arrive: median 0.016–0.019, 90th percentile ≤ 0.046 in `u` seeds 2–3 and `uh` seed 2); (b) similar spread over the weights; (c) ε negligible (√v̂ ≈ 2e-6 ≫ 1e-8);
(d) the hard gradients themselves are comparable in the two runs (they come from different policies, so the test is
per block, not per step).

**Worked example (round numbers).** A hard-math gradient has norm 0.5 and arrives on one step in three (most hard
groups have all answers wrong and give no gradient); a puzzle gradient has norm 2.5 and arrives on every step. Over
three steps the hard squared norm is 0.25 and the puzzle squared norm 3 × 6.25 = 18.75. The hard share is
0.25 / 19 = 0.013, √0.013 = 0.11: in the joint run the hard step is about one ninth of its size alone. (Clipping
changes little: it scales both parts of a step by the same factor.) The measured values in this study are close to
these: hard gradient median 0.48–0.49 on 36–41% of steps, puzzle gradient 2.72–2.78 on 82–84% of steps (`u` seeds 2–3,
rounds 1–48), S = 0.05–0.12 in block 1.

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
  second 4-round block of `unoclip` (2.03). All 48 separate-state blocks are within 0.72–1.34 of the predicted 1.
- R/S ranges from 0.78 to 2.47 (step 1 excluded). Across runs the law follows the share over a tenfold range of S
  (0.05 to 0.55): easy puzzles R = 0.11–0.51, hard puzzles 0.21–0.47, Related math 0.39–0.57 (step 1 excluded; figure).
- Within a run, R correlates with S across blocks at 0.58–0.98 in 9 of 10 runs with ≥ 6 blocks; `u` seed 6 gives 0.14
  (S varies only from 0.11 to 0.20 there, so the correlation has little range to work with).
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
  (distance from the base 0.75 vs 1.07) but success is 8.5% vs 9.7% (F19, one seed).
- Main-study Related: the hard step was cut to ~0.45 (R = 0.42–0.48), yet hard success equalled or beat hard-alone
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
