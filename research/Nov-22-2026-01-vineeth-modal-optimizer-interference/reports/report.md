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
