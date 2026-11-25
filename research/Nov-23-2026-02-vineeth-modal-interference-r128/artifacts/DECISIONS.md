# DECISIONS — study `Nov-23-2026-02-vineeth-modal-interference-r128`

Dated decisions with their reason, newest last. Rules that judge a run are written here before that run starts.

## Open
- **For the owner (no action needed unless you disagree): D1 and D2 read two points of the instruction.**
  - D1: "no overlap with any screening problem" is read as "never trained on and not a near-duplicate".
  - D2: the band is widened from 2–4 to 1–8 correct of 128.
  The literal readings would need a new problem source, screened at about $0.50 per accepted problem, which is
  more than the step-1 estimate.

## Decided

**D1 (2026-11-24 00:10 EST) Which problems are eligible for the large held-out set.** Eligible: Omni-MATH problems
from phase 2's candidate list (difficulty ≥ 4, single numeric answer, not guessable). Excluded:
- the 32 training problems;
- any near-duplicate of a training problem or a MATH-500 check problem, meaning that half or more of its 8-word
  sequences occur in that problem.

Problems that phase 2 only screened against the base model are eligible, and so are study 01's 32 held-out problems.
**Why.** "No overlap with any training or screening problem" must protect the held-out property: no trained model
saw the problem, and no study decision used it. Base-model screening has neither effect. The literal reading
excludes all 1,780 problems that phase 2 screened, which leaves 181 Omni-MATH candidates. That would force a new
source at about $0.50 per accepted problem. The 32 old held-out problems stay in, marked as a group, so the large
set links to study 01. Same source as the training problems: no change of distribution.

**D2 (2026-11-24 00:10 EST) Band and screening.** In band: 1–8 correct of 128 base attempts (0.8–6.3%), with
truncation in at most 10% of attempts. Phase 2's band was 2–4 of 128.
- *P0:* problems screened in phase 2 with 128 attempts and in the band. There are 206, including the 32 old
  held-out problems.
- *P1:* the 181 candidates never screened. They get new stages A (32 attempts), B (32) and C (64).
- *P2:* the 107 problems that phase 2 stopped after 2 of 32 in stage A. They get new stages B and C.
- *Stops:* a problem stops when it can no longer be in the band, or when A + B gives 0 of 64 (as in phase 2).

**Why.** Phase 2 found only 118 problems in the 2–4 band among 1,780, and 64 of them are already used. Measured
evaluation throughput is about 5,000 tokens per second, about $0.19 per million tokens (study 01, `s01-hx-s2`). At
that rate, screening a new source into the 2–4 band costs about $0.50 per accepted problem.

A 1–8 count from 128 attempts overlaps the 2–4 count in true difficulty. The mean screening success of the 206
P0 problems is 2.26%, against 2.2% for the old 32. The screening attempts select the problems, so their success
rates regress toward the mean. The fresh base-model evaluation in step 1 therefore measures both sets' difficulty
without that bias, and the report gives both values.

*Rejected:* a second source. It changes the problem distribution and costs more.

**D3 (2026-11-24 00:20 EST) Held-out rule (before any evaluation on the large set).** Comparisons, each per seed
on the large set, as pass@1 points:
- *slowdown:* `h − u`;
- *repair:* `usep − u`;
- *secondary:* `usep − h`.

Evaluation: 8 attempts per problem, the same sampler and per-problem seeds as study 01 (`seed_for(id, "eval")`).
- *Δ:* the mean of the two seeds' differences.
- *SE_prob:* problems resampled, seeds 2 and 3 held fixed (paired bootstrap, 10,000 draws).
- *σ_seed = 1.75 points:* the seed-to-seed spread of held-out gaps, fixed in advance from study 01's five seeds
  (h − u: 1.69; usep − u: 1.81; between-seed variance minus within-seed sampling variance, 32 problems × 64
  attempts).
- *SE = √(σ_seed²/2 + SE_prob²).* The interval is Δ ± 1.96 SE.

Verdicts:
- **present:** Δ ≥ 1.5 points, the interval excludes zero, and both seeds are positive;
- **against:** the interval excludes zero on the negative side;
- **not detected:** the interval includes zero (effects below the detectable gap cannot be excluded);
- **unresolved:** anything else.

**What two seeds can detect.** The design gives SE_prob ≈ 0.4 points (300 problems, 8 attempts). With σ_seed this
gives SE ≈ 1.3 points, so the smallest gap detected with 80% power at two-sided α = 0.05 is 2.8 × 1.3 ≈ 3.7 points.
Claims stop there. A gap below about 3.7 points can be "not detected" while it is real.

The problems-only interval (seeds fixed) is reported beside it, labelled as a statement about these two runs only.
σ_seed comes from 5 seeds, so it is itself uncertain (4 degrees of freedom). The report adds a sensitivity line
with σ_seed = 3 points.

When it is judged:
- at round 64 (step 1), on the six study-01 checkpoints;
- at rounds 96 and 128 (step 2);
- for the rescue at round 128 (secondary, step 3).

**D4 (2026-11-24 00:20 EST) When step 1 settles the held-out question.** Step 1 settles it only if, at round 64,
both the slowdown and the repair are **present** under D3. Then the study stops before step 2 and says so in STATE.
Any other outcome continues to step 2 at once. The reason: a "not detected" at round 64 says nothing about round 128.

**D5 (2026-11-24 00:30 EST) Rescue rule: "match" (before the rescue run).** Per seed s ∈ {2, 3}, with block
success b(·) as 8-round means of hard-math training success, placed at block midpoints (rounds 4.5, 12.5, …,
124.5), and linear interpolation between midpoints.
1. **Starting level:** s0 = `u`'s block success in rounds 57–64 (midpoint 60.5).
2. **Matched point in hard alone:** t\* is the first round at which `h`'s interpolated block success reaches s0.
3. **Gains over 64 rounds:**
   - rescue: G_r = b_rescue(124.5) − s0;
   - hard alone at the same level: G_h = b_h(t\* + 64) − s0;
   - shared continuation: G_u = b_u(124.5) − s0.
   b_h uses `h`'s rounds 1–128, so step 2 must finish first.
4. **Step size:** R = per-gradient hard step of the rescue over rounds 73–128, divided by that of `h` over its
   matched window, rounds round(t\* + 12.5) to round(t\* + 67.5). Both are the sum of the hard update norm divided by
   the number of steps that carried a hard gradient. In study 01, the shared state's R against `h` was about 0.4.
5. **Per-seed verdict:**
   - **step not full-size (rule not applicable):** R < 0.7;
   - **pure step-size effect:** R ≥ 0.7 and G_r ≥ G_h − 4;
   - **low success is its own obstacle:** R ≥ 0.7, G_r < G_h − 4 and G_r ≤ G_u + 4;
   - **partial recovery:** R ≥ 0.7 and anything else.
6. **Overall:** the verdict two seeds share. Different verdicts give **undecided**.

The 4-point allowance is 2.9 times the noise of a gain over two 8-round blocks: σ_block = 0.98 points, measured from
the second differences of study 01's block curves (`h`, `u`, `usep`, seeds 2–4), and gain noise is √2 × 0.98 = 1.4.
Rounds 65–72 are excluded from R and reported on their own, because both copied states carry the shared momentum
(a possible transient). The first 32 rounds (G over rounds 65–96) are reported as secondary.

**D6 (2026-11-24 00:30 EST) Forecast.** Rates: `modal billing rates` 2026-11-23 (A100-80GB $2.50/h; run with 8
cores, 64 GiB about $3.39/h).

| Item | Expected | Worst case (`time=`) |
|---|---|---|
| Step 1: screening (about 23,000 attempts) | $11 | $17 |
| Step 1: evaluation, base + 6 checkpoints, about 300 × 8 attempts each | $10 | $14 |
| Step 2: 6 runs × 64 rounds at about $0.085 per round, plus routine evaluations | $40 | $55 |
| Step 2: large-set evaluations at rounds 96 and 128 (12 models) | $17 | $24 |
| Step 3: rescue, 2 runs × 64 rounds, plus round-128 large-set evaluation | $17 | $24 |
| Storage (about 400 GB for a few days) | $4 | $8 |
| **Total** | **$99** | **$142** |

The expected total leaves about $40 in reserve. Each step's worst case is checked against the remaining budget
before it is submitted.

**D7 (2026-11-24 06:50 EST) Forecast update and budget rule for step 3.** Measured on the canary `s02-x128-u-s2`
(rounds 65–74): a round takes 98–160 s, and every 8 rounds a checkpoint write (88 s) and the routine evaluation
(244 s) follow. A u run to round 128 takes about 2.8 h, about $9.5. D6 assumed $0.085 per round. Together with the
$11.1 lost to the screening hang (IMPLEMENTATION-LOG), the projection is now:

| Item | Projection |
|---|---|
| Spent to 06:50 EST (setup, screening, step-1 evaluation) | $25.4 |
| Step 2: six runs (h and usep possibly slower than u) | $57–66 |
| Step 2: large-set evaluations at rounds 96 and 128 | $15–20 |
| Step 3: two rescue runs | $19–22 |
| Step 3: rescue large-set evaluation at round 128 (secondary in D3) | $4–6 |
| Storage | $4–8 |
| **Total** | **$124–147** |

The owner's reserve of $20–30 does not fit in the upper half of this range. Rule, applied before step 3 is
submitted, with the measured cost of all six step-2 runs:
1. If spent + committed + the step-3 projection + $20 ≤ $140: run step 3 as planned.
2. Else drop the secondary rescue evaluation on the large set (D3 judges the rescue there only as secondary; D5,
   the rescue rule, uses training success only), and test rule 1 again.
3. Else ask the owner before step 3, with the numbers.
Routine evaluations inside training runs stay: the protocol must be identical to study 01.

**D8 (2026-11-24 07:20 EST) Owner's choice on step 3.** The owner chose option 3: wait for the measured
cost of all six step-2 runs, then apply D7 with those numbers before any rescue run is submitted.

**D9 (2026-11-24 15:35 EST) Owner raises the budget for step 3.** D7 with the measured step-2 cost: spent about
$114 (15:30 EST), and step 2 ends near $122 when `s02-hx128-s{2,3}` finish. Both rescue runs and their large-set
evaluation (about $28 expected) plus the $20 reserve exceed $140, so D7 rule 3 applied and the owner was asked.
The owner chose option (b): raise the budget by about $35–45 and run both seeds. Budget is now **$185**
(`study.toml`). Step 3 runs as written: `s02-rescue-s2`, `s02-rescue-s3`, then `s02-hx-rescue` (rounds 96 and 128
on the large set; secondary). D5 is unchanged.
Time limit of each rescue run: 4:30 (was 3:30). Reason: separate-state rounds took about 194 s in step 2, so 64
rounds take about 3.5 h before routine evaluations, and a time-limit stop is not retried. Worst case of step 3:
2 × 4.5 h + 3 h at $3.39/h = $40.7; committed worst case after submission about $172 of $185.

**D10 (2026-11-24 17:50 EST) Rescue large-set evaluation at round 128 only.** Measured at 17:45 EST: spent about
$135; large-set evaluations take 35–45 min per model at rounds 96–128 (IMPLEMENTATION-LOG). Expected end with the
rescue evaluated at rounds 96 and 128: about $171, which leaves about $14 of the $185, under the $20 reserve.
D7 projected the rescue evaluation at round 128 only, and D3 judges the rescue there only as secondary; D5 uses
training success only. So `s02-hx-rescue` evaluates the two rescue runs at round 128 only (limit 2:30). Expected
end about $165. The rescue's round-96 weights stay on the Volume until closure, so round 96 can still be evaluated
if the owner adds budget.

**D11 (2026-11-24 18:30 EST) D7 rule 2 applied: the rescue large-set evaluation is dropped.** Measured at 18:25
EST: spent about $153 (both rescue runs at about 2:45). Expected end with everything still planned: about $171
(rescue runs about $7.5 more, `s02-hx128-s2` rerun about $3, `s02-hx128-s3` rerun about $3.5, `s02-hx-rescue`
about $4.5), so less than $20 of the $185 remains. D7 rule 2 (written before step 3): drop the secondary rescue
evaluation on the large set. `s02-hx-rescue` is cancelled before it started (no GPU time used). Expected end about
$166–167, reserve about $18. D7 rule 3: the owner is told; the evaluation can be resubmitted (about $4.5, round
128 only) if the owner accepts the smaller reserve.

**D12 (2026-11-24 20:35 EST) Owner restores the rescue large-set evaluation (round 128 only).** After F5 the
owner was asked (D11, D7 rule 3) and answered yes: run `s02-hx-rescue` (round 128, 2:30 limit; expected about
$4.5, worst case $8.48), accepting a reserve of about $13. It is judged under D3 as secondary (rescue − u,
rescue − h, rescue − usep at round 128); D5 is unchanged (F5). Volume checkpoints are deleted only after it ends.

**D13 (2026-11-24 23:15 EST) Names of the appendices in study 01's report.** Study 01's report already has
Appendices A–D (full tables, traceability, run inventory, unused figures). The owner's Appendices A–D are therefore
titled "Follow-up Appendix A" to "Follow-up Appendix D", under a heading that says so. Their content and order follow
owner §1 part 5. Figures are numbered A.1, B.1, … so that they do not clash with Figures 1–24. The owner was told and
can ask for other names.
