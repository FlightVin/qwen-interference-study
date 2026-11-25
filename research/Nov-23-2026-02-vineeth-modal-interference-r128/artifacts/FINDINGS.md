# FINDINGS — study `Nov-23-2026-02-vineeth-modal-interference-r128` — append-only

<!-- `mx harvest` appends one line per harvested run. Add a dated entry F<n> for every durable conclusion:
     the claim, the comparison, the numbers with denominators and uncertainty (and what the interval covers:
     evaluation problems or training seeds), the result paths, and how you verified it. Mark each entry
     exploratory or confirmed. Correct an entry by appending a dated CORRECTION; never edit history. -->
- 2026-11-23 harvested `mx-smoke` job `fc-01M855FRCJW2H683M58BPZ30SZ` sha `d9a8136` recipe `f83dea1` state COMPLETED used 0:00:01 (est. $0.000) -> `artifacts/results/mx-smoke/` (3 files, 5.0 KB)
- 2026-11-23 harvested `mx-smoke-dep` job `fc-01M855FYTVFE604FC5JD2DZYQ5` sha `d9a8136` recipe `4a3cba8` state COMPLETED used 0:00:01 (est. $0.000) -> `artifacts/results/mx-smoke-dep/` (3 files, 4.5 KB)
- 2026-11-23 harvested `mx-smoke-resume` job `fc-01M855GMFV67QKHKWW2VHH88EZ` sha `d9a8136` recipe `be3e333` state COMPLETED used 0:00:38 (est. $0.001) -> `artifacts/results/mx-smoke-resume/` (3 files, 4.7 KB)
- 2026-11-23 harvested `mx-smoke-gpu` job `fc-01M855HRWC774HWQSG06J2BRDA` sha `d9a8136` recipe `6bc4f81` state COMPLETED used 0:00:01 (est. $0.000) -> `artifacts/results/mx-smoke-gpu/` (3 files, 4.4 KB)
- 2026-11-24 harvested `s01-verify-data` job `fc-01M855K3RVP54YABDSZZSY4D99` sha `d9a8136` recipe `5465e84` state COMPLETED used 0:00:28 (est. $0.001) -> `artifacts/results/s01-verify-data/` (3 files, 16.8 KB)
- 2026-11-24 harvested `s01-verify-wandb` job `fc-01M855MCJXTSDKEEKDWD275483` sha `d9a8136` recipe `6877383` state COMPLETED used 0:00:00 (est. $0.000) -> `artifacts/results/s01-verify-wandb/` (3 files, 5.0 KB)
- 2026-11-24 harvested `s02-tests` job `fc-01M85W3B80DM0SYVK2CTFMX1PV` sha `46319f4` recipe `0028190` state FAILED used 0:00:22 (est. $0.003) -> `artifacts/results/s02-tests/` (3 files, 10.0 KB)
- 2026-11-24 harvested `s02-tests` job `fc-01M85W59BCYPA2SZM6C3C7GBPP` sha `afb9ac4` recipe `0028190` state FAILED used 0:00:17 (est. $0.002) -> `artifacts/results/s02-tests/` (3 files, 9.5 KB)
- 2026-11-24 harvested `s02-tests` job `fc-01M85W7V52DCH0KDE78EQRATSC` sha `5854626` recipe `62dd096` state FAILED used 0:01:41 (est. $0.014) -> `artifacts/results/s02-tests/` (6 files, 60.0 KB)
- 2026-11-24 harvested `s02-tests` job `fc-01M85WC6D71HK338XSDPS1DX7P` sha `0f84bd7` recipe `62dd096` state COMPLETED used 0:01:20 (est. $0.011) -> `artifacts/results/s02-tests/` (8 files, 62.9 KB)
- 2026-11-24 harvested `s02-ckpt64-hashes` job `fc-01M866Z4YW15RMSE4BKASQVSNM` sha `71430c6` recipe `7a1dbd2` state COMPLETED used 0:00:50 (est. $0.006) -> `artifacts/results/s02-ckpt64-hashes/` (3 files, 8.4 KB)
- 2026-11-24 harvested `s02-tests` job `fc-01M8671ZR3SQTPD6XWJPSYNHGK` sha `dc095fd` recipe `62dd096` state COMPLETED used 0:00:59 (est. $0.008) -> `artifacts/results/s02-tests/` (8 files, 63.0 KB)
- 2026-11-24 harvested `s02-hx-screen` job `fc-01M85VS19J5FHD5MTAHAW0V581` sha `8823300` recipe `ba34a14` state CANCELLED used 3:16:49 (est. $11.122) -> `artifacts/results/s02-hx-screen/` (2 files, 4.1 KB)
- 2026-11-24 harvested `s02-hx-screen` job `fc-01M867542W13RA38DA2XZF0GCS` sha `ca16064` recipe `ba34a14` state COMPLETED used 0:59:11 (est. $3.345) -> `artifacts/results/s02-hx-screen/` (4 files, 504.1 KB)

## F1 (2026-11-24 03:35 EST, confirmed) — the large held-out set `hard_heldout_large`
- **Claim.** The set has 301 Omni-MATH problems in the band 1–8 correct of 128 base attempts, selected by D1/D2.
  SHA-256 of `pools/hard_heldout_large.json`: `dce8620f3af1e49a21ee411fbf87b6580dd90e07e72dd7d01613258996beeb4b`.
- **Groups.** P0 (phase-2 screening, in band) 174; P0-old-heldout (study 01's 32) 32; P1 (new full screening) 35
  of 181; P2 (phase 2 stopped at 2 of 32; new stages B, C) 60 of 107. Excluded from P0: 15 (near-duplicate rule,
  length limit or band). Correct counts of 128: 1: 76, 2: 60, 3: 34, 4: 41, 5: 37, 6: 23, 7: 18, 8: 12. Mean
  screening success 2.61% (selection-biased upward or downward; the step-1 base evaluation measures it freshly).
- **Verification.**
  - The manifest SHA-256 is recorded by the selection phase (`results/s02-hx-screen/pools/`).
  - Reading check: 20 graded base answers on P1/P2 problems (10 graded correct, 10 graded wrong, one per problem,
    seed 20261124). All 20 grades are right by hand reading, including the equivalent forms 112.5 = 225/2,
    2018/4 = 1009/2 and −(1+√7)/4 (`results/s02-hx-screen/reading_check.json`).
  - Scan of all 10,240 P1/P2 attempts for wrong-graded answers equal to the gold after normalisation
    (spaces, `\left`, degrees, `\text`, `dfrac`): 0 found.
- **Cost.** Screening $3.35 (resubmitted run) + $11.1 (hung run, 3.3 h) = $14.4; D6 worst case $17.
- 2026-11-24 harvested `s02-hx64-s2` job `fc-01M86AJ1ZEJGN8GEV23D4GMD8Z` sha `ca16064` recipe `b760fe4` state COMPLETED used 1:30:32 (est. $5.116) -> `artifacts/results/s02-hx64-s2/` (6 files, 30.1 KB)
- 2026-11-24 harvested `s02-hx64-s3` job `fc-01M86AJ1ZNDKYG9E4DPZVYV62X` sha `ca16064` recipe `e6bfef1` state COMPLETED used 1:09:14 (est. $3.912) -> `artifacts/results/s02-hx64-s3/` (5 files, 23.6 KB)

## F2 (2026-11-24 05:10 EST, confirmed under D3) — round 64 on the large held-out set: both gaps "not detected"
- **Claim.** At round 64, on 301 unseen hard problems (8 attempts each), the slowdown `h − u` is +1.29 points and the
  repair `usep − u` is +1.64 points. Both seeds are positive for both. Under D3 (σ_seed = 1.75) both are **not
  detected**: the 95% intervals are [−1.29, +3.86] and [−0.94, +4.22]. With σ_seed = 3, also not detected.
  `usep − h`: +0.35, [−2.27, +2.98], not detected. D4: the question is not settled; step 2 goes ahead.
- **Per seed (points).** h − u: s2 +1.16, s3 +1.41. usep − u: s2 +1.54, s3 +1.74. usep − h: s2 +0.37, s3 +0.33.
- **What this does and does not show.** The problems-only intervals (seeds fixed; a statement about these two
  pairs of runs only) exclude zero: h − u [+0.42, +2.14], usep − u [+0.75, +2.53]. So these runs differ on unseen
  problems in the direction of the hypothesis, by about 1–2 points. Across training runs, two seeds cannot detect a
  gap below about 3.7 points (D3), and the observed gaps are below that. No claim beyond this.
- **Pass@1 (points).** base 2.28; h 4.19 / 5.36; u 3.03 / 3.94; usep 4.57 / 5.69 (s2 / s3).
- **Base difficulty, old 32 against the rest.** Base pass@1: old 32 2.34, other 269 2.28; difference 95%
  [−1.97, +1.64]. No difficulty difference is visible between the groups.
- **Side observation (exploratory).** Truncation at the 8,192-token limit: base 0.04%, u 0.46% / 0.42%,
  h 3.07% / 2.82%, usep 15.57% / 6.85%. A truncated attempt counts as wrong, so for usep the pass@1 is a lower bound
  on what its answers contain. Not part of any rule.
- **Paths.** `reports/tables/d3_r064.{json,md}` (built by `reports/build/d3.py 64`); `results/s02-hx64-s{2,3}/`.
- **Cost.** $5.12 + $3.91 = $9.03 (D6 estimate $10).

## F3 (2026-11-24 20:20 EST, confirmed under D3) — rounds 96 and 128 on the large held-out set: all gaps "not detected"
- **Result.** At both rounds, slowdown (`h − u`), repair (`usep − u`) and `usep − h` are **not detected** under D3
  and under the σ_seed = 3 sensitivity line.
  - Round 96: slowdown −1.33 points (s2 −2.66, s3 +0.00), 95% [−3.95, +1.29]; repair −1.06 (s2 −3.24, s3 +1.12),
    95% [−3.68, +1.56].
  - Round 128: slowdown −1.41 (s2 −4.65, s3 +1.83), 95% [−4.08, +1.26]; repair −0.25 (s2 −3.41, s3 +2.91),
    95% [−2.95, +2.45]; `usep − h` +1.16 (s2 +1.25, s3 +1.08), 95% [−1.56, +3.88].
- **Against the hypothesis in seed 2.** The round-64 signs (F2: both seeds positive) do not hold. At rounds 96 and
  128, `u-s2` is above both `h-s2` and `usep-s2` on unseen problems; the problems-only intervals of the slowdown
  exclude zero on the negative side at both rounds ([−2.29, −0.35] and [−2.49, −0.31]). The two seeds disagree in
  sign, so the held-out effect, if any, is smaller than the seed spread. Two seeds cannot say more (owner §1).
- **Truncation rises with training** (exploratory): at round 96, 1.4–27.6% of large-set answers hit the length
  limit; at round 128, 6.4–40.2% (usep-s3 40.2%, usep-s2 24.1%, u-s2 23.7%). Pass@1 on this set stays low (4.1–7.4
  points at round 96, 3.5–8.4 at round 128; base 2.28). (Corrected 2026-11-24 21:20 EST: the first version gave the
  round-96 and round-128 truncation ranges the wrong way round.)
- **Paths.** `reports/tables/d3_r096.{json,md}`, `d3_r128.{json,md}` (`reports/build/d3.py 96 128`);
  `results/s02-hx128-s{2,3}/`.

## F4 (2026-11-24 20:20 EST, confirmed, descriptive; HG lines added 21:35 EST) — training gap after round 64 (HG): it does not grow; the slowdown gap shrinks in both seeds
- **HG as defined in PROJECT.md** (the gap grows from rounds 49–64 to rounds 113–128; no numeric rule was set):
  **against HG for the slowdown, mixed for the repair.**
  - `h − u`: seed 2 +10.8 → −3.8 points (change −14.7); seed 3 +14.8 → +9.8 (change −5.1). Shrinks in both seeds.
  - `usep − u`: seed 2 +14.4 → −0.5 (change −14.8); seed 3 +10.0 → +11.8 (change +1.9).
- **Result by block.** Hard-math training success by 8-round block (`reports/tables/hg.md`):
  - `h − u`: seed 2 falls from +9.4 points (block 8) to −6.2 (block 16; mean of blocks 9–16 −0.3); seed 3 stays
    large (+18.2 → +7.2; mean +13.4).
  - `usep − u`: seed 2 falls from +11.3 to +1.4 (mean +3.9); seed 3 stays (+10.0 → +9.2; mean +11.8).
  - In seed 2, `u` keeps rising (5.7 → 24.6) while `h` stalls near 15–20; in seed 3, `h` and `usep` reach about
    31–36 and `u` about 24.
- **Step size.** The per-gradient hard step of `u` stays at 0.33–0.58 of `h` in every block 9–16, both seeds;
  `usep` stays at 0.83–1.60. So the shared state still cuts the hard step by about half at rounds 65–128, but in
  seed 2 that no longer gives slower training success.
- **Reading.** The shared state's training-set deficit does not grow with more training; it shrinks, fully in
  seed 2 and partly in seed 3. It is not a stable feature of the shared state at rounds 65–128. Study 01's rounds 1–64 gap is reproduced in the same runs (blocks 1–8).
- **Paths.** `reports/tables/hg.{json,md}` (`reports/build/hg_d5.py`); per-round summaries
  `results/s02-rounds/*.summary.jsonl` (full `rounds.jsonl` on the laptop, `~/qis-checkpoints/s02/rounds`, SHA-256
  in `SHA256SUMS.full-rounds`).

## F5 (2026-11-24 20:20 EST, confirmed under D5) — rescue: the step did not return to full size; D5 not applicable
- **Result.** Both seeds: **step not full-size (rule not applicable)**. R = 0.47 (seed 2) and 0.61 (seed 3),
  below the 0.7 threshold. D5 cannot say whether the slowdown is a pure step-size effect.
  - Seed 2: s0 5.66, t* 29.8, G_r +14.1, G_h +10.0, G_u +19.0.
  - Seed 3: s0 7.81, t* 24.5, G_r +13.1, G_h +21.2, G_u +16.4.
- **Rounds 65–72 alone.** Hard success: rescue 10.6 / 9.2 points against u 8.0 / 11.1 and usep 20.5 / 19.1. Step
  ratio against `h`: rescue 0.51 / 0.69, u 0.49 / 0.38, usep 1.11 / 1.22. Companion success did not drop
  (rescue 91.4 / 92.0; u in rounds 57–64 94.7 / 89.7). No transient in either direction.
- **The step recovers slowly** (descriptive): rescue step ratio by block 9–16, seed 2 0.51 → 0.53, seed 3
  0.69 → 0.86 (0.92 in block 14). In training success the rescue is not above `u`'s own continuation (mean of
  blocks 9–16: −0.8 and −0.7 points).
- **Interpretation (not tested).** Both separate states start as copies of the shared second moment, which the
  companion's larger gradients dominate. With β2 = 0.999 that memory decays with a time constant of about 1,000
  steps, and rounds 65–128 are only 256 steps, so the hard state keeps a large divisor. This agrees with study 01's
  H4 account (the divisor is close to a whole-run average). A rescue that resets the hard second moment would test
  it; that is a new Adam variant, which owner §1 excludes from this study.
- **Paths.** `reports/tables/d5.{json,md}` (`reports/build/hg_d5.py`); `results/s02-rescue-s{2,3}/`.
- **Held-out, secondary (D3 at round 128, D12; added 2026-11-24 23:00 EST).** All not detected. rescue − u −1.20
  (s2 −0.79, s3 −1.62), 95% [−3.80, +1.39]; rescue − h +0.21 (+3.86, −3.45), [−2.40, +2.82]; rescue − usep −0.96
  (+2.62, −4.53), [−3.63, +1.72]. Problems only, rescue − u: [−2.16, −0.31]. Rescue pass@1 7.35 / 3.90; truncation
  16.2% / 1.6%. `reports/tables/d3_r128.{json,md}`; `results/s02-hx-rescue/`.
- 2026-11-24 harvested `s02-tests` job `fc-01M87CQXNW8E8DX5MBYBYCTJ15` sha `89842f5` recipe `f5c76ee` state FAILED used 0:01:39 (est. $0.014) -> `artifacts/results/s02-tests/` (7 files, 61.3 KB)
- 2026-11-24 harvested `s02-tests` job `fc-01M87CXBW82H1YHMZ40QWGCZ0A` sha `55ab686` recipe `4376059` state COMPLETED used 0:01:36 (est. $0.014) -> `artifacts/results/s02-tests/` (9 files, 63.9 KB)
- 2026-11-25 harvested `s02-x128-u-s2` job `fc-01M86MRT4T7Q7STM51GYXP7WTE` sha `43b890e` recipe `0d5e96c` state TIMEOUT used 3:30:25 (est. $11.890) -> `artifacts/results/s02-x128-u-s2/` (10 files, 94.4 KB; SKIPPED over the cap: ['rounds.jsonl'])
- 2026-11-25 harvested `s02-x128-h-s2` job `fc-01M86PHFJDV12YSK95YV8D6YA5` sha `43b890e` recipe `8b8ccb0` state TIMEOUT used 3:30:25 (est. $11.890) -> `artifacts/results/s02-x128-h-s2/` (12 files, 82.2 KB; SKIPPED over the cap: ['rounds.jsonl'])
- 2026-11-25 harvested `s02-x128-usep-s2` job `fc-01M86PHJE6ATKPZH67E2SRWWR1` sha `43b890e` recipe `3c80a2d` state TIMEOUT used 3:30:22 (est. $11.887) -> `artifacts/results/s02-x128-usep-s2/` (9 files, 87.5 KB; SKIPPED over the cap: ['rounds.jsonl'])
- 2026-11-25 harvested `s02-x128-u-s3` job `fc-01M86PHNNBMPFFN2H2A2CWG88V` sha `43b890e` recipe `3c88188` state COMPLETED used 3:28:55 (est. $11.805) -> `artifacts/results/s02-x128-u-s3/` (14 files, 116.3 KB; SKIPPED over the cap: ['rounds.jsonl'])
- 2026-11-25 harvested `s02-x128-h-s3` job `fc-01M86PJF3NFXBSWGAXX7QW9AE8` sha `a54358e` recipe `70e1b58` state COMPLETED used 3:11:04 (est. $10.797) -> `artifacts/results/s02-x128-h-s3/` (15 files, 97.1 KB; SKIPPED over the cap: ['rounds.jsonl'])
- 2026-11-25 harvested `s02-x128-usep-s3` job `fc-01M86PJJHN7NWAH9EK96RB639R` sha `a54358e` recipe `bca4d59` state TIMEOUT used 3:30:21 (est. $11.887) -> `artifacts/results/s02-x128-usep-s3/` (9 files, 87.5 KB; SKIPPED over the cap: ['rounds.jsonl'])
- 2026-11-25 harvested `s02-hx128-s2` job `fc-01M86PMGWXAMWKDC88Q3W5REB5` sha `2385656` recipe `51ede94` state CANCELLED used 0:00:00 (est. $0.000) -> `artifacts/results/s02-hx128-s2/` (0 files, 0.0 KB)
- 2026-11-25 harvested `s02-hx128-s3` job `fc-01M86PMNP4N4094KAQ2DRK9MA0` sha `2385656` recipe `53e1a21` state CANCELLED used 0:00:00 (est. $0.000) -> `artifacts/results/s02-hx128-s3/` (0 files, 0.0 KB)
- 2026-11-25 harvested `s02-x128-u-s2` job `fc-01M870ZWPP80DKS99WPCN6BWMP` sha `c759a46` recipe `ee7e4ef` state COMPLETED used 1:18:07 (est. $4.415) -> `artifacts/results/s02-x128-u-s2/` (15 files, 116.9 KB; SKIPPED over the cap: ['rounds.jsonl'])
- 2026-11-25 harvested `s02-x128-usep-s2` job `fc-01M87C2VB50QZD75VN452F5Q8V` sha `ee36ea5` recipe `b288e6c` state COMPLETED used 1:28:03 (est. $4.976) -> `artifacts/results/s02-x128-usep-s2/` (15 files, 116.9 KB; SKIPPED over the cap: ['rounds.jsonl'])
- 2026-11-25 harvested `s02-x128-usep-s3` job `fc-01M87C2X5BXF69YWHVJAAYSGWP` sha `ee36ea5` recipe `adef985` state COMPLETED used 2:08:36 (est. $7.267) -> `artifacts/results/s02-x128-usep-s3/` (15 files, 117.0 KB; SKIPPED over the cap: ['rounds.jsonl'])
- 2026-11-25 harvested `s02-hx128-s2` job `fc-01M87H46WPK7MMKHR4WY3246PE` sha `ee36ea5` recipe `7800131` state TIMEOUT used 3:00:21 (est. $10.191) -> `artifacts/results/s02-hx128-s2/` (6 files, 30.0 KB)
- 2026-11-25 harvested `s02-hx128-s3` job `fc-01M87KEN1FBAPTRN7ZS7F62E3M` sha `ee36ea5` recipe `a3f1a2e` state TIMEOUT used 3:00:24 (est. $10.194) -> `artifacts/results/s02-hx128-s3/` (7 files, 36.5 KB)
- 2026-11-25 harvested `s02-x128-h-s2` job `fc-01M87C3WEYJCHVECFPMJT7VPWG` sha `8e07097` recipe `2cb9edb` state FAILED used 0:05:34 (est. $0.315) -> `artifacts/results/s02-x128-h-s2/` (3 files, 32.1 KB)
- 2026-11-25 harvested `s02-x128-h-s2` job `fc-01M87D24TCKAAT8AD3FJ0JKEK7` sha `134eeab` recipe `2cb9edb` state COMPLETED used 0:10:53 (est. $0.615) -> `artifacts/results/s02-x128-h-s2/` (16 files, 97.3 KB)
- 2026-11-25 harvested `s02-rescue-s2` job `fc-01M87M45S29HAWZ6VYJ8ZSAR9B` sha `16ff72f` recipe `aabbdfe` state COMPLETED used 4:00:48 (est. $13.608) -> `artifacts/results/s02-rescue-s2/` (14 files, 115.8 KB; SKIPPED over the cap: ['rounds.jsonl'])
- 2026-11-25 harvested `s02-rescue-s3` job `fc-01M87M48KSKCYPBJ3VENJSEEGJ` sha `16ff72f` recipe `ab15c0c` state COMPLETED used 3:05:28 (est. $10.480) -> `artifacts/results/s02-rescue-s3/` (14 files, 115.8 KB; SKIPPED over the cap: ['rounds.jsonl'])
- 2026-11-25 harvested `s02-hx-rescue` job `fc-01M87M4CN2SH3S8JF2AVZ23QSW` sha `16ff72f` recipe `115ddb3` state CANCELLED used 0:00:00 (est. $0.000) -> `artifacts/results/s02-hx-rescue/` (0 files, 0.0 KB)
- 2026-11-25 harvested `s02-hx128-s2` job `fc-01M87VGX8FHY6K00HPZG5FZY91` sha `4aa9a20` recipe `bd7a31b` state COMPLETED used 2:19:44 (est. $7.896) -> `artifacts/results/s02-hx128-s2/` (8 files, 43.1 KB)
- 2026-11-25 harvested `s02-hx-rescue` job `fc-01M87VHWD1XQJ0445DHSRRFKWV` sha `d517ab2` recipe `17dd302` state CANCELLED used 0:00:00 (est. $0.000) -> `artifacts/results/s02-hx-rescue/` (0 files, 0.0 KB)
- 2026-11-25 harvested `s02-hx128-s3` job `fc-01M87XY6GN3Y7GAAETSXQ51HSJ` sha `66e3865` recipe `11e7d46` state COMPLETED used 1:10:35 (est. $3.989) -> `artifacts/results/s02-hx128-s3/` (8 files, 42.9 KB)
- 2026-11-25 harvested `s02-wbx-01` job `fc-01M889DAV57WGRSXT7REZHE8RF` sha `5952e23` recipe `ddbeb48` state COMPLETED used 0:00:13 (est. $0.000) -> `artifacts/results/s02-wbx-01/` (22 files, 231.5 KB)
- 2026-11-25 harvested `s02-wbx-02` job `fc-01M889DD6AMVRHSBVCA57090YG` sha `5952e23` recipe `ea17ed1` state COMPLETED used 0:00:12 (est. $0.000) -> `artifacts/results/s02-wbx-02/` (18 files, 293.7 KB)
- 2026-11-25 harvested `s02-wbx-03` job `fc-01M889DG68HWEX1WE7YN0RA8C5` sha `5952e23` recipe `2bdcc18` state COMPLETED used 0:00:10 (est. $0.000) -> `artifacts/results/s02-wbx-03/` (10 files, 185.1 KB)
- 2026-11-25 harvested `s02-wbx-04` job `fc-01M889DKDCJZXQ9FA9YB6QJDN3` sha `5952e23` recipe `5c7ade7` state COMPLETED used 0:00:10 (est. $0.000) -> `artifacts/results/s02-wbx-04/` (10 files, 246.3 KB)
- 2026-11-25 harvested `s02-hx-rescue` job `fc-01M889AAV9DNMNH77FX3MCDZ5X` sha `2802a17` recipe `17dd302` state COMPLETED used 1:04:31 (est. $3.646) -> `artifacts/results/s02-hx-rescue/` (4 files, 17.0 KB)
- 2026-11-25 harvested `s02-runs-hashes` job `fc-01M88D0W1X0FPNY5SHP6R2TR2F` sha `ef8ae9c` recipe `b8177a4` state COMPLETED used 0:03:39 (est. $0.027) -> `artifacts/results/s02-runs-hashes/` (3 files, 206.1 KB)
