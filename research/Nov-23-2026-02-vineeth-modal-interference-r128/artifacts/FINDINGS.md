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
- 2026-11-24 harvested `s02-tests` job `fc-01M87CQXNW8E8DX5MBYBYCTJ15` sha `89842f5` recipe `f5c76ee` state FAILED used 0:01:39 (est. $0.014) -> `artifacts/results/s02-tests/` (7 files, 61.3 KB)
- 2026-11-24 harvested `s02-tests` job `fc-01M87CXBW82H1YHMZ40QWGCZ0A` sha `55ab686` recipe `4376059` state COMPLETED used 0:01:36 (est. $0.014) -> `artifacts/results/s02-tests/` (9 files, 63.9 KB)
