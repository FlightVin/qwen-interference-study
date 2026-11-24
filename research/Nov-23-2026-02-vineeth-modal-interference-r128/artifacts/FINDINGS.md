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
