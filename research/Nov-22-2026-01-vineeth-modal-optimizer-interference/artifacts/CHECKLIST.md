# CHECKLIST — study `Nov-22-2026-01-vineeth-modal-optimizer-interference` — the live execution plan

Marks: [x] done  [~] active  [!] blocked  [ ] pending.

## 0. Owner instructions (NON-NEGOTIABLE)
- [ ] Stay inside $250 (`mx cost`); never `--over-budget`.
- [ ] Keep every control of PROJECT.md sections 3–8; a forced change applies to the whole comparison (DECISIONS).
- [ ] All results by end of 2026-11-27; report, handover, audit pushed by 2026-11-28.
- [ ] Commit to main and push after every change. Contact the owner only for the 4 cases of PROJECT.md §0.
- [ ] NON-NEGOTIABLE (owner 2026-11-23): all Adam state fp32 (m, v, both states; CPU fallback too). Verified for
      every run so far: checkpoint sizes 27.53 / 34.41 GB = all-fp32 prediction (F10).
- [~] NON-NEGOTIABLE (owner 2026-11-23): two-hour review (a–g) → `artifacts/log/reviews.md`, until `mx freeze`.
      Scheduled as session cron job (every 2 h at :17); a new session must re-create it (CronCreate).

## 1. Setup
- [x] Self-tests pass under this study (results/mx-smoke*)
- [x] Old-log analysis (§8 "old runs") → F6
- [x] Port code to `src/` (trainer, arms, schedule, data, evaluation, W&B, pool builder)
- [x] `s01-tests`: unit tests (24 pass incl. separate-state equivalence), fake e2e of all 13 arms, resume test,
      `pip freeze` → copy to `envs/grpo_wb/pip-freeze.txt`
- [x] `s01-canary` (A100-80GB): easy probes; 3 rounds u and usep; ckpt + resume; sync check; W&B; eval classes
      → seconds/$ per round and per eval, peak memory → CARD.md; budget table → DECISIONS
- [x] GPU: A100-80GB for all runs (D18)
- [x] `s01-pools`: hard puzzles (train, held-out), probes; easy held-out → manifests in FINDINGS; read the
      hand-reading sample of hard-puzzle answers
- [x] `s01-base-eval` (round 0, F11): all four held-out sets + hard training at 16, MATH-500 at 4
- [ ] `reports/build/wandb_pull.py` + CPU export recipe

## 2. Core (start by end of 2026-11-24)
- [~] `h`, `u`, `usep` seed 2 (`d56499d`, submitted ~23:14 EST 11-22); first round lines read 23:35: u = usep in round 1
      (as required), h differs only through vLLM batch composition
- [~] `h`, `u`, `usep` seed 3 (`70d5dd1`, submitted ~23:37 EST; training code identical to `d56499d`)
- [ ] Per run after finish: rounds.jsonl has each round once; harvest; W&B export

## 2b. Extension to round 64 (owner 2026-11-22, D19) and submission queue
Study cap: 8 active GPU runs (waiting `after=` runs count). Submit each item when a slot frees, in this order:
- [~] `s01-h-s2-x64`, `s01-u-s2-x64` (submitted, waiting on parents)
- [ ] `s01-usep-s2-x64`, `s01-h-s3-x64`, `s01-u-s3-x64`, `s01-usep-s3-x64` (submit when the parent finishes)
- [ ] `s01-hyoked-s2` (64 rounds, after h/u-s2-x64; D20) → read its first round → `s01-hyoked-s3`
- [ ] second wave (§3), then seed 4 of the core + its x64 if money allows (D21 rule at each review)

## 3. Second wave
- [ ] `hyoked` s2 as soon as `h`,`u` s2 finish (review 1), s3 after seed 3: μ_r file → Volume + results; validity check; `hyoked2` if needed
- [ ] `uh`, `uhsep` s2, s3; `phard` s2 (need hard pools)
- [ ] `peasy` s2; `ub2`, `hb2`, `hevent` s2; `unoclip`, `ualt` s2 (12 rounds)
- [ ] `h`, `u`, `usep` seed 4

## 4. Analysis (write as results arrive)
- [ ] `reports/build/analysis.py`: R, S per block; H1–H7 tests; competing explanations (length, truncation,
      format; projections; total step; noise floor N)
- [ ] Figures of PROJECT.md §9

## 5. Follow-up (2026-11-26/27) — designed from results, predictions in FAMILIES first

## Reporting
- [ ] Audit (`artifacts/audits/<date>.md`)
- [ ] `reports/report.md`, `reports/handover.md`
- [ ] Delete non-core full checkpoints (record); `mx harvest`; `mx cost --metered`; `research/README.md`; `mx freeze`
