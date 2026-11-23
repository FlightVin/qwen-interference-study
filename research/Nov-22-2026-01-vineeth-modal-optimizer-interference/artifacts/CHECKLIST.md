# CHECKLIST — study `Nov-22-2026-01-vineeth-modal-optimizer-interference` — the live execution plan

Marks: [x] done  [~] active  [!] blocked  [ ] pending.

## 0. Owner instructions (NON-NEGOTIABLE)
- [ ] Stay inside $280 (raised from $250, owner 2026-11-23 08:39 EST; `mx cost`); never `--over-budget`.
- [ ] Keep every control of PROJECT.md sections 3–8; a forced change applies to the whole comparison (DECISIONS).
- [ ] All results by end of 2026-11-27; report, handover, audit pushed by 2026-11-28.
- [ ] Commit to main and push after every change. Contact the owner only for the 4 cases of PROJECT.md §0.
- [ ] NON-NEGOTIABLE (owner 2026-11-23): all Adam state fp32 (m, v, both states; CPU fallback too). Verified for
      every run so far: checkpoint sizes 27.53 / 34.41 GB = all-fp32 prediction (F10).
- [x] NON-NEGOTIABLE (owner 2026-11-23): two-hour review (a–g), reviews 1–9; cycle ended at the owner's request (§16) → `artifacts/log/reviews.md`, until `mx freeze`.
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
- [x] W&B export: batches 1–8 (41 W&B runs, every training run of the study); batch 1 (core s2, s3 rounds 1–48) in `artifacts/wandb/`, matches rounds.jsonl (144 values, 0 difference); more batches as runs end

## 2. Core (start by end of 2026-11-24)
- [x] `h`, `u`, `usep` seed 2 (48 rounds; harvested; F14, F18)
- [x] `h`, `u`, `usep` seed 3 (48 rounds; harvested; F16, F18)
- [x] `h`, `u`, `usep` seed 4 + x64 (F23, F24)
- [~] Per run after finish: rounds.jsonl has each round once (checked in every recipe); harvest; W&B export

## 2b. Extension to round 64 (owner 2026-11-22, D19) and submission queue
Study cap: 24 active GPU runs (owner 2026-11-23, D22); the $250 guard counts every active run at full `time=`.
- [x] nine `-x64` extensions (seeds 2–4), rounds 1–64 once each (F20, F24)
- [x] `hyoked` s2, s3 and `hyoked2` s2 (F21, F26, F27)
- [ ] second wave (§3), then seed 4 of the core + its x64 if money allows (D21 rule at each review)

## 3. Second wave — done: peasy, phard, ub2, hb2, unoclip, ualt, uh s2, uhsep s2 (F12, F13, F15, F17). Running: hevent s2, uh s3, uhsep s3, hyoked s2
- [ ] `hyoked` s2 as soon as `h`,`u` s2 finish (review 1), s3 after seed 3: μ_r file → Volume + results; validity check; `hyoked2` if needed
- [ ] `uh`, `uhsep` s2, s3; `phard` s2 (need hard pools)
- [ ] `peasy` s2; `ub2`, `hb2`, `hevent` s2; `unoclip`, `ualt` s2 (12 rounds)
- [ ] `h`, `u`, `usep` seed 4

## 4. Analysis (write as results arrive)
- [ ] `reports/build/analysis.py`: R, S per block; H1–H7 tests; competing explanations (length, truncation,
      format; projections; total step; noise floor N)
- [ ] Figures of PROJECT.md §9

## 5. Follow-up (2026-11-26/27) — designed from results, predictions in FAMILIES first
- [x] F-dose (D25): `hlr05` (F25), `hlr2` (F28)
- [~] F-core-more (D26): h, u, usep seeds 5 and 6, 48 rounds, submitted 06:25 EST 11-23 at `fc149e7` (trainer
      identical to seeds 2–4; `train.py` differs only in the early-preemption restart)
- [ ] Report the core comparison over seeds 2–6 per F-core-more's analysis rule

## Reporting
- [x] Audit (`artifacts/audits/2026-11-23-independent-review.md`, `2026-11-23-final-audit.md`)
- [x] `reports/report.md` (final draft), `reports/handover.md`
- [x] Report rewritten as a paper (owner §17, after the freeze; no compute): `reports/report.md` v2, 24 figures
      (`reports/build/paper_figs.py`, `style.py`), v1 archived; accuracy check `audits/2026-11-23-report-v2-accuracy.md`;
      fresh-reader text and figure checks run twice, findings fixed.
- [x] Delete non-core full checkpoints (record); `mx harvest`; `mx cost --metered` ($270.58); `research/README.md`; `mx freeze` (14:19 EST)
- [x] Local backup (owner 2026-11-23 §14), done 2026-11-23 14:00 EST: six full checkpoints (h, u, usep seeds 2–3, round 64) + traceability bundle
      + job working dirs → `~/qis-checkpoints/s01/` with Volume layout; manifest (path, size, SHA-256) verified against
      SHA-256 computed on the Volume; manifest committed to `artifacts/`. Result (`artifacts/backup/`): checkpoints
      6/6 hash-verified (165.2 GB); bundle 6,083/6,086 hash-verified (6.4 GB) + 3 annotated exceptions (two symlinks
      whose content is a verified file; the hashing job's own log). `~/qis-checkpoints/s01/` = 160 GiB. Before the
      wipe: re-sync `qis-mx/out` and `qis-mx/results` for jobs that ran after the hash snapshot (s01-hashes, s01-wbup-01).
- [x] Offline copies of all W&B charts (owner 2026-11-23): `reports/figures/wandb/{round,step}/` (168 metric plots, every
      training run) from the W&B exports in `artifacts/wandb/` (41 W&B runs); `reports/build/wandb_plots.py`.
      What is uploaded to W&B by the analysis run is saved too (`reports/tables/wandb_upload_tables.json`,
      `wandb_summary_updates.json`; figures are the PNGs in `reports/figures/`). Re-export W&B after the upload.
- [x] Final audit (owner §14; `audits/2026-11-23-final-audit.md`, F32, diagnostics D1–D10, W&B upload s01-wbup-01): all results, diagnostics, evaluations, metrics, plots, configurations and artifacts present,
      reproducible where practical, and logged to W&B; missing diagnostics generated and uploaded within budget.
- [x] **Complete Modal Cleanup (MANDATORY FINAL STEP, owner 2026-11-23 §14)** — done 2026-11-23 14:20 EST on the owner's approval (§16); D32. Preconditions, all required: every
      evaluation and diagnostic done; final report, audit and handover pushed; local download verified (manifest
      hashes match); **the owner has explicitly approved the final wipe in writing**. Then wipe all study-related and
      shared Modal resources so that no storage charges remain: Volumes `qis-data` (incl. phase2-main-study),
      `qis-mx` (code, out, results, run), `qis-hf` (model cache), all checkpoints, weights, caches and working
      directories, and any other billable resource (apps, secrets are not billed but list them). Record each deletion
      and the final `mx cost --metered`. **Nothing is deleted before the owner's explicit approval.**
