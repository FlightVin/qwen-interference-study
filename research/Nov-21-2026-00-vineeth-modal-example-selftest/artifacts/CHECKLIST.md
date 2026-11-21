# CHECKLIST — study `Nov-21-2026-00-vineeth-modal-example-selftest` — all items closed 2026-11-21

Marks: [x] done  [~] active  [!] blocked  [ ] pending.

## 0. Owner instructions
- [x] NON-NEGOTIABLE: spend under 0.10 USD (metered 0.018 USD; F8)
- [x] Records only under `research/<ID>/artifacts` and `research/<ID>/reports`

## 1. Setup
- [x] `bin/mx-test`: 14 offline tests pass
- [x] `bin/mx setup`: Volumes `qis-mx`, `qis-data`, `qis-hf` exist; app `qis-nov21-00` deployed; `mx doctor` clean

## 2. Family A — self-tests (first round at `e404213`, final round at `2a2ddf0`)
- [x] `mx-smoke`: `pinned` true (F1)
- [x] `mx-smoke-dep`: `ran_after_parent` true (F2)
- [x] `mx-smoke-resume`: attempt 2, `resumed` true (F3)
- [x] `mx-smoke-gpu`: Tesla T4, idle (F4)
- [x] Final round after the last runner change (D4): all four COMPLETED

## 3. Family B — control behaviour and image
- [x] `t-budget` refused with status 2, no ledger row (F5)
- [x] `t-sleep`: RUNNING after `mx deploy --force` (F6)
- [x] `t-sleep`: first cancel killed the container at once → D3 → second cancel clean (F6)
- [x] `env-grpo-import`: versions as predicted (F7); `envs/grpo/pip-freeze.txt` saved

## 4. Defects found and fixed (IMPLEMENTATION-LOG.md)
- [x] `dirty_paths` dropped the first character of the first path
- [x] Billing report tags arrive as a JSON string
- [x] A crashed attempt was counted as 0 s
- [x] A cancelled run had no used time
- [x] `--when-complete` counted old submissions of an expid
- [x] `mx freeze` wrote an unreadable `study.toml`

## Reporting
- [x] Audit: `artifacts/audits/2026-11-21.md`
- [x] `reports/report.md`, `reports/handover.md`
- [x] `mx harvest` complete; `mx cost --metered` recorded (F8); `mx freeze`
