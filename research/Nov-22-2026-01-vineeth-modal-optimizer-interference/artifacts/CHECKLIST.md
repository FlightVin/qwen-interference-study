# CHECKLIST — study `Nov-22-2026-01-vineeth-modal-optimizer-interference` — the live execution plan

<!-- The best current plan to the success criteria of PROJECT.md; not a history.
     Marks: [x] done  [~] active  [!] blocked  [ ] pending.
     Decompose active stages into concrete, testable subtasks with the command or check that proves each.
     Later stages may stay abstract until you reach them. Include controls, ablations, audits and reporting. -->

## 0. Owner instructions (NON-NEGOTIABLE items first)
- [ ] <instruction> (source: PROJECT.md amendment <id>)

## 1. Setup
- [ ] `mx setup` passes; `mx doctor` shows no BAD line
- [ ] Self-tests pass (`harness/selftest/`): pinning, chaining, GPU
- [ ] Code for this study is in `src/` with unit tests that pass on the laptop (CPU)
- [ ] Data is on the `/data` Volume; its identity (SHA-256) is recorded in FINDINGS.md
- [ ] Canary of the first run family: one short real run; first metrics line read; cost per round measured

## 2. <stage>
- [ ] <task>

## Reporting
- [ ] Audit before the final report (`artifacts/audits/`)
- [ ] `reports/report.md`, `reports/handover.md`
- [ ] `mx harvest` complete; `mx cost --metered` recorded; `mx freeze`
