# CHECKLIST — study Dec-06-2026-03 (live plan)

## 0. Owner instructions
- [x] Mandate saved verbatim (`OWNER-INSTRUCTIONS.md`) — NON-NEGOTIABLE items: precision policy; no Modal spend;
      never replace weak seeds; held-out never drives decisions; Phase A report before B–D primary training.

## 1. Setup
- [x] Branch, study folder, launcher (`env.sh`, `ae-run`), harness init, `config.sh`, `ae setup`/`doctor`
- [x] Self-tests `ae-smoke`, `ae-smoke-dep`, `ae-smoke-gen` passed
- [ ] ACTIVE: preemption-recovery test `boi-preempt-test` (preempt GPU queue slow; requeue it once `count` runs)
- [x] Storage deletion: target absent on verified mount; recorded (DECISIONS)
- [x] Env build: venv + model and dataset pins
- [ ] Register study in `research/README.md` on main
- [ ] Hourly review scheduler: test wake verified; limitation (fires only when the session is idle) documented

## 2. Implementation and verification
- [ ] ACTIVE: CPU tests (optimizer references; trainer invariants; resume) — `boi-cpu-tests`
- [ ] ACTIVE: GPU smoke (driver, vLLM, effective decoding, templates, throughput) — `boi-gpu-smoke`
- [ ] Trainer GPU canary: 2 rounds × each rule × {H, HR} on real items; dtype audit; memory; timing
- [ ] Precision audit file `audits/implementation-audit.md` (dtypes, optimizer internals, checkpoint fidelity)
- [ ] Eight-round audit per arm: pairing, coverage, 32 steps
- [ ] Interrupted vs uninterrupted resume on GPU (real model, 2 rounds)

## 3. Phase A data (blocks Phase A training only)
- [ ] ACTIVE: candidate universes + frozen roles (`boi-cpu-tests` phase 2)
- [ ] Puzzle level pilot on dev items (16 draws), choose levels to screen
- [ ] Math screen (train, held-out pools), 64 draws, stop at 6th success
- [ ] Puzzle screen (chosen levels)
- [ ] Grader audit: >= 24 answers per family; zero-success grader-defect checks; boundary tests k=5/6
- [ ] Seeded balanced selection (10/11 per k), manifests with hashes; 128 baseline draws; panel; phase baseline eval

## 4. Phase A optimizer calibration (training-only pilots, seeds 100/101)
- [ ] Adam reference 2e-6 stability check; SGD, SOAP, Muon LR grids (small log range); freeze configs

## 5. Phase A primary matrix (16 runs) and analysis; reviewed initial report
## 6. Phases B–D: cap pilots (thinking), mining, calibration, matrices; final report
## 7. Close-out: reconcile 64 trajectories with ledger; clean-checkout reproduction; stop reviews
