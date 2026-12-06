# CHECKLIST — study Dec-06-2026-03 (live plan)

## 0. Owner instructions
- [x] Mandate saved verbatim (`OWNER-INSTRUCTIONS.md`) — NON-NEGOTIABLE items: precision policy; no Modal spend;
      never replace weak seeds; held-out never drives decisions; Phase A report before B–D primary training.

## 1. Setup
- [x] Branch, study folder, launcher (`env.sh`, `ae-run`), harness init, `config.sh`, `ae setup`/`doctor`
- [x] Self-tests `ae-smoke`, `ae-smoke-dep`, `ae-smoke-gen` passed
- [x] Preemption recovery (job 11418650): requeued mid-phase; `once` ran once; `count` resumed from 60 on another node; final 240
- [x] Storage deletion: target absent on verified mount; recorded (DECISIONS)
- [x] Env build: venv + model and dataset pins
- [x] Register study in `research/README.md` on main (4eb3659)
- [x] Hourly review scheduler: test wake fired 2026-12-06T19:24Z (late: fires only when idle); hourly job dc8c5b57 at :13 (+jitter) confirmed by CronList; limitation in reviews/README.md

## 2. Implementation and verification
- [x] CPU tests 37/37 (job 11419110, commit d42a604)
- [x] GPU smoke (L40S, driver 610, decoding exact, templates OK, 8.8K tok/s)
- [x] Trainer GPU canaries (dev items, H+R, 3 rounds incl. checkpoint/resume) for all four rules pass (audit §3–4)
- [x] GPU resume fidelity: confounded by kernel nondeterminism across node types → L40S pin + separate math call (DECISIONS)
- [ ] Precision audit file `audits/implementation-audit.md` (dtypes, optimizer internals, checkpoint fidelity)
- [ ] Eight-round audit per arm: pairing, coverage, 32 steps
- [ ] Interrupted vs uninterrupted resume on GPU (real model, 2 rounds)

## 3. Phase A data (blocks Phase A training only)
- [x] Candidate universes + frozen roles (rebuilt once before screening; DECISIONS)
- [x] Puzzle level pilot on dev items; levels chosen (DECISIONS)
- [x] Math screen 12/12 complete; every bin of both splits filled from Omni-MATH alone
- [ ] ACTIVE: AIME expansion screen (929 candidates; 1/4 shards done, 3 running); selection waits on it
- [x] Puzzle screen wave 1 complete; every bin of both splits filled (wave 2 not needed)
- [ ] Grader audit: >= 24 answers per family; zero-success grader-defect checks; boundary tests k=5/6
- [ ] Seeded balanced selection (10/11 per k), manifests with hashes; 128 baseline draws; panel; phase baseline eval

## 4. Phase A optimizer calibration (training-only pilots, seeds 100/101)
- [ ] Adam reference 2e-6 stability check; SGD, SOAP, Muon LR grids (small log range); freeze configs

## 5. Phase A primary matrix (16 runs) and analysis; reviewed initial report
## 6. Phases B–D: cap pilots (thinking), mining, calibration, matrices; final report
## 7. Close-out: reconcile 64 trajectories with ledger; clean-checkout reproduction; stop reviews
