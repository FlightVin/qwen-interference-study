# STATE — study Dec-06-2026-03 (2026-12-06)

Objective: does adding hard puzzles slow GRPO math learning, and which mechanism (direction, clipping,
optimizer state, sparse reward) explains it, across SGD/Adam/SOAP/Muon and four model/thinking phases.

Established:
- Harness works on Babel (self-tests passed). Environment built (vllm 0.31.0, torch 2.13.0).
- Storage deletion target absent; nothing deleted. 447 GB free on /data/user_data/vineethb (owner-authorised cleanup, 2026-12-07).
- All four rules pass GPU canaries; matched-KL LR calibration rule (DECISIONS); runs pinned to L40S.
- Phase A data final: selection v2 after grader audit (audits/phaseA-grader-audit.md); puzzle baselines and round-0
  eval done (math held-out 4.1%, puzzle held-out 3.2%); math baselines running.
- Prior studies: shared Adam state cut the math step ~√s with easy puzzles; corrected cosine ≈ 0.

Uncertain / risks:
- GPU memory: 48 GB GPUs dominate the general pool; trainer streams optimizer/diagnostic state from host memory.
- Storage: rolling checkpoints of 16 concurrent runs may exceed free space (SOAP ~66 GB each). Measure first.
- Preempt GPU queue is slow (RTX PRO 6000 nearly full).

Next actions: LR pilots (12, running/queued, ETA ~03:00Z) → matched-KL choice per rule → freeze configs →
Phase A primary matrix (16 runs, two waves of 8 on general L40S).