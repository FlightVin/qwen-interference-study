# STATE — study Dec-06-2026-03 (2026-12-06)

Objective: does adding hard puzzles slow GRPO math learning, and which mechanism (direction, clipping,
optimizer state, sparse reward) explains it, across SGD/Adam/SOAP/Muon and four model/thinking phases.

Established:
- Harness works on Babel (self-tests passed). Environment built (vllm 0.31.0, torch 2.13.0).
- Storage deletion target absent; nothing deleted. 304 GB free on /data/user_data/vineethb (23:28Z; this study uses 20 GB).
- All four rules pass GPU canaries; matched-KL LR calibration rule (DECISIONS); runs pinned to L40S.
- Mining (Phase A): Omni-MATH screen complete and fills every bin; puzzles fill every bin; AIME expansion 1/4 done.
- Prior studies: shared Adam state cut the math step ~√s with easy puzzles; corrected cosine ≈ 0.

Uncertain / risks:
- GPU memory: 48 GB GPUs dominate the general pool; trainer streams optimizer/diagnostic state from host memory.
- Storage: rolling checkpoints of 16 concurrent runs may exceed free space (SOAP ~66 GB each). Measure first.
- Preempt GPU queue is slow (RTX PRO 6000 nearly full).

Next actions: selection (waits on 3 AIME shards, ETA ~23:30Z) → grader audit → chained baselines, phase eval and
12 LR pilots → freeze configs → Phase A primary matrix (16 runs).
