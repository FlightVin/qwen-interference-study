# Context memo

Purpose: let a restarted orchestrator resume this study in five minutes. The mandate is
[`OWNER-INSTRUCTIONS.md`](OWNER-INSTRUCTIONS.md); it wins wherever older studies differ.

- **Study.** `Dec-06-2026-03-vineeth-babel-optimizer-interference`, branch `babel-optimizer-interference`.
  Does adding hard puzzles (R) slow GRPO learning of hard math (H), and how much of the slowdown comes
  from gradient direction, clipping, optimizer state or sparse reward? Four optimizers (momentum SGD,
  Adam, SOAP, Muon) × H vs H+R × seeds 0,1 × 64 rounds, in four phases (Qwen3-1.7B/4B, thinking off/on).
- **Compute.** CMU Babel through the Slurm harness in `slurm-agentic-engineering/` (a nested,
  git-excluded clone). No Modal spend. Account `msimchow`; pools `general/normal` and `preempt/preempt_qos`.
- **Launcher.** Every harness command runs as `research/<ID>/ae-run <cmd>` (sources `env.sh`).
  Workspace (`AE_HOME`) is `artifacts/`. Volatile records (`state/`, `results/`, `log/`, `inv/`,
  `reviews/`, `config.sh`) are git-excluded; `bin/snapshot` copies them into `artifacts/snapshots/`.
- **Prior work.** Study `Nov-22-2026-01` (Adam share effect, easy puzzles, separate Adam states restore
  the math step) and `Nov-23-2026-02` (128 rounds, 301 held-out items). Code base: `src/ri/`.
- **Restart.** Read `state/STATE.md`, `state/CHECKLIST.md`, `cluster/CARD.md`, `PROJECT.md`; run
  `ae-run ae status`; rearm `ae-watch`; recreate the hourly review (see `RESTART.md`).
