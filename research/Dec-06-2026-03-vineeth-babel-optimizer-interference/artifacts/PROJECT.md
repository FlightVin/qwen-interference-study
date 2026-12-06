# PROJECT — Optimizer interference under GRPO on CMU Babel (study Dec-06-2026-03)

The mandate is [`OWNER-INSTRUCTIONS.md`](OWNER-INSTRUCTIONS.md) (saved verbatim, 2026-12-06). It is the first
owner amendment and overrides every older setting. This file states how the study carries it out. The
hypotheses, endpoints, metric definitions and controls below were written on 2026-12-06, before any training
outcome existed.

## Objective
Find whether adding hard, unrelated puzzles (R) slows GRPO learning of hard math (H). Then find how much of any
slowdown comes from gradient direction, gradient clipping, optimizer state, or sparse reward. Test this for four
optimizers (momentum SGD, Adam, SOAP, Muon) in four phases: Qwen3-1.7B and Qwen3-4B, each with thinking off and on.

## Success criteria
1. All 64 trajectories finish 64 rounds (4 phases × 4 optimizers × {H, H+R} × seeds {0, 1}), with every step
   logged, or each gap is disclosed with its cause.
2. Per phase, four verified data manifests (math/puzzle × train/held-out, 64 items each) that follow the
   eligibility rule exactly, and 128 fresh baseline draws per selected item.
3. Every diagnostic in "Endpoints and diagnostics" exists for every run, with its coverage reported.
4. Two reviewed reports: `reports/initial/report.{md,pdf}` (Phase A, delivered before B–D primary training) and
   `reports/final/report.{md,pdf}` (all phases), each with a tested build command.
5. Reproducibility from a clean checkout; reports reconciled with the ledger.

## Hypotheses (pre-registered 2026-12-06)
- **H1 (outcome).** For Adam, H+R learns math more slowly than H: the mean paired difference of round math
  success over rounds 1–64 is negative.
- **H2 (mechanism, Adam).** The slowdown comes mainly from the shared second moment, not from gradient
  conflict. Prediction: the optimizer-corrected cosine between g_H and g_R stays near 0. The per-block ratio of
  math update norms (H+R over H) tracks √s, where s = sum(v_H)/sum(v_H+v_R). Clipping changes the ratio by a
  smaller factor than √s does.
- **H3 (optimizer dependence).** The size of the slowdown depends on how each rule normalises updates:
  - SGD has no normalisation. It should show little state interference; the effect is clipping only.
  - Muon normalises each matrix's whole update, so a silent math step still moves the weights at full scale.
    The math share of the momentum sets the math direction share.
  - SOAP should behave like Adam in its eigenbasis.
  These are exploratory predictions. Each optimizer's analogous share is defined below.
- **H4 (signal).** Puzzles with few successes produce few mixed groups. The puzzle share of the optimizer
  state is therefore smaller with hard puzzles than with the easy puzzles of study 01, and the math slowdown
  is smaller.
- **H0.** Each of H1–H4 can fail. A null or reversed effect is reported in the same way as a positive one.

## Endpoints and diagnostics (definitions fixed before training)
- **Primary outcome.** Round r math success is the fraction correct over all 128 math answers sampled at the
  start of round r, before its updates (after 4(r−1) steps). The paired effect per phase, optimizer and seed
  is mean over r = 1..64 of (success_HR − success_H), in percentage points. Negative means slower. Both seeds
  are reported, with their mean.
- **Stall rule.** Use non-overlapping 8-round blocks b = 1..8. Flag blocks b and b+1 when:
  - mixed math rises by at most 2 points from block b to block b+1; and
  - mixed math trails H by at least 5 points in both blocks.

  Also report onset, depth, duration, recovery and threshold sensitivity (1/3 points; 3/7 points).
  Threshold reach is the first two consecutive blocks with success ≥ 10% (and ≥ 20%), censored at block 8.
- **Signal.** For each step, task and group, record all-wrong, mixed and all-right outcomes. A group gives a
  nonzero gradient only when it is mixed and has non-empty answers. The expected mixed frequency is
  1 − p¹⁶ − (1 − p)¹⁶, with p taken from the item's 128 baseline draws. Track first success, forgetting (an
  item that loses all successes), recovery, entropy (mean token entropy of answers in signal groups),
  lengths, truncation and grader statuses.
- **Policy drift.** Record these by task and step position 1–4, over the answers with nonzero advantage:
  - k3 KL(behavior‖current) per token;
  - the maximum, minimum and mean |log ratio|, and the fraction of ratios > 2;
  - the fraction of tokens with |ρ−1| > 0.2;
  - the fraction of tokens where the clipped surrogate is active;
  - the update norm.

  At step 1 the ratio must be 1 up to kernel nondeterminism; its deviation is logged.
- **Geometry.** Global quantities are computed over unique parameters (the tied embedding and LM head counted
  once), in fp64:
  - ‖g_H‖, ‖g_R‖, g_H·g_R and the signed cosine;
  - the absolute overlap Σ|g_H g_R| / (‖g_H‖‖g_R‖) and the fraction of coordinates with a negative product;
  - the cross term 2 g_H·g_R;
  - the norm share ‖g_H‖/(‖g_H‖ + ‖g_R‖) and the squared-norm (energy) share ‖g_H‖²/(‖g_H‖² + ‖g_R‖²);
  - all of these per layer (L00..Lnn, embed, norm).

  Within-task cancellation is g1·g2 between a task's two problem gradients. A cosine is missing (null) when a
  norm is 0, never 0. Energy ratios over blocks are sums over all steps, silent steps included.
- **Clipping.** Record the pre-clip norm, the clip coefficient c = min(1, 1/(‖g_H + g_R‖ + 1e-6)), the
  post-clip norm and whether clipping occurred. In H+R runs also record the coefficient that the math
  gradient alone would get at the same weights. This is a local comparison only; it is not the H run.
- **Optimizer correction.** Compute the cosine of g_H and g_R after the same frozen pre-step transform:
  - Adam (and the Muon fallback): divide by sqrt(v̂_{t−1}) + ε;
  - SOAP: rotate into the pre-step eigenbasis and divide by sqrt(v) + ε;
  - SGD: the identity.

  Then compute the cosine of the attributable updates u_H and u_R, with u = u_H + u_R exactly for SGD
  (momentum split), Adam and SOAP (the task first moment through the realised denominator and basis).
- **Actual motion.** u = weights before − weights after. Record:
  - ‖u‖, ‖u‖/‖θ‖, ‖u_H‖ and ‖u_R‖;
  - g_H·u, g_H·u_H, g_H·u_R, g_R·u_R and g_R·u_H;
  - the update energy by rule group (matrix, fallback, vector) and the parameter fractions;
  - the momentum share ‖b_H‖²/(‖b_H‖² + ‖b_R‖²) for SGD and Muon.

  The finite-change check compares ΔL_H on the step's math answers with −g_H·u (replay steps).
- **Nonlinear attribution (all rules, replay steps).** From cloned pre-step state, compute U(∅), U(H), U(R)
  and U(HR), with fixed joint clipping (fx) and with recomputed subset clipping (rc). Record:
  - the carry U(∅) and the interaction I;
  - φ_H, φ_R and the residual of U(∅) + φ_H + φ_R − U(HR);
  - the residual between the replayed and the live update.

  In H runs, record U(∅) and φ_H = U(H) − U(∅). This is an attribution convention; it does not remove
  history in the state.
- **Square-root test (Adam).** Track the per-coordinate EMAs v_H and v_R on clipped inputs with Adam's
  clock. Track v_X on a fixed subset of tensors (layers 0, middle, last, and the embedding) and check
  v = v_H + v_R + 2v_X there. Elsewhere v_X is derived from v. Record:
  - the coordinate share s = Σv_H/Σ(v_H + v_R) per step and per layer;
  - the scalar EMA share computed from task energies.

  Block ratio = Σ_32 steps ‖u_H‖ (H+R) / Σ_32 steps ‖u‖ (paired H), silence included. Compare it with √s:
  calibration, residuals by seed, per-active-gradient motion and net displacement. Compare with the
  frequency × magnitude estimate in Section 4 of Bhat and Goyal.
- **Generalization.** Both held-out sets (64 items × 16 draws) are evaluated after the updates of rounds 16,
  32, 48 and 64, in both conditions (H runs include puzzle retention). The phase baseline uses the same
  seeds, from one shared job. The common panel (64 math + 64 puzzle, unscreened) is evaluated at baseline
  and after step 256. Where feasible, a sensitivity check covers the part of the 301-item set that is
  disjoint from training.

## Controls and fairness
- Within a phase and seed, math item IDs, order, step positions and sampling seeds are identical across H,
  H+R and every optimizer. Seeds are derived from (phase, purpose, seed, task, item, round, draw).
- Every run starts from the original pinned weights. One configuration per optimizer and phase is frozen
  before the primary runs, from training-only pilots with independent seeds (100, 101). Pilots are labelled
  and kept apart.
- Weak seeds are never replaced. A run is never stopped because reward is low.

## Constraints
- Compute is CMU Babel only (account `msimchow`, `general/normal` 8 GPUs, `preempt/preempt_qos` 24 GPUs). No
  Modal spend. There is no additional GPU-hour cap.
- Precision policy (non-negotiable): fp32 weights, gradients and optimizer states; bf16 autocast for forward and
  backward; fp32 log-probabilities, ratios, losses, clipping and updates; bf16 copies for vLLM.
- Storage: `/data/user_data/vineethb` is 500 GB (305 GB free on 2026-12-06). Keep one rolling checkpoint per
  run, delete it after the run completes, and keep the final bf16 weights.
- Held-out outcomes never drive any decision. Development items drive the decoding caps, puzzle levels and
  learning rates.

## How a run executes
- Environment: `. research/<ID>/bin/boi-env.sh` (the venv `$PROJ_DATA/venv`, Python 3.12, vllm 0.31.0,
  torch 2.13.0, transformers 5.10.4, math-verify 0.9.0, reasoning-gym 0.1.25).
- Candidates and roles: `python -m boi.build_candidates` (CPU, once).
- Screening: `python -m boi.screen --phase A --task math --roles train,heldout --mode screen --shard i --nshards N --out DIR`.
- Training: `python -m boi.run --phase A --rule adam --lr 2e-6 --cond HR --seed 0 --run-id A-adam-HR-s0`.
- Tests: `python -m pytest code/tests` (CPU) and `python -m boi.smoke` (GPU).

## Data and paths
- `PROJ_DATA=/data/user_data/vineethb/research/Dec-06-2026-03-vineeth-babel-optimizer-interference`
  - `candidates/` (frozen roles), `phase{A..D}/screen/`, `phase{A..D}/selected/`, `phase{A..D}/runs/<run-id>/`
- Pins: Qwen3-1.7B `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, Qwen3-4B
  `1cfa9a7208912126459214e8b04321603b3df60c`, Omni-MATH `40ba231d8f16e29ecd40e6407e2c8640145a8f62`.

## What a finished experiment must emit
- Screening: per-shard summaries (k, n and censoring per item) and the effective decoding config.
- Training: `rounds.jsonl`, `groups.jsonl`, `steps.jsonl` (without per-layer detail when large), `evals.jsonl`,
  and the `run_start_*.json` record.

## Amendments
- A0 (owner, 2026-12-06): the full mandate, saved verbatim in `OWNER-INSTRUCTIONS.md`.
