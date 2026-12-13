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
1. All 96 trajectories finish 128 rounds (owner amendment 2, 2026-12-07; was 64) (4 phases × 4 optimizers × {H, H+R shared, H+R separate} × seeds {0, 1};
   the separate-state condition added by owner amendment 1 on 2026-12-07), with every step logged, or each gap is
   disclosed with its cause. Each trajectory has 512 combined updates, 16,384 math rollouts and (mixed conditions)
   16,384 puzzle rollouts. Runs start from the original weights; no final weights or optimizer states are kept.
2. Per phase, four verified data manifests (math/puzzle × train/held-out, 64 items each) that follow the
   eligibility rule exactly, and 128 fresh baseline draws per selected item.
3. Every diagnostic in "Endpoints and diagnostics" exists for every run, with its coverage reported.
4. Two reviewed reports: `reports/initial/report.{md,pdf}` (Phase A, delivered before B–D primary training) and
   `reports/final/report.{md,pdf}` (all phases), each with a tested build command.
5. Reproducibility from a clean checkout; reports reconciled with the ledger.

## Hypotheses (pre-registered 2026-12-06)
- **H1 (outcome).** For Adam, H+R learns math more slowly than H: the mean paired difference of round math
  success over rounds 1–64 is negative. (Amendment 2: the primary window becomes rounds 1–128; the pre-registered
  1–64 window is still reported, from the same 128-round runs.)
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
- **H5 (intervention; pre-registered 2026-12-07 ~14:00Z, before any separate-state run).** Separate optimizer
  states with independent clipping (condition H+R-sep):
  - Adam and SOAP: the math update is no longer scaled by a shared second moment, so ||u_H|| (H+R-sep) is close
    to ||u|| (H) per block (ratio near 1, against √s in shared H+R). The intervention effect (sep − shared) is
    positive, and the residual interference (sep − H) is closer to 0 than the shared interference.
  - SGD: separation alone changes nothing (identical gradient stream and coefficients give the same combined
    update), so any SGD effect comes from independent clipping. Expected small where clipping rarely binds.
  - Muon: each task is orthogonalised on its own, so the math update keeps full scale and the combined update
    is roughly the sum of two full-scale updates (larger movement than shared H+R). Effect on learning is
    exploratory; instability is possible and is reported as such.
  - Puzzle learning in H+R-sep is not worse than in shared H+R.
- **H0.** Each of H1–H5 can fail. A null or reversed effect is reported in the same way as a positive one.

## Endpoints and diagnostics (definitions fixed before training)
- **Primary outcome.** Round r math success is the fraction correct over all 128 math answers sampled at the
  start of round r, before its updates (after 4(r−1) steps). The paired effect per phase, optimizer and seed
  is mean over r = 1..128 of (success_HR − success_H), in percentage points (amendment 2; rounds 1–64 also
  reported as the pre-registered window). Negative means slower. Both seeds
  are reported, with their mean.
- **Stall rule.** Use non-overlapping 8-round blocks b = 1..16 (amendment 2; was 1..8). Flag blocks b and b+1 when:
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
  32, 48, 64, 80, 96, 112 and 128 (amendment 2), in both conditions (H runs include puzzle retention). The phase baseline uses the same
  seeds, from one shared job. The common panel (64 math + 64 puzzle, unscreened) is evaluated at baseline
  and after steps 256 (r64) and 512 (r128, amendment 2). Where feasible, a sensitivity check covers the part of the 301-item set that is
  disjoint from training.

## Separate-state condition (owner amendment 1, 2026-12-07)
- **Procedure.** One network, two optimizer states S_H, S_R initialised independently (fresh at round 1, original
  weights). Per step: g_H and g_R at the same weights (separate backward passes, fixed divisor 32 each);
  g'_T = g_T / max(1, ||g_T||); (u_T, S_T) = OptimizerStep(g'_T, S_T) for both tasks at every scheduled step (zeros
  for a silent task); θ ← θ − u_H − u_R. No combined clipping, no averaging or halving. Every gradient-dependent
  buffer is per task, including Muon's AdamW fallback (embedding/LM head, 1-D) and SOAP's GG/Q/m/v. Code:
  `boi.trainer.Trainer(separate=True)`, run with `--cond HRsep`.
- **Comparability.** Identical to the shared H+R run of the same phase, optimizer and seed: manifests, schedule,
  sampling seeds and engine calls, decoding, loss, frozen learning rate (not retuned or rescaled), precision,
  evaluation. Only state separation and clipping differ.
- **Counterfactual replay (fixed-gradient).** Within each separate-state run, persistent shadow states on a tensor
  subset (layers 0, 13, 27; coverage logged) receive the run's own gradient stream under four configurations:
  SS (shared state, shared clip), SI (shared state, independent clip), PS (separate states, shared clip), PI (live).
  Per step: each configuration's update, its projection on g_H and g_R, its math part (linear rules), and the
  effects clip|shared = SI − SS, clip|separate = PI − PS, separation|shared clip = PS − SS, separation|independent
  clip = PI − SI, interaction = PI − PS − SI + SS; cumulative versions from the summed updates. This is replay
  along the separate-state trajectory, not a training trajectory; it is reported apart from the training contrasts.
- **Diagnostics added** (steps.jsonl): raw and clipped task norms; actual coefficients c_H, c_R and the
  counterfactual shared coefficient; shares before and after clipping; per-task state norms (m, v, b), v sums and
  s_coord; exact u_H, u_R norms, cos(u_H, u_R), g·u cross terms and signed cross projections; displacement residual
  ||Δθ − (u_H + u_R)||; relative motion; KL; memory and time per step.
- **Contrasts** (primary endpoint, paired by phase, optimizer and seed): interference = shared − H; intervention
  effect = separate − shared; residual interference = separate − H. Also held-out (both tasks), puzzle learning,
  stalls and recovery, and the Adam √s test with the recovered math movement.
- **Acceptance before scaling.** CPU suite `tests/test_separate.py` (independence of buffers; isolated gradients;
  states equal independent references incl. torch.optim for SGD/Adam; u_H + u_R = Δθ; silent-task semantics;
  resume and host streaming bit-exact; shadows do not alter the trajectory; SGD replay control) passes; GPU canary
  (3 rounds on development items incl. checkpoint/resume) passes for all four rules with memory and time recorded;
  an independent code review finds no blocking defect.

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

## Execution plan (updated 2026-12-07 for amendment 1)
1. Phase A: finish the 16 shared runs (H, H+R) and the replicate; implement and verify H+R-sep (CPU suite,
   independent review, GPU canaries); run 8 H+R-sep trajectories at the frozen Phase A rates, queued after the
   primary runs and ahead of the replicate.
2. Phase A analysis and the reviewed initial report cover all three conditions.
3. Phases B–D: cap pilots, mining, calibration as before; 24 runs per phase (8 per condition).
4. Hourly reviews, resource forecasts and acceptance checks include the separate-state runs.

## Reporting
- Per phase and optimizer: the three conditions together (both seeds and their mean); interference, intervention
  effect and residual interference; held-out and puzzle trade-offs; replay decomposition of clipping, separation
  and interaction (immediate and cumulative), kept apart from training contrasts; failures, instability or
  amplification under separation; extra memory, runtime and GPU-hours.

## Amendments
- A0 (owner, 2026-12-06): the full mandate, saved verbatim in `OWNER-INSTRUCTIONS.md`.
- A1 (owner, 2026-12-07): separate optimizer states with independent clipping as a third condition (32 more
  trajectories, 96 in total); recorded verbatim at the end of `OWNER-INSTRUCTIONS.md`.

## Amendment A2 — 128 rounds (owner, 2026-12-07 ~23:55Z)
All 96 trajectories run 128 rounds (16 passes of 8 rounds; rounds 1–64 use the original schedule exactly). Completed
64-round runs are restarted from the original weights with the same seeds and configurations; their results are archived
(superseded-64r) and not analysed. Running runs are extended only from full fp32 checkpoints. No final weights or
optimizer states are kept; rolling checkpoints exist only for preemption recovery. Held-out evaluation every 16 rounds
through 128; panel at r64 and r128. Implementation and continuity argument: DECISIONS 2026-12-08 00:20Z.
Resource forecast (Phase A, 8 general L40S GPUs): ~25 jobs × ~25 h ≈ 560 GPU-hours remaining → Phase A training ends
~11 Dec (queue-dependent). Phases B–D at 128 rounds are forecast in the B screening plan (thinking answers ≈ 15k
tokens make a B round ~1 GPU-hour on L40S), and the forecast goes to the owner before B–D primary training.

## Amendment A3 — intermediate Phase A report (owner, 2026-12-09 ~01:55Z)
All runs in all phases stay at 128 rounds; nothing is interrupted or shortened. A polished intermediate Phase A report
(`reports/intermediate/report.{md,pdf}`, with the same scientific, writing and three-subagent review requirements) is
due 2026-12-11 16:00Z (11:00 ET) from all verified results available then. Priority: ≥ 96 rounds for every Phase A
trajectory by the deadline. Paired comparisons use a common training horizon (rounds 1–96 where both runs have them;
the pre-registered 1–64 window is also reported); incomplete runs are identified; later rounds are shown where
available. Training continues to 128 and the report is then updated with complete results; the intermediate version
is preserved. Scheduling: the queued Phase A jobs run on the preempt pool (L40S), DECISIONS 2026-12-09 02:05Z.

## Amendment A4 — Phases C and D cancelled (owner, 2026-12-13 ~00:47Z)
- Owner instruction (verbatim in OWNER-INSTRUCTIONS): "Cancel phases C and D." Phases C (Qwen3-4B, thinking off) and
  D (Qwen3-4B, thinking on) are out of scope. The study now covers Phase A (complete) and Phase B (Qwen3-1.7B,
  thinking on). Success criterion 1 shrinks from 4 phases to 2; criterion 2 and the final report cover A and B only.
- Nothing from C or D was running or queued. The finished Phase D cap pilots (boi-D-pilot-cappilot-*) and the D cap
  decision (DECISIONS 2026-12-07 17:05Z) are kept as records and are not analysed. No data is deleted.
- Phase B scope (optimizers, rounds, conditions) is unchanged by this amendment. The SGD descope of 9 Dec (A3) was
  issued during Phase A; whether it also applies to Phase B is an open owner question, asked with the B forecast.

## Amendment A5 — Phase B at 80 rounds; SGD out; storage; report headline (owner, 2026-12-13 ~14:50Z)
- Phase B runs 80 rounds (not 128). Nothing else changes: same 19-run matrix (Adam, SOAP, Muon × H, HR, HRsep × seeds
  0–1, plus the Adam H same-seed repeat), same screening rule, cap 30,720, learning rates, evaluation every 16 rounds,
  common panel at r64 (as specified; no r128). The LR is constant and rounds 1–80 are an exact prefix of the 128-round
  schedule (passes 0–9), so the cut changes no other setting. A run is launched with `--rounds 80`.
- SGD stays out of Phase B (descope of 9 Dec extends to B).
- No more storage. Other methods are tried within the 500 GB volume (node-local checkpoints, start order, size);
  the method is recorded in DECISIONS before Phase B primary training.
- The Phase A report leads with rounds 1–128 (all runs complete); rounds 1–96 stay as the comparison with the
  intermediate version.
- Forecast at 80 rounds (artifacts/inv/phaseB-forecast-2026-12-13.md, scaled ×0.625 for runs): ≈ 3,300–5,500 L40S
  GPU-h or ≈ 2,200–3,700 RTX PRO GPU-h including screening.
