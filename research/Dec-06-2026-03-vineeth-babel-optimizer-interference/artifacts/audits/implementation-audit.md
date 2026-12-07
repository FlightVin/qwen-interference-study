# Implementation and precision audit (Phase A code, revision e9abf6d; all 16 primary runs pinned to it)

Independent read-only audit by a subagent (2026-12-07), followed by the orchestrator's disposition. Paths relative to code/.


Scope: `code/boi/trainer.py`, `optim.py`, `run.py`, `engine.py`, `schedule.py`; tests `code/tests/test_optim.py`,
`test_trainer.py`, `tests/_ref/{soap,muon}.py`. Read-only review; nothing was run. Paths below are relative to
`research/Dec-06-2026-03-vineeth-babel-optimizer-interference/code/`.

## Summary

| # | Item | Verdict |
|---|------|---------|
| 1 | fp32 master weights, gradients, optimizer states | OK |
| 2 | bf16 autocast only for matmuls; loss path and update in fp32 | OK (one note) |
| 3 | bf16 copies only for vLLM; exact sync | OK for the cast; ISSUE (minor): the check covers only 2 tensors and is not enforced |
| 4 | fp32 probe: no autocast, TF32 off | OK |
| 5 | Optimizer internals | OK; one minor deviation from the SOAP reference (no fp64 eigh fallback) |
| 6 | Checkpoint fidelity | OK for the state; ISSUE (minor): a short window during the write, and the "replace" plan, can lose the checkpoint, and the run then restarts from round 0 |
| 7 | H and H+R differ only by the puzzle gradient | OK by construction; UNCLEAR: no determinism is enforced on the GPU |

## 1. fp32 master weights, gradients and optimizer states: OK
- The model loads with `dtype=torch.float32` (`boi/run.py:291`). `Trainer.audit()` records the parameter dtypes
  (`boi/trainer.py:155-161`, logged at `boi/run.py:293`).
- Gradients: the parameters are fp32, so `.grad` is fp32. Under autocast, each backward weight-gradient GEMM produces
  a bf16 result, which is then cast to fp32 and accumulated into `.grad` across answers (standard AMP behavior,
  covered by the "backward matmuls" clause). Stored per-problem gradients and g_H are fp32 copies
  (`boi/trainer.py:273, 293`).
- Optimizer state is fp32 for all rules: `init_state` allocates every buffer with `torch.float32`
  (`boi/optim.py:75`). This covers SGD `b`, Adam `m`/`v`, Muon `b` and fallback `m`/`v`, and SOAP `m`, `v`, `GGL/GGR`
  and `QL/QR` (`boi/optim.py:83-88`). The SOAP eigenbases come from `eigh` and `qr` on fp32 inputs
  (`boi/optim.py:151-169`). Only SOAP's `init` flag is int64. Streamed state is kept in pinned host memory with
  the same dtype (`boi/trainer.py:93-110`), and the resident and streamed modes give bitwise-equal weights
  (`tests/test_trainer.py`, `test_streamed_state_equals_resident`).

## 2. Autocast scope and the fp32 loss/update path: OK
- Autocast covers only `self.model.model(...)` and the LM-head call inside `token_logps`
  (`boi/trainer.py:167, 176-186`). The logits are cast with `.float()` before `gather` and `logsumexp`
  (`boi/trainer.py:180-181`). Entropy uses fp32 `log_softmax` (`boi/trainer.py:189`).
- The ratio, PPO clamp, surrogate and loss are computed after the autocast block has exited, on fp32 tensors
  (`boi/trainer.py:225-233`). Advantages are Python floats (fp64) (`boi/trainer.py:70-74`).
- Global clipping: the norms are fp64 reductions over fp32 gradients (`boi/trainer.py:46-60, 314-333`), and
  `c = min(1, 1/(nJ+1e-6))` is applied in fp32 before the rule (`boi/trainer.py:365`). This matches
  `clip_grad_norm_` (`test_clipping_matches_torch`).
- The update arithmetic runs in `apply()`, which is decorated with `@torch.no_grad()` and is called outside any
  autocast context (`boi/run.py:378`). TF32 is switched off globally before the first training step
  (`boi/run.py:303-304`), so the SOAP projections and the Muon Newton–Schulz matmuls run in true fp32.
- Note (not a violation): under autocast the LM-head matmul returns bf16 logits, so each log-probability is exact
  fp32 arithmetic on bf16-rounded logits. This bf16 rounding sets the KL/ratio floor the study measures. The
  behavior and current log-probs use the same path, so the ratio is consistent.

## 3. bf16 copies for vLLM and exact sync: OK for the cast; ISSUE (minor) for the check
- vLLM loads with `dtype="bfloat16"` (`boi/engine.py:29-33`). `refresh_vllm` sends
  `p.detach().to(torch.bfloat16)` (round-to-nearest-even) of every fp32 parameter. The tied embedding/LM head is
  sent once (`boi/run.py:72-77`). The prefix cache is reset after each sync (`boi/run.py:89`). The trainer's fp32
  master weights are never overwritten by bf16 values.
- ISSUE: the exactness check compares only `named[:1] + named[-1:]` (`boi/run.py:81-87`). With tied weights these
  are `model.embed_tokens.weight` and `model.norm.weight`. Neither goes through vLLM's fused `qkv_proj` or
  `gate_up_proj` loaders, and no attention or MLP matrix is checked. The check runs only at start-up and when
  `r % 8 == 1` (`boi/run.py:397`). Its result is printed and logged as `sync_check` (`boi/run.py:301, 413`) but is
  never asserted. Consequence: a wrong or partial load into a fused projection would not stop the run.
  Suggested fix: check one q/k/v slice and one gate/up slice, and assert on the result.

## 4. fp32 probe path: OK
- `_ctx(fp32=True)` returns `torch.autocast("cuda", enabled=False)` (`boi/trainer.py:164-166`). With fp32 weights,
  the whole probe forward runs in fp32.
- TF32 is off for matmul and cuDNN (`boi/run.py:303-304`) before `probe0` is computed (`boi/run.py:309`). Every
  fp32 call asserts that `matmul.allow_tf32` is False (`boi/trainer.py:174-175`). If any library turned TF32 back
  on during a rollout, the end-of-round probe would fail. This also guards the update arithmetic indirectly.
- `probe_logps` and the fp32 surrogate in `finite_change` both use `fp32=True` (`boi/trainer.py:211`;
  `boi/run.py:502, 515`).
- Test gap: the tests default to CPU (`tests/test_trainer.py:24`), where autocast is off (`boi/trainer.py:150`), so
  the bf16 path and the fp32-vs-bf16 split are not exercised unless `BOI_TEST_DEVICE=cuda`. UNCLEAR whether a GPU
  test run was recorded.

## 5. Optimizer internals: OK (one minor deviation)
- SGD: `b = 0.9*b + g`, `u = lr*b`, with no dampening and no Nesterov (`boi/optim.py:180-183`). This matches
  PyTorch, whose first-step buffer equals g (`test_sgd_matches_torch`).
- Adam: `m`, `v` EMAs; `u = (lr/bc1) * m / (sqrt(v)/sqrt(bc2) + eps)` with betas 0.9/0.999 and eps 1e-8; one global
  clock `t` (`boi/optim.py:102-109`, `boi/trainer.py:303-304`). This matches `torch.optim.AdamW(wd=0)`
  (`test_adam_matches_torch`).
- SOAP matches `tests/_ref/soap.py`:
  - The first call initializes GG and eigh Q and returns a zero update (`boi/optim.py:195-201`; ref
    `soap.py:153`).
  - `k = t-1` gives the bias correction `lr*sqrt(1-b2^k)/(1-b1^k)` (`boi/optim.py:202-207`).
  - `v` is stored in the rotated space. `m` is kept in the original space and projected on every step. This is
    equivalent to the reference, which projects `exp_avg` back and forth around each Q change (ref
    `soap.py:274, 307`).
  - GG is updated after the step by `lerp(.., 1-0.95)` (`boi/optim.py:144-148, 210`).
  - Every 10 steps, one QR power iteration runs with eigenvalue sorting and `v` is re-indexed
    (`boi/optim.py:156-170, 211-212`; ref `soap.py:302, 395-429`).
  - A side larger than 10000 (the embedding's 151936-row side) uses the identity (`boi/optim.py:85-88`).
  - 1-D tensors get no preconditioner but follow the same clock and first-step skip.
  - Covered by `test_soap_matches_reference` (25 steps, refreshes at k=10 and k=20, one zero gradient) and the
    one-sided test.
  - Minor deviation: `_eigh_basis` has no fp64 retry when `eigh` fails (`boi/optim.py:151-153`), whereas the
    reference has one (ref `soap.py:362-363`). Consequence: if fp32 `eigh` fails to converge at initialization,
    the run crashes instead of falling back. It is called once per tensor, at t=1.
- Muon:
  - Momentum and Nesterov: `b.lerp_(g, 0.05)` then `n = g.lerp(b, 0.95)`, as in the reference `muon_update`
    (`boi/optim.py:189-190`).
  - Newton–Schulz uses 5 steps with the standard coefficients, in fp32, with a transpose for tall matrices and
    Frobenius normalization +1e-7 (`boi/optim.py:36, 120-132`).
  - Scale is `lr*0.2*sqrt(max(rows,cols))` (`boi/optim.py:192`).
  - Grouping: 2-D tensors whose names contain neither "embed" nor "lm_head" are matrices. Everything else,
    including the tied embedding and 1-D norms such as q_norm and k_norm, uses AdamW at `fallback_lr or lr`
    (`boi/optim.py:63-70, 187-188`). Tied tensors are de-duplicated (`boi/trainer.py:133-139`).
  - Covered by `test_muon_matches_reference`, which runs the reference with its bf16 NS replaced by fp32
    (`tests/conftest.py:26`).
- Weight decay is 0 everywhere (there is no decay term in any rule). The learning rate is constant (no scheduler).

## 6. Checkpoint fidelity: OK for state; ISSUE (minor) for atomicity
- Saved (`boi/run.py:167-175`):
  - fp32 weights (de-duplicated);
  - the full optimizer Store, including SOAP `init`, GG and Q, and the reordered `v`;
  - the diagnostic Store (mH/bH, vH, vR, vX);
  - the round, the optimizer clock `t`, the scalar EMAs, and the torch and CUDA RNG states.
- Restored (`boi/run.py:215-223`): weights, opt, diag, `t`, EMAs. JSON float round-trips are exact.
  `test_resume_equals_uninterrupted` checks bitwise equality after resume for all four rules (CPU).
- Not restored: `torch_rng` and `cuda_rng` are saved but `load_ckpt` never loads them. No consequence: the training
  path uses no torch RNG (sampling uses explicit per-request vLLM seeds, `boi/run.py:325`, `boi/schedule.py:42-43`),
  so this is dead data. The g_H store is empty at round boundaries (`boi/trainer.py:437`). `probe_prev` is
  recomputed from the restored weights (`boi/run.py:309`). `probe0.pt` is kept across resumes (`boi/run.py:310`).
- Lost on resume: all rounds after the last checkpoint. The logs are truncated to the checkpoint round
  (`boi/run.py:296-297`), and those rounds are re-sampled with the same seeds. Whether the re-run reproduces the
  lost rounds bit for bit depends on vLLM and GPU determinism (UNCLEAR). This does not double-count anything.
  The checkpoint interval is 4 by default (`boi/run.py:242`), or 16 for the seed-1 primary runs (per the latest
  commit). A preemption flag at round 64 exits before any checkpoint or DONE (`boi/run.py:430, 445-447`), so the
  run resumes from the last checkpoint.
- Atomic write: a temporary directory, then `os.sync`, then `os.replace(ckpt→ckpt.old)`, then
  `os.replace(tmp→ckpt)` (`boi/run.py:163-183`). ISSUE:
  - Between the two renames (`boi/run.py:181-182`), only `ckpt.old` exists, and `load_ckpt` reads only `ckpt`
    (`boi/run.py:211-213`).
  - The "replace" storage plan deletes `ckpt` before writing (`boi/run.py:437-438`).
  - In both cases a crash at the wrong moment makes `load_ckpt` return None. The run then restarts at round 0
    and `jl_truncate(..., 0)` erases every log.
  - Suggested fix: fall back to `ckpt.old` in `load_ckpt`, and refuse to start from round 0 if `steps.jsonl` is
    non-empty.
  - Stale `ckpt.tmp<pid>` directories from crashed writers are never removed (`boi/run.py:163`), which costs disk
    space.
  - Re-running a finished run is guarded outside `run.py` by the job script's `test -f .../DONE.json` phase
    predicate.

## 7. Sources of H vs H+R difference other than the puzzle gradient: OK by construction; UNCLEAR on determinism
- The same math items, order and sampling seeds are used: `S.build` and `train_seed` do not depend on the condition
  (`boi/schedule.py:42-54`; `boi/run.py:269, 323-325`). The eval and probe seeds and items are shared
  (`boi/schedule.py:46-47`; `boi/run.py:464-489`). The vLLM engine seed is the default 0 in both conditions
  (`boi/engine.py:20`, `boi/run.py:285`).
- Math is sampled in a separate vLLM call before the puzzles, so batch composition cannot change the math samples
  (`boi/run.py:326-330`). Behavior log-probs are computed per answer (batch 1) (`boi/trainer.py:195-206`).
- The math gradient follows the same code in both conditions. In H+R the only extra step is an exact copy through
  the g_H store (`boi/trainer.py:291-294, 308-309`). The diagnostic, aux and replay paths read only clones
  (`boi/optim.py:93-94`; `boi/trainer.py:512`). `test_math_gradient_parity_and_zero_puzzle_identity` shows bitwise
  identity to atol 1e-7 on CPU when the puzzle signal is zero.
- By design, the puzzle gradient also acts through the joint clip coefficient
  `c = min(1, 1/||g_H+g_R||)` (`boi/trainer.py:331`), which rescales the math gradient differently than in H.
  The puzzle gradient also enters SOAP's first-step GG and eigenbasis.
- UNCLEAR: nothing calls `torch.use_deterministic_algorithms`, and no cuBLAS workspace configuration is set (grep
  finds none). The bf16 GPU backward and the vLLM sampling are therefore not guaranteed bitwise reproducible. Two
  runs of the same condition could diverge from kernel nondeterminism alone, and that noise is mixed into any
  H vs H+R difference. Measuring an H vs H rerun at the same seed would bound it.

## Disposition (orchestrator, 2026-12-07)
- Precision policy (items 1, 2, 4): holds. No action.
- vLLM sync check (item 3): partial (first and last tensor, every 8 rounds, logged not asserted). Evidence that sync
  is right in practice: round-1 math samples of paired runs and the fp32 probe track the trainer weights. Phase A code
  stays unchanged (one code version for all 16 runs). For Phases B–D: check every tensor (bf16 cast equality) at
  round 1 and assert it.
- SOAP fp64 eigh fallback (item 5): only matters at SOAP's first step; every SOAP pilot and both seed-0 SOAP runs
  passed it. Add the fallback for Phases B–D.
- Checkpoint atomicity (item 6): confirmed (`run.py` start: no `ckpt` → start 0 → logs truncated). A crash inside the
  rename window or a "replace" write would restart the run from round 0 and wipe its logs. Risk is low (a few minutes
  per 16 rounds; "replace" needs < ~110 GB free). Not changed mid-matrix; if it happens, the run restarts with the
  same seeds and is reported. For Phases B–D: fall back to `ckpt.old`, and refuse to start (fail loudly) when logs
  exist without a checkpoint instead of truncating; clean stale `ckpt.tmp*`.
- GPU nondeterminism (item 7): known (DECISIONS 2026-12-06, sampling pairing). Action: one same-seed replicate
  (Adam, H, seed 0, `boi-A-adam-H-s0-rep`) queued after the matrix, to measure run-to-run divergence from kernels
  alone; H vs H+R differences are read against it.
