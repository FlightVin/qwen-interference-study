# Implementation audit — study Dec-06-2026-03

Purpose: record the checks that the training code meets the mandate's precision policy and protocol before scaling.
Status labels: verified (evidence cited) / pending.

## 1. Optimizer rules against references (CPU fp32, `code/tests/test_optim.py`, job 11418877, 2026-12-06: 32/32 passed)
| check | status | evidence |
|---|---|---|
| SGD (momentum 0.9) = `torch.optim.SGD`, 7 steps incl. a zero-gradient step, 1-D and 2-D | verified | test_sgd_matches_torch |
| Adam = `torch.optim.AdamW(weight_decay=0)` | verified | test_adam_matches_torch |
| SOAP = authors' `soap.py` (25 steps, refresh every 10, two-sided and one-sided preconditioning) | verified | test_soap_matches_reference, test_soap_one_sided_when_dim_exceeds_max |
| Muon = Keller Jordan's `muon_update` (orthogonalisation evaluated in fp32 for both) | verified | test_muon_matches_reference |
| zero input from zero state gives zero update; zero input with momentum moves | verified | test_zero_* |
| task attribution u_H + u_R = u (SGD, Adam) | verified | test_aux_attribution_is_exact |

## 2. Trainer invariants (tiny random Qwen3, CPU fp32, `code/tests/test_trainer.py`)
| check | status |
|---|---|
| raw math gradient parity across H and H+R, every rule | verified |
| identical weights after 3 steps when puzzle signal is zero (H vs H+R), every rule | verified |
| silent step advances the clock and moves weights by carry | verified |
| global clipping equals `clip_grad_norm_` on the summed gradient | verified |
| per-answer backward accumulation equals one summed loss | verified |
| replay of the full step reproduces the live update; Shapley decomposition closes; Adam v identity | verified |
| streamed (host) state equals GPU-resident state bit for bit | verified |
| resume from checkpoint equals uninterrupted execution bit for bit, every rule | verified |
| selection boundaries (k=5 in, k=6 out, censoring, flags, redistribution, seeding) | pending (test_select.py added after job 11418877) |

## 3. Precision on the GPU (real model)
| check | status | evidence |
|---|---|---|
| master weights fp32; tied embedding/LM head counted once | verified | canary-adam trainer_audit: 310 tensors, 1,720,574,976 weights, dtypes {fp32}, tied=True |
| bf16 autocast forward/backward; logits cast to fp32 before log-softmax | by construction | `trainer.token_logps` |
| optimizer and diagnostic states fp32 (host, pinned) | verified | `init_state`/`_init_diag` allocate fp32; checkpoint opt.pt 13.76 GB = 2×6.88 GB fp32 (Adam m, v) |
| vLLM receives exact bf16 copies (sync check) | verified | canary-adam rounds 1 and 3: embed_tokens and norm equal (torch.equal) |
| checkpoint fidelity on the real model | verified (CPU bit-exact for every rule; GPU: resumed run continues correctly) | canary-adam part 2 resumed from round 2, step-1 ratio exactly 1. The uninterrupted rerun ran on a different GPU type and differed from round 1 on (vLLM kernel nondeterminism), so GPU equality is untestable across node types; primary runs are pinned to L40S |
| step-1 ratio = 1 (behavior pass vs grad pass) | verified (Adam canary, round 1, step 2: ratio min = max = 1.0) | canary steps.jsonl |

## 4. Diagnostics on the real model (canary-adam, dev items, 3 rounds)
- Replay of the full step reproduces the live update: live_resid_sq = 0.0 on both replay steps.
- Shapley decomposition closes: fx_decomp_resid_sq ≈ 3e-44 (fp32 rounding).
- Adam identity v = v_H + v_R + 2 v_X on the subset layers: residual 0.0.
- Finite-change check sign agrees with −g_H·u on both replay steps (ΔL_H = −1.5e-4, −5.2e-5).
- Silent steps (no informative group) still move the weights by carry (‖u‖ ≈ 0.026–0.041).
- Early observation (engineering only): short puzzle answers give a large per-answer token-mean gradient
  (‖g_R‖ = 2.63 vs ‖g_H‖ = 0.92 at r3 s3), so joint clipping scaled the step by c = 0.36.
