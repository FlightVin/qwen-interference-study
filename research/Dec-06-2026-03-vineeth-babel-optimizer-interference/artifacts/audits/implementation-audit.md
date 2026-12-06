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
| master weights fp32; tied embedding/LM head counted once | pending | canary `run_start_*.json` trainer_audit |
| bf16 autocast forward/backward; logits cast to fp32 before log-softmax | by construction | `trainer.token_logps` |
| optimizer and diagnostic states fp32 (host, pinned) | pending | canary audit |
| vLLM receives exact bf16 copies (sync check) | pending | canary `sync_check` |
| checkpoint fidelity on the real model (save/load equality) | pending | canary part 2 |
| step-1 ratio = 1 (behavior pass vs grad pass) | verified (Adam canary, round 1, step 2: ratio min = max = 1.0) | canary steps.jsonl |
