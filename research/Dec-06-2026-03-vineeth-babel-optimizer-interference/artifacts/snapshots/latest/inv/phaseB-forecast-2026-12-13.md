# Phase B forecast — GPU-hours, wall-clock and storage (draft for the owner, 2026-12-13 ≈02:55Z)

Phase B: Qwen3-1.7B, thinking on, 128 rounds, cap 30,720 tokens (frozen 7 Dec). Phases C and D are cancelled (A4).
No Phase B job has been submitted. This forecast goes to the owner before any Phase B screen or primary run.

## Inputs (all measured)

| Input | Value | Source |
|---|---|---|
| Answers per round | 128 math; plus 128 puzzles in mixed runs | Phase A rounds.jsonl (n = 128 per task) |
| Phase B math answer length | 15.6k tokens mean on development items; 18–21k on items with ≤ 2/16 successes | B cap pilot (64 items × 16), cap curve |
| Phase B puzzle answer length | 7.2k tokens mean | B puzzle cap pilot (175 items × 16) |
| Generation rate at 30k cap | ≈ 800 tok/s on L40S; 1,197 tok/s on RTX PRO 6000 (≈ 1.5×) | B throughput probe |
| Phase A in-run rollout rate | 1,350–2,090 tok/s (answers 2–6k tokens) | Phase A rounds.jsonl |
| Phase A training cost | 94–453 s per million tokens (SOAP highest) | Phase A rounds.jsonl |
| Evaluation overhead | total GPU-h ≈ 1.45–1.6 × training-round GPU-h | Phase A Appendix A vs rounds |
| Phase A screen size | ≈ 143,800 math draws, ≈ 78,600 puzzle draws | Phase A screen summaries |
| Phase A total | 586.2 GPU-h (incl. SGD) | report Appendix A |
| GPU quota | 8 general + 24 preempt per user; general wall time 2 days | cluster/CARD.md |
| Storage | 500 GB volume; checkpoints 15–126 GB per run (same model as Phase A) | DECISIONS, report Appendix A |

Rollout at long answers is limited by KV-cache reads, not batch size, so the in-run rate is taken as 600–800 tok/s on
L40S (the generation-only probe gave 800). Training cost is taken as 150–600 s per million tokens (attention cost
rises with length).

## Per run (L40S, one GPU per run, as in Phase A)

| Case | Tokens per round | Hours per round | Training GPU-h (128 rounds) | With evaluations |
|---|---|---|---|---|
| Math-only, low | 2.0 M | 0.78 | 99 | ≈ 150 |
| Math-only, high | 2.6 M | 1.61 | 206 | ≈ 310 |
| Mixed, low | 2.9 M | 1.13 | 145 | ≈ 220 |
| Mixed, high | 3.5 M | 2.19 | 281 | ≈ 420 |

Low case: 15.6k math tokens, 800 tok/s, 150 s/M training. High case: 20k math tokens, 600 tok/s, 600 s/M training.
Answer length can also grow during training (Phase A: Muon math answers grew to 4–6k from ≈ 2k), which would move
runs toward or past the high case; the 30,720 cap bounds it.

## Totals

| Item | L40S GPU-h | RTX PRO GPU-h (÷ 1.5) |
|---|---|---|
| Screening at Phase A draw counts | ≈ 975 | ≈ 650 |
| 19 runs (Adam/SOAP/Muon × H, HR, HRsep × 2 seeds + Adam H replicate) | 3,660–7,220 | 2,440–4,810 |
| Total without SGD | ≈ 4,600–8,200 | ≈ 3,100–5,500 |
| SGD (6 more runs), if kept in B | + 1,170–2,300 | + 780–1,540 |

Phase B is about 8–14 times Phase A in GPU-hours.

## Wall-clock

- One run uses one GPU. A mixed run takes ≈ 9–18 days on L40S, or ≈ 6–12 days on RTX PRO, without queue time.
  This, not the GPU-hour total, sets the end date.
- Screening first: ≈ 1–2 days with 24–32 GPUs.
- With 19 runs at once and no queue delay: Phase B ends ≈ 2–3 weeks after screening starts. General runs need ≈ 5–9
  restarts each (2-day wall time); preempt runs lose work at each preemption back to the last checkpoint.

## Storage (binding, as in Phase A)

The 19 rolling checkpoints sum to ≈ 1 TB (SOAP separate-state ≈ 126 GB each), about twice the 500 GB volume, before
the headroom an atomic write needs. Phase A also had three NFS write failures under concurrent large writes. Without
more storage, only ≈ 8–10 runs can hold checkpoints at once, which roughly doubles the wall-clock.

## Owner decisions needed before Phase B starts

1. Approve the budget (≈ 3,100–8,200 GPU-h by GPU type) and the 2–3+ week wall-clock, or reduce scope.
2. SGD in Phase B: dropped as in Phase A (forecast above assumes dropped), or kept (+ 780–2,300 GPU-h).
3. Storage: more space, or node-local checkpoints with copy-back, or staggered starts (≈ 2× wall-clock).
4. Optional ways to cut cost, each a change to the frozen plan that only the owner can make: fewer screen draws or
   items; fewer rounds (A3 says 128 for all phases); drop the replicate or the separate-state condition.

The Phase B code-freeze items (full-tensor sync assert, SOAP fp64 eigh fallback, load_ckpt fallback, shared
checkpoint-space reservation) are not done yet and come before any Phase B submission.
