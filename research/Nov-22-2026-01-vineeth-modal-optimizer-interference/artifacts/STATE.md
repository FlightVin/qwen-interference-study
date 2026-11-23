# STATE — study `Nov-22-2026-01-vineeth-modal-optimizer-interference` — keep under ~60 lines; rewrite in place
Updated: 2026-11-23 14:22 EST — FROZEN

## Objective
Test whether Adam's shared state causes the slowdown of hard math by easy (and hard) word puzzles under GRPO,
and whether separate optimizer states per task remove it (PROJECT.md H1–H7). Budget $280 (owner, §12).

## Established
- Slowdown (training fit) in all 5 seeds: h − u 6.1–8.6 points (rounds 33–48); 9.2–14.8 (49–64, seeds 2–4).
- H1 supported s2, s4 (+s5 follow-up); s3, s6 undecided via the step-1 artifact. Law: R/S within 2× in 87/90
  shared-state blocks (step 1 excl.); all within 2× with 4 early steps excluded (post hoc, D3).
- H2 supported in the valid seed s3; s2 agrees, invalid by rule. Floor effect noted.
- H3 **undecided** by the full pre-set rule (validity and puzzle condition fail in s2, s3; F32). Success component met
  2 of 3; five-seed means usep 13.1, h 11.9, u 4.6 (F30). Seed 4 low by chance (F31, exploratory).
- Held-out (64 attempts, final weights, 5 seeds; no pre-set rule): slowdown not measurable (h − u +1.30, positive only
  in s4, s5), so no deficit to repair (usep − u +0.72); detectable ≈ 1.1–3.4 points. Training problems: +9.6, +9.7.
- H4, H5 undecided; H6, H7 supported (one seed). Dose: per-real-gradient step 0.21–0.50 stalls, 0.95 does not (D2).
- Related work: separate states per task are AdaTask's idea; the law and the RL-LLM test were not found elsewhere.
- One deviation: two A100 variants (D31), shown not to change the computation.

## Uncertain
- Generalization of the effect: open (no held-out deficit at 48–64 rounds).

## Decisions (and why)
- Owner: fp32 Adam state; two-hour reviews (session cron, every 2 h at :17; a new session must re-create it);
  budget $280; extensions D27–D29; backup, audit, W&B and Complete Modal Cleanup (§14, D30) — **no deletion before
  the owner's explicit written approval**.

## Blockers
- None. Final spend $270.58 (Modal metered) of $280.

## End state
- Study frozen 2026-11-23 14:19 EST. Modal wiped 14:20 EST on the owner's approval (D32): all Volumes deleted, app
  stopped, secret `wandb` kept. Local backup: `~/qis-checkpoints/s01/` (verified, `artifacts/backup/`).
- Reviews ended at the owner's request (§16); the session cron job is deleted.
- Report rewritten as a paper on the owner's instruction (§17, 2026-11-23), after the freeze; no compute.
