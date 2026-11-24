# PROJECT — study `Nov-23-2026-02-vineeth-modal-interference-r128`

Follow-up of study `Nov-22-2026-01-vineeth-modal-optimizer-interference` ("study 01"), on the owner's instruction
of 2026-11-23 (`project-instructions.md` §1, which wins where this file differs).

## 1. Objective
Study 01 showed that one shared Adam state slows hard-math learning under GRPO when easy word puzzles are trained
alongside it, and that separate Adam states per task remove the slowdown on the training problems. This study
answers three open questions:
1. Do the slowdown and its repair show on unseen hard problems? Measure this on a held-out set of about 300
   problems, at round 64 and after training is extended to round 128.
2. Does the training-problem gap keep growing from round 64 to round 128?
3. Is the damage reversible? A shared-state run that switches to separate states at round 64 either catches up
   (a pure step-size effect) or stays slow with a full-size step (low success has become its own obstacle).

## 2. Operational definitions
Study 01's definitions hold (its report, section 3). The following are new or restated.

| Term | Meaning |
|---|---|
| Setups | `h` hard math alone; `u` hard math + easy puzzles, one shared Adam state; `usep` the same with separate states |
| Rescue | `u` at round 64, continued to round 128 with separate states; both states start as copies of the shared state |
| Large held-out set | `pools/hard_heldout_large.json`: Omni-MATH problems with 1–8 correct of 128 base attempts (DECISIONS D2) |
| Held-out gap | Difference in pass@1 (points) on the large set, per seed, mean over problems; 8 attempts per problem |
| Block success | Mean hard-math training success over an 8-round block (each block trains every one of the 32 problems once) |
| Per-gradient hard step | Sum over rounds of the hard update norm divided by the number of steps that carried a hard gradient |

## 3. Hypotheses and competing explanations
- **HX (held-out).** Hard math alone and separate states beat the shared state on unseen problems.
  It is supported if the held-out gap passes the rule of DECISIONS D3. It is refuted if the interval excludes zero
  on the negative side. Two seeds limit this test: it can detect a gap of about 3.7 points or more (D3).
- **HG (growth).** The training-problem gap between `h` or `usep` and `u` grows from rounds 49–64 to rounds 113–128.
- **HR (rescue).** The slowdown is a pure step-size effect: with a full-size step, the rescued run learns as fast
  as hard alone did at the same success level. The competing explanation is that low success has become its own
  obstacle: few hard groups have a gradient, so a full-size step does not help (rule: DECISIONS D4).

## 4. Success criteria
- Each question answered under its pre-set rule, including "undecided" or "against" where that is the outcome.
- The results added to study 01's `reports/report.md` as Appendices A–D (§1 part 5).
- Laptop copies of the new checkpoints are hash-verified, then the checkpoints are deleted from the Volume.

## 5. Constraints
- Budget: $140 of Modal credits, hard limit (`study.toml`). Keep $20–30 in reserve for reruns and storage.
- Workspace: `kushal-for-vineethb`, profile `new`. Confirm with `modal profile current` at every session start.
  Do no paid work on the old workspace.
- Protocol identical to study 01: A100-80GB, fp32 weights and Adam state, the same hyperparameters, the same
  per-round logging and W&B logging, with periodic download of W&B to the laptop.
- Seeds: 2 and 3 only, resumed from study 01's round-64 checkpoints. Do not train new seeds from scratch, and add
  no new companion types and no new Adam variants.
- Write every decision rule in DECISIONS.md before the run that it judges.
- Never print or store the W&B key.

## 6. How a run executes
- Image: `grpo_wb` (`envs/images.py`), as in study 01.
- Training: `src/scripts/train.py`, resumed from `ckpt.pt` at round 64 (exact resume: weights, Adam state, RNG,
  data order and sampling seeds are functions of the seed and round).
- Held-out set: `src/scripts/build_heldout.py`. Evaluation: `src/scripts/heldout_eval.py`.
- Data on `/data`: `phase2-main-study/` (phase-2 export, verified by `s01-verify-data`); `<study>/pools/`
  (study 01 pools and the large held-out set); `<study>/ckpt64/` (the six round-64 run folders, hash-verified);
  `<study>/runs/` (the new runs).

## 7. What a finished experiment must emit
- Training: `rounds.jsonl`, `run.json`, `eval_r*.json` (as study 01).
- Evaluations: `eval_r<NNN>.json` per model with per-problem correct counts.

## 8. Required deliverables
- Appendices A–D in `research/Nov-22-2026-01-vineeth-modal-optimizer-interference/reports/report.md`, a short
  pointer paragraph in its introduction, and dated notes where an appendix changes a body conclusion. No separate
  final report. Figures in that study's `reports/figures/` with an `appx-` prefix.
- `reports/handover.md` of this study.

## Writing standard
The owner's full text is in `harness/agent.md`, "Writing standard". Put the main point first. Use familiar words,
short direct sentences, the active voice, and one term for one thing.

## Amendments
### A1 (owner, 2026-11-23 16:47 EST): pause
Stop all tasks, including uploads, and resume at 23:00. Done: resumed at 22:59 EST.
