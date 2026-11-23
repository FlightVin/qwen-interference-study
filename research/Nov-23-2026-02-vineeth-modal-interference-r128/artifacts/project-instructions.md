# Owner instructions — study `Nov-23-2026-02-vineeth-modal-interference-r128` (verbatim archive)

Where PROJECT.md and this file differ, this file wins. Later owner messages go below, each with its date.

## §1 — received 2026-11-23 16:30 EST (in the chat of the study-01 session)

NEW INSTRUCTIONS FROM THE OWNER: follow-up study on a new Modal workspace

1. Workspace
- Work on the new Modal workspace `kushal-for-vineethb`. The active profile is `new`; confirm it
  with `modal profile current` before every session. Do not run any paid work on the old
  workspace.
- The new workspace is empty. The `wandb` secret exists there, but the key in it is not yet
  verified. The workspace spending limit is 251 USD.
- You may read from the old workspace with `--profile vineeth-bhat` (for example
  `modal volume get`) to fetch the hard-problem pools and probes. Do not switch the active profile.
- Set up the new workspace yourself: `bin/mx setup`, then upload the phase-2 data from
  `~/Desktop/Courses/deep-rl/project/babel-export` to `/phase2-main-study` on `qis-data`, the pools,
  and the round-64 checkpoints from `~/qis-checkpoints/s01/`. Run the four self-tests,
  `s01-verify-data` (pass: `n_bad` 0) and `s01-verify-wandb` (pass: `accepted` true) before any GPU
  run. Verify the hash of every checkpoint after upload.
- Update `harness/modal/CARD.md`: the account line, the prices from `modal billing rates`, and the
  concurrent-GPU limit that you measure on this workspace.

2. Study
- Create a new study with `bin/mx new`, linked to study Nov-22-01. Budget: 140 USD, hard limit.
  Study 01 stays frozen except for the report appendices in part 5.
- Write the PROJECT.md of the new study from this note. Write every decision rule in DECISIONS.md
  before the run that it judges.

3. Experiments, in this order
Step 1. Larger held-out set (about 20–25 USD)
- Build a held-out set of about 300 hard problems, screened to the same difficulty band as the
  current 32, with no overlap with any training or screening problem. Record its SHA-256.
- Re-evaluate the six saved round-64 checkpoints (hard alone, shared state, separate states;
  seeds 2 and 3) on it.
- Decision point: report the result to me in STATE.md. Continue to step 2 without waiting, unless
  the result already settles the held-out question under your pre-set rule; then stop and say so.

Step 2. Extension to round 128 (about 60–70 USD)
- Continue the three core setups, seeds 2 and 3, from the round-64 checkpoints to round 128. The
  resume must be exact: weights, Adam state, sampling seeds, data order. Prove it with a check on
  the first resumed round.
- Evaluate on the larger held-out set at rounds 96 and 128. Keep all per-round logging of study 01.

Step 3. Rescue run (about 20–25 USD)
- Take the shared-state checkpoint at round 64 and continue it with separate Adam states per task
  to round 128, both seeds. Start both states as copies of the shared momentum and second-moment
  state. Report rounds 65–72 separately, in case of a transient.
- Question: is the damage reversible? Compare the rescued run with its own shared-state and
  separate-state continuations from step 2, per seed.
  - If its hard update size and its training success gain per round match hard alone at the same
    success level: the slowdown is a pure step-size effect.
  - If it stays slow with a full-size step: low success has become its own obstacle.
  Write the numeric rule for "match" before the run.

Keep 20–30 USD in reserve for re-runs and storage. No new seeds from scratch, no new companion
types, no new Adam variants.

4. Rules
- Protocol identical to study 01: A100-80GB, fp32 weights and optimizer state, same
  hyperparameters, same logging to W&B with periodic download to the laptop.
- Two seeds limit the held-out claim. State in the pre-set rule which gap size the design can
  detect, counting seed-to-seed variation, and do not claim more.
- Checkpoints on the Volume cost about 15 USD per month for 165 GB. Delete them from the Volume
  when the runs end and the laptop copies are hash-verified.
- Commit to main and push after every change. Never print or store the W&B key.

5. Report
- Do not write a separate final report. Add the results to
  `research/Nov-22-2026-01-vineeth-modal-optimizer-interference/reports/report.md` as appendices.
  I authorise this edit of the frozen study. Do not change the existing body, except:
  (a) one short paragraph in the introduction that points to the appendices, and
  (b) a dated note where an appendix result changes or settles a conclusion in the body.
- Appendix A: the larger held-out set and the round-64 re-evaluation.
  Appendix B: the extension to round 128.
  Appendix C: the rescue run.
  Appendix D: cost, deviations, and what remains open.
- Each appendix: the question, the pre-set rule, the result first, then the evidence. Embed every
  figure in the text. Figures must be readable: one idea per figure, large fonts, labelled axes,
  no tiny multi-panel grids. Put the new figures in `reports/figures/` with an `appx-` prefix.
- State plainly when a result is undecided or against the hypothesis.

## §2 — received 2026-11-23 16:47 EST

Please stop all tasks (including uploads) and attach a timer to commence again at 11PM tonight. Pause until then.
