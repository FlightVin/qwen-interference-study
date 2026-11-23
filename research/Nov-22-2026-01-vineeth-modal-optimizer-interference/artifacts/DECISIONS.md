# DECISIONS — study `Nov-22-2026-01-vineeth-modal-optimizer-interference`

<!-- Dated decisions with their reason, newest last: D<n> (YYYY-MM-DD) decision. Why. What it rules out.
     Open questions for the owner go in a section "Open" at the top, each with options and a recommendation. -->

## Open

## Decided

- **D1 (2026-11-21)** Test the account in the main-study setting (hard math + word puzzles, the phase-2 code),
  not on the cheaper phase-1 tasks. Why: the owner's north star is stated for this setting, and the phase-2
  trainer already computes the two tasks' gradients separately, so separate optimizer states are a small change.
  Cost: about $13 per joint run, so two seeds on the three core arms and one seed elsewhere.
- **D2 (2026-11-21)** 48 rounds per run, no evaluation during a run. Why: Hard only passed 10% hard success near
  round 35 in the main study, and one evaluation costs about as much sampling as 8 training rounds.
- **D3 (2026-11-21)** The assigned task "8 hard + 4 companions" is not planned (PROJECT.md §8). Why: it changes
  signal and data together at 1.5 times the cost. The owner can reinstate it.
- **D4 (owner, 2026-11-22)** The $250 belongs to this study alone; Arnav's runs do not draw on it. `budget_usd`
  stays at 250.00. This closes the earlier open question O1. Planned runs are $152; the remaining $98 covers
  porting, canaries, failed runs and one extension.
- **D5 (owner, 2026-11-22)** PROJECT.md was rewritten in place with the owner's decisions of 2026-11-22
  (`project-instructions.md` §5): hard puzzles on two seeds; four held-out sets; hard held-out every 8 rounds at
  8 attempts; 48 rounds; baselines retrained; 16-bit weights kept for all runs and full checkpoints for the six
  core runs; W&B logging with a local copy; spend up to $250; free analysis on Hard, Unrelated and Related only.
- **D6 (2026-11-22)** The inputs from Babel are on Modal and verified (FINDINGS F2). This closes the earlier open
  question O2.
- **D7 (2026-11-22)** Hard-puzzle screening uses two stages, 16 then 48 more attempts, with the band 2–6 correct
  of 64. Why: the owner agreed to "64 problems, screened at 16 attempts, 2–10%", but 16 attempts give only whole
  sixteenths, so the band would mean "exactly 1 correct of 16", which mostly selects luck. Puzzle answers are
  short, so 64 attempts cost little.
- **D8 (2026-11-22)** Every run uses one GPU type (default A100-80GB). Why: the separate-state runs need 80 GB,
  and a comparison between arms on different GPU types would add a hardware difference to every hypothesis test.
- **D9 (2026-11-22)** Fallback for the hard pool (owner: "per your judgement"): any automatically graded task with
  correct answers under about 300 tokens, same screening. One seed is accepted for the free check of update
  sizes on the old logs, labelled exploratory.
- **D10 (2026-11-22)** The W&B secret exists on Modal and works: run `s01-verify-wandb` found the key in the
  container and the W&B API accepted it (default entity `RL-experiments`). This closes O3. The laptop has no W&B
  key, so the local copy of W&B data is exported by a small CPU experiment that uses the secret (PROJECT.md §9).
