# DECISIONS — study `Nov-21-2026-01-vineeth-modal-optimizer-interference`

<!-- Dated decisions with their reason, newest last: D<n> (YYYY-MM-DD) decision. Why. What it rules out.
     Open questions for the owner go in a section "Open" at the top, each with options and a recommendation. -->

## Open

- **O2 (2026-11-21) — inputs from Arnav.** The phase-2 dataset files (`data/final/*.json`) and the `rounds.jsonl`
  and `run.json` of the six main-study runs are on Babel under his storage. Nothing in this study can start
  without the datasets; the free check of H1 needs the logs.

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
