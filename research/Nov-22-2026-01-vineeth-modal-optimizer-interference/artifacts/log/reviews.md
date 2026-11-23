# Two-hour reviews — study s01 (owner instruction 2026-11-23)

## Review 1 — 2026-11-22 23:17 EST (start of the cycle)

**a. Progress.** Done since the start (~19:40): self-tests; port to `src/` with 24 unit tests (+1 fp32 test, not
yet run); fake end-to-end of all 13 arms; old-log analysis (F6); canary (F8); pools (F9). Running: base evaluation;
`h`, `u` seed 2; `usep` seed 2 pending a GPU. PROJECT §7 wants the core started by end of 11-24: **about 1.5 days
ahead**. Seed 3 waits only for the first round line of each seed-2 arm.

**b. Money.** Metered $6.32 (estimate $6.24); committed with active runs at full limit $38.8. Plan D18: expected
total ~$145, worst ~$195 of $250. Fits. The pool build cost $4.6 against ~$2 planned (stage 2 kept 2,124
candidates); the rest of setup came in under plan.

**c. Evidence.** No 48-round result yet. H1: old logs support it (R = 0.22, R/S 1.0–1.7, one old seed; F6),
moderately sure. H3: canary round 3 shows the mechanical half (first hard step 0.064 separate vs 0.011 shared)
— by construction, not evidence of learning. H2: old Related runs are a counter-hint (step cut to ~0.45 without
slowdown); unsure. H4–H7: no evidence yet beyond the simulation (F1).

**d. Direction.** The next runs (core seed 2/3) are still the most informative: every hypothesis is judged
against them. Starting now I would do the same, with one change: release `hyoked` as soon as `h` and `u` seed 2
finish rather than after seed 3, because H2 is the hypothesis the old logs put most in doubt. Nothing in progress
is wasted.

**e. Risk.** The slowdown may not reproduce at 48 rounds on the new seeds (old gap in rounds 33–48: 9.8 and 4.0
points; seed spread up to 5.6). Then H2/H3's success tests cannot be judged. Response: the update-size tests stay
decisive; seed 4 of the core is planned; extending `h`, `u`, `usep` to round 64 is first in line for spare money
(old gap widened to 6–13 points by rounds 49–64).

**f. Waste.** The first pool submission died in 3 s on a generator setting (spell-backward > 10 letters).
Rule: run every new generator configuration once on the laptop (scratch venv) before a GPU submission.

**g. Next 2 hours.** Read the first round lines of the three core runs; release seed 3 of `h`, `u`, `usep`;
harvest the base evaluation; run the test suite once more for the fp32 test. Stop: no further code changes to
the training path while seed 2/3 run, unless a run fails.

## Review 2 — 2026-11-23 00:17 EST

**a. Progress.** Since review 1 (23:17): base evaluation done (F11); owner raised the run cap to 24 (D22) and
asked for the round-64 extension (D19); all six extensions, `hyoked` s2 (64 rounds) and seed 2 of the nine
second-wave arms are submitted. Core seed 2 at rounds 24–33, seed 3 at 21–32. PROJECT §7 wants the planned runs
finished by end of 11-25; at this rate they end around 06:00–08:00 on 11-23: **about 2 days ahead**.

**b. Money.** Metered $35.77 (running containers included). Committed at full limits ~$175. Plan D21: expected
~$176, worst ~$235. Fits; no cut needed (D21 trigger not reached).

**c. Evidence (interim, seed 2, rounds 24–33; not tested).** H1: last 8 rounds U_hard(u)/U_hard(h) ≈ 0.016/0.072 =
0.22 against S = √0.028 = 0.17 — in band, as in the old logs; fairly sure it will hold. H3 validity: `usep`'s hard
update 0.082 per round, the size of `h`'s, as constructed. Success: too early (h 5.3%, u 3.1%, usep 7.6% over the
last 8 rounds; seed noise is larger). H2, H4–H7: no data yet.
New observation: `usep` hard answers are already longer (3,766 tokens vs h 3,156, u 2,290), so its rounds take
~150 s against ~96 s.

**d. Direction.** The queue is right: everything planned is submitted, and nothing in progress is wasted. Starting
now I would chain `hyoked` from the beginning as I now do. Not yet decided: seed 4 of the core and its extension
(~$28); decide at the next review from the metered rate.

**e. Risk.** Time limits. `usep`'s longer answers make its rounds slower; forecast for `usep` 48 rounds ~2.3 h
against `time=02:45:00`, extension ~1.0 h against 1:30. If a run hits its limit it stops cleanly at a checkpoint;
then I resubmit with `--rerun` (finished phases skipped, resumes from the last checkpoint). Watch `usep-s3` too.
Second risk: `mx status` shows `s01-usep-s3` PENDING while its log shows round 21 — a stale state display;
check at the next event that it reaches a terminal state.

**f. Waste.** None of note. The first chained submissions were blocked by the old cap of 8 (no cost).

**g. Next 2 hours.** Read the first rounds of the nine new arms; release seed 3 of `uh`/`uhsep`; at the first
completions harvest, run `analysis.py`, and check each `rounds.jsonl` holds each round once. Stop: no code
changes on the training path while runs are in flight.
