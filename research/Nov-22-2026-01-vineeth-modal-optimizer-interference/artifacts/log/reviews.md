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

## Review 3 — 2026-11-23 02:18 EST

**a. Progress.** Done since 00:17: core seeds 2 and 3 (48 rounds); extensions of h, u seeds 2–3 to 64; uh s2,
uhsep s2, peasy, phard, ub2, hb2, unoclip, ualt. Running: usep s2/s3 extensions, hyoked s2 (64 rounds), hevent s2,
uh s3, uhsep s3. Not yet submitted: seed 4 of the core, hyoked s3. PROJECT §7 wants planned runs done by end of
11-25: on track to finish ~11-23 noon, **about 2.5 days ahead**.

**b. Money.** Metered $102.15; committed with active runs at full limit $142.83. Measured cost per 48-round run:
h ~$5–6, u ~$6, usep/uhsep ~$9 (longer answers), x64 $2–3. Remaining plan: seed 4 core + x64 (~$35), hyoked s3
(~$9), exports and storage (~$9) → ~$195 total. Fits with ~$55 for follow-ups. D21 trigger not reached.

**c. Evidence.** H1: supported in s2 (6/6 blocks); s3 undecided by the pre-set rule only through the step-1 split
artifact (D23); without step 1, in band in all blocks of both seeds — confident. H2: no data yet (hyoked s2 running);
the key open test. H3: decisive test met on 33–48 in both seeds (F18); validity check and puzzle-training condition
miss; window 49–64 pending. H4: undecided by rule (no late block); cut persists via continued puzzle arrivals (F17,
one seed). H5: s2: block-1 R 0.57 (> 0.5), h − uh = 3.9 < 4 → success test not judgeable in s2; uhsep restores
(0.95); premise "never solved" false (F13). H6: hevent running. H7: supported, one seed (F15). Slowdown reproduced in
both seeds and both windows (gaps 6.1, 8.6; 10.8, 14.8).

**d. Direction.** Seed 4 is still worth running: H3 rests on 2 seeds, and seed 2's usep overshoot (> N) needs a
third trajectory. Change: submit seed 4 now, not after the second wave (it is planned, money fits, and wall time is
free). Follow-up candidates, to choose after H2: (i) why usep overshoots h in s2 — the √2-larger total step vs
help from puzzle updates; (ii) why answers grow longest in usep (behaviour). Nothing in progress is wasted.

**e. Risk.** Over-claiming the fix: usep's hard answers are much longer and its total step larger, so "separate
states remove the slowdown" could partly be "a bigger step and longer answers help". Response: report total update
norms and answer lengths beside every usep claim; design the follow-up to isolate the step size.

**f. Waste.** None in money. Near miss: usep/uhsep runs finished 2–4 min inside 2:45. Rule: give separate-state
runs 3:15 (done for seed 4).

**g. Next 2 hours.** Submit h, u, usep seed 4 + x64; read hyoked s2's first round, release hyoked s3; harvest as runs
end; start the W&B export. Stop: no new analysis features until H2 is in.

## Review 4 — 2026-11-23 04:18 EST

**a. Progress.** Done since 02:18: usep s2/s3 extensions (F20); hb2, ub2 (F17); hevent (F19); uh s3, uhsep s2/s3
(F22); hyoked s2 (F21); h s4, u s4; W&B batch 1. Running: usep s4, hyoked s3, hyoked2 s2; queued: s4 extensions.
Of the 22 planned runs, 21 have ended; usep s4 remains. PROJECT §7: **about 2.5 days ahead**.

**b. Money.** Metered $148.43; committed with active runs at full limit $190.10. Remaining planned: s4 extensions
(~$9). Follow-up F-dose ~$13; storage ~$8 → ~$220. Fits; D21 trigger not reached. Margin after that ~$30.

**c. Evidence.** H1: supported in s2 and s4, undecided in s3 only via the step-1 split artifact (D23) — confident.
H2: seed 2 hyoked = u within 1 point in both windows; validity fails in 1 of 8 blocks (arrivals) → corrective rerun
running (D24); hyoked s3 running — fairly confident the cut is sufficient. H3: supported on 33–48 (2 seeds);
undecided on 49–64 (1 of 2 recovers); s4 pending. H4: undecided by rule; the cut persists through continued puzzle
arrivals (one seed). H5: undecided by pre-set rules; update sizes behave as predicted in both seeds; smaller cut,
smaller slowdown. H6: supported on update size (one seed); learning barely changed. H7: supported (one seed).
Competing explanation "behaviour" (short answers): ruled out in seed 2 by hyoked (short answers without puzzles).

**d. Direction — change course.** The planned runs are nearly complete. The open scientific question is no longer
"is it the step cut" (H2 says yes) but "how does learning depend on the cut": a 5× cut stalls learning, a 2× cut
barely matters (F19, F6). Starting now I would map this dose response; so I start it now (D25, F-dose: hlr05, hlr2,
seed 2). Nothing in progress is wasted; hyoked2 follows the protocol and doubles as a yoked replicate.

**e. Risk.** Over-reading one-seed exploratory results (H2 s2, H4, H6, H7, F-dose) as confirmed. Response: every
claim in the report carries its seed count; H2 is confirmed only if hyoked s3 (and hyoked2) agree.

**f. Waste.** Two watchers started with a shell `&` (untracked; no cost). Rule: start watchers only as tracked
background tasks.

**g. Next 2 hours.** Run the tests for the new arms, then submit hlr05/hlr2; harvest usep s4 and the s4
extensions; W&B batch 2; start the figures and the report's results section. Stop: no more second-wave seeds.

## Review 5 — 2026-11-23 06:18 EST

**a. Progress.** Since 04:18: all 22 planned runs have ended (usep s4 last) and all six-plus-three x64 extensions;
hyoked s3, hyoked2 s2, hlr05 done; W&B copy of 30 runs; competing-explanations table. Running: hlr2 (round 44/48).
PROJECT §7 wanted the planned runs done by end of 11-25: **done 2.7 days early**. Report, audit and figures remain.

**b. Money.** Metered $182.36; committed $186.03. Plan: hlr2 (~$1 more), storage ~$6. That leaves ~$55, which this
review assigns to seeds 5–6 of the core (~$41, D26). End total ≈ $235.

**c. Evidence.** H1: supported s2, s4; undecided s3 only via the step-1 artifact — confident. H2: supported in the one
valid seed (s3, 33–48); s2's two yoked runs agree within 1.2 points but fail the per-block check — fairly confident.
H3: pre-set window supported (2 of 3), second window undecided (1 of 3); seed variance large — **not sure**. H4:
undecided by rule; persistence comes from continued puzzle arrivals (one seed). H5: undecided by pre-set rules; update
sizes as predicted. H6: supported on update size (one seed). H7: supported (one seed). New: halving lr stalls hard
learning like the 5× cut (F25, one seed): learning is very sensitive to the step on real-gradient steps.

**d. Direction — change course.** The most informative next step is not a mechanism probe but more trajectories of
the core comparison, because the fix's verdict (H3) is the weakest link and the owner's main question (D26). Starting
now I would also have run 5 seeds of the core from the beginning instead of 3 + one-seed side arms; noted for the
report's limits. Nothing in progress is wasted.

**e. Risk.** Mis-stating H3: "separate states remove the slowdown" would be over-claimed from 2 of 3 seeds with a
seed that fails completely. Response: report per seed and per window, give the north-star comparison usep vs h with
ranges, and state plainly that the step is restored in all seeds while learning is restored in some.

**f. Waste.** The early-preemption defect cost one failed hlr2 attempt (~$0.30) and a test cycle; rule recorded
(IMPLEMENTATION-LOG). No other waste.

**g. Next 2 hours.** Submit seeds 5–6 (h, u, usep); write the report's results sections and figures from the 30+
harvested runs; start the audit checklist. Stop: no further new arms.

## Review 6 — 2026-11-23 08:17 EST

**a. Progress.** Since 06:18: hlr2 harvested (F28, dose response complete); report draft; independent review
(audits/2026-11-23-independent-review.md, F29); seeds 5–6 submitted, u-s5, h-s6, u-s6 harvested (rounds 1–48 once).
Running: h-s5, usep-s5, usep-s6 (~2 h of ~2.5–3 h). PROJECT §7: planned runs done 2.7 days early; still ahead.

**b. Money.** Metered $220.72 (Modal); estimate $220.42; committed with active runs at full limit $231.67. Remaining
runs need ~$1–3 more; storage ~$6. End ≈ $230–238 < $250. No room for another GPU arm of any size; none planned.

**c. Evidence.** H1 supported s2, s4; s3 undecided only via the step-1 artifact — confident. H2 supported in the
valid seed s3; s2 agrees but invalid by rule — fairly confident. H3 33–48 supported (2 of 3), 49–64 undecided —
not sure; seeds 5–6 decide how it is worded. Slowdown in new seeds: h−u = 6.8 (s6); s5 pending (u-s5 4.4%). H4, H5
undecided by rule; H6, H7 supported (one seed). Scope: all effects are training fit; held-out unresolved (F29).

**d. Direction.** No change of course. The seeds 5–6 runs are the most informative work left and should finish.
Starting now I would not add runs: money is spent. The remaining value is in analysis and honest wording.

**e. Risk.** Reporting "restores learning" from training fit when held-out pass@1 does not resolve it (F29), or
pooling seeds 5–6 into the pre-set H3 test. Response: the report's scope note leads; seeds 5–6 reported per the
F-core-more rule beside, not inside, the pre-set verdict.

**f. Waste.** None measurable. Watchers are tracked tasks; each harvest is checked once.

**g. Next 2 hours.** Harvest h-s5, usep-s5, usep-s6; rerun analysis/competing/figures; F30; W&B batch for the
remaining runs; final report wording; start the audit. Stop: no new GPU runs; no new arms.

## Review 7 — 2026-11-23 10:55 EST

**a. Progress.** Since 08:17: all six seed-5/6 core runs harvested (rounds 1–48 once); F30 (core over 5 seeds), F31
(seed 4 from logs); W&B copy complete (41 runs). Owner extension (§12, $280): F-heldout running (s6 done; s2–s5 on
their 2nd–3rd model), F-seed4 done at no cost, hard-puzzle re-evaluation submitted (D29). Owner §13 (law, related
work): all 8 papers read by fetch agents; law table and figure built (`reports/tables/law.md`). PROJECT §7: ahead.

**b. Money.** Metered $251.57; committed $256.3 before the hpz job (+$10.17 worst case). Remaining: F-heldout tail
~$5, hpz ~$6–10, storage ~$8 → end ≈ $270–275 < $280. No room for any training run (uh/uhsep s4 dropped, D29).

**c. Evidence.** H1 supported (s2, s4; s3 via step-1 artifact) — and the law holds in 85/90 shared-state blocks within
2× (87/90 without step 1), with R above S in most blocks (median R/S 1.1–1.6) — confident on step size. H2 supported
(valid seed s3) — fairly confident. H3: pre-set supported on 33–48, undecided on 49–64; five seeds: usep mean 13.1 ≈ h
11.9, u 4.6 — confident for training fit. Held-out (F-heldout, partial): s6 h 3.0 / u 3.1 / usep 4.2; s5 h 6.9 / u 3.5;
s2, s3 h = u — so far the training-fit gap does not carry to held-out problems. H4, H5 undecided; H6, H7 supported (1 seed).

**d. Direction.** No change beyond D29. Finishing F-heldout is the most informative open item (owner priority 1).
Starting now I would have measured cost on one model before writing per-seed jobs with 3 models and a 2 h limit:
jobs s2–s4 may time out on their third model (66 min/model on s4). The per-model skip makes a resubmission cheap.

**e. Risk.** Stating "separate states help" without qualifying that it is training fit while held-out shows nothing
— the opposite error is also possible with partial data. Response: verdict only by the pre-set F-heldout rule once
all 15 models are in; report both sets side by side from the same models.

**f. Waste.** The hpz cost estimate was too low (2× per model); a re-run of any timed-out third model costs ~5 min
start-up. Rule: measure cost on one unit before sizing time limits of the rest (applied to hpz: 3 h).

**g. Next 2 hours.** Resubmit any timed-out F-heldout model; harvest; run heldout.py; write the report's held-out
answer, Section A ("The quantitative law") and Section B ("Related work"). Stop: no new runs beyond hpz.

## Review 8 — 2026-11-23 12:17 EST

**a. Progress.** Since 10:55: report sections 9 (law) and 10 (related work, 8 papers + 3 methods read) done (owner
§13); final audit done, all its errors fixed (F32, audits/2026-11-23-final-audit.md), diagnostics D1–D10; D31 (GPU
variants) recorded; offline copies of all 168 W&B charts; W&B upload and backup tooling built. F-heldout: 13 of 15
models + usep-s4 done; hpz 1 of 4. Local checkpoint download 3 of 6. Well ahead of PROJECT §7 (deadline 11-27).

**b. Money.** Metered $264.22; committed $276.18 (hpz and tail at full 3 h limits). Expected end ≈ $272–276 incl.
storage until the wipe (~$1.6/day; the wipe needs the owner's approval). Fits $280 only if nothing else GPU runs; if
hpz hits its limit before the 4th model, I report 3 of 4 models rather than resubmit. Download egress: cost unknown.

**c. Evidence.** H1 supported s2, s4 (+s5 follow-up); s3, s6 undecided via the step-1 artifact — confident; the law
holds within 2× in 87/90 shared-state blocks. H2 supported in the valid seed s3 — fairly confident (floor effect
noted). H3 **undecided** by the full pre-set rule (validity and puzzle condition fail in s2, s3; success met 2 of 3) —
correction from earlier reviews; training-fit recovery over 5 seeds is clear (13.1 vs 11.9 vs 4.6). Held-out:
usep − u +0.65 [−0.39, +1.82] in 3 seeds so far — no measurable help; h − u +1.30, positive only in s4, s5. H4, H5
undecided; H6, H7 supported (one seed).

**d. Direction.** No change. Remaining value is in finishing F-heldout and writing the verdict honestly. Starting
now I would have run the audit before drafting the report's verdict lines, not after.

**e. Risk.** Overstating the fix: "separate states restore learning" must say training fit, with held-out showing no
measurable gain, and H3 undecided by its own rule. Response: section 1 is rewritten from the final numbers only.

**f. Waste.** An H3 verdict that ignored part of its rule survived four reviews; a units bug (×100) in the new
puzzle-condition check was caught on first run. Rule: every pre-set test is coded with all its clauses and printed
clause by clause; any rule change is diffed against PROJECT.md §2 text.

**g. Next 2 hours.** Harvest tail and hpz; final F-heldout verdict; rewrite section 1 and north star; F33; hashes
job → bundle download → verify; W&B upload; handover. Stop: no new GPU work of any kind.

## Review 9 — 2026-11-23 14:17 EST

**a. Progress.** Since 12:17: all re-evaluations done (F33 held-out, F34 hard puzzles); report presents the held-out
result per owner §15 (scope, side-by-side table, power: detectable 1.1–3.4 points); report final draft; handover
written; W&B analysis layer uploaded (run s01-analysis-60b8ac2, artifact s01-report, 28 summaries; host is
forge.coreweave.com/wandb); local backup verified against Volume SHA-256 (ckpt 6/6; bundle 6,083/6,086 + 3 annotated;
late files 10); main-study data verified as already held locally. No job running. Every CHECKLIST item is done except
the owner-approved Complete Modal Cleanup and the freeze. Four days ahead of PROJECT §7.

**b. Money.** Metered $270.58 of $280; nothing committed. Only storage accrues (~$1.6/day) until the wipe. Fits.

**c. Evidence (final).** H1 supported s2, s4 (+s5); law within 2× in 87/90 blocks — confident. H2 supported s3 —
fairly confident. H3 undecided by the full pre-set rule; training-set recovery clear over 5 seeds (+9.6 at final
weights), held-out: no measurable slowdown to repair (power-limited). H4, H5 undecided; H6, H7 supported (one seed).

**d. Direction.** Nothing left to run; the money left (~$9) buys no informative experiment. Waiting is only on the
owner's wipe approval (asked 14:05 EST with the full list of what would be deleted and what would remain).

**e. Risk.** Deleting data before it is safe, or deleting without the explicit approval. Response: nothing is
deleted until the owner writes an explicit approval; backups are hash-verified; the wipe list was shown in full.

**f. Waste.** The bundle download failed once on a Volume symlink and once dropped 77 test checkpoints through a
too-broad filter; both caught by comparing against the Volume hash list. Rule: drive downloads from the
authoritative file list (the Volume hash manifest), never from a separate walk.

**g. Next 2 hours.** Wait for the owner's approval; on approval run the wipe, record each deletion and the final
cost, list the workspace, `mx freeze`, CronDelete the review job. Stop: everything else (no new analyses).
