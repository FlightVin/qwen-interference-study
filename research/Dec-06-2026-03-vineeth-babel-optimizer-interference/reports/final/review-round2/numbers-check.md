## Independent number check of `reports/final/report.md` (round 2)

**Method.** I wrote my own loaders and scripts in `/private/tmp/claude-501/-Users-vineethbhat-Desktop-Courses-deep-rl-project-qwen-interference-study/bfb61abf-a4f1-436e-993e-f0ca74df0d32/scratchpad/review2_numbers/` (`load.py`, `a1.py`–`a7.py`). None of them imports the project's analysis code. They read `rounds.jsonl`, `steps.jsonl.gz`, `evals.jsonl`, `run_start_*.json` and `ckpt_log.jsonl` from export9. For the Phase B and cost numbers I compared against `phaseB_screen.md`, `cost.md` and DECISIONS. I edited no repository file and ran no git command.

### Errors, most serious first

1. **The Spearman correlations in §6.3 come from a tie-handling bug.** The report says: "in the Muon runs the two rise together (rank correlation 0.37–0.92), while in the Adam and SOAP math-only runs they move in opposite directions (−0.75 to −0.18)".
   - **Cause.** `reports/intermediate/build/muon_collapse.py` ranks with `argsort().argsort()`, which breaks ties in an arbitrary order. The no-math-gradient share per 8-round block takes values k/32, so it has many ties. For example, Adam math-only seed 1 has only 6 distinct values in 16 blocks.
   - **Correct values with average ranks for ties:** Muon 0.37–0.93 (H s0 0.80, H s1 0.37, HR s0 0.42, HR s1 0.38, HRsep s0 0.93, HRsep s1 0.91). Adam and SOAP math-only −0.79 to −0.36 (Adam s0 −0.79, Adam s1 −0.36, SOAP s0 −0.62, SOAP s1 −0.43).
   - **Reproduced bug.** Ranking with `argsort` gives exactly the build's −0.18 for Adam s1, −0.55 and −0.35 for SOAP, and 0.83 for Muon H s0.
   - **Effect.** The signs and the conclusion stay the same, but the numbers and `muon_collapse.md` are wrong.
   - **Second problem.** The correlation is between the no-gradient share and the **truncation share**, not answer length, but the paragraph presents it as answer length.
   - The round-1 claims check passed these ranges, probably with the same ranking method.

2. **§2.3 misstates why runs restarted and how the code changed.**
   - The report says: "Eleven of the 19 runs were interrupted at least once, by time limits, preemption or a storage failure … code differed between attempts only in checkpoint and storage handling."
   - The counts are right (item 1 under "Checks that passed").
   - **The causes are incomplete.** DECISIONS, 2026-12-08 00:20Z (amendment 2, the 128-round extension), records deliberate cancellations so that runs could resume under the new code:
     - muon-H-s1, soap-H-s1 and sgd-HR-s1 resumed at r49;
     - adam-HR-s0, muon-HR-s1, soap-HR-s1 and adam-HRsep-s0 resumed at r48;
     - adam-HRsep-s1 resumed at r16.
     These restarts were neither time limits, preemption nor storage failures.
   - **The code changes are understated.** Commit 20c3cbb changed the schedule (16 passes, not 8) and the held-out evaluation schedule. The same diff added the HRsep path, store-size records and `copy=True` in host streaming. DECISIONS argues that the training path is numerically identical. The study records therefore do not support "only checkpoint and storage handling". `boi_hash` takes 6 values across attempts.
   - **Fix.** Name the planned extension as a cause, and describe the code difference as "no change to the training computation, according to the study records".

3. **§4.3 gives the wrong range of negative cosines.** The report says: "Across all 12 mixed runs, the mean raw cosine is positive in 11, while 36–48% of single updates have a negative cosine."
   - "11 of 12" is correct: only soap-HRsep-s1 is negative, at −0.00096.
   - 36.1–48.2% is the range of the **6 shared-state runs** only. Over all 12 mixed runs the range is **34.9–52.5%**: muon-HRsep-s0 34.9%, soap-HRsep-s0 49.2%, soap-HRsep-s1 52.5%.
   - Denominator: steps where `cos_HR` is logged. Adam HR gives n = 683, the same as `mechanism.md`.

4. **Two verdicts do not follow the stated rule. The Conclusions also omit the result with the repeat as reference.**
   - a. **§5.3 / Table 4, SOAP seed 0, effect of separate states.** The report says "+4.83 points (1.00 times the gap, at the noise level)". The exact ratio is 4.8279 / 4.8462 = **0.996**, or 0.995 with the rounded 4.85 gap. Below 1 the rule says **"within noise"**.
   - b. **§3: "Against the repeat, the Adam seed-0 effect of puzzles … would be −7.88 points (1.6 times the gap)."** I recomputed −7.880, which is 1.62 times the gap. By the rule (above about 1.5) this is **"beyond noise"**, but the report gives no verdict word.
     - Summary 1 and Conclusion 1 ("neither effect is beyond noise") hold only with the original as reference. They should name the reference.
     - The Adam seed-0 remaining effect against the repeat is also −8.99 (1.85 times the gap) and is not mentioned.
   - c. **The Summary defines the rule differently from §3.** The Summary says "below about 1.5 times, it is 'at the noise level'". §3 uses three bands: below 1 = within noise, 1–1.5 = at the noise level, above 1.5 = beyond noise. Summary 2 then uses "within noise", which the Summary's own definition does not include.

5. **§6.5: "All differences between conditions are within noise, except separate-state seed 0 at round 16 (4.4 points below math-only, 1.0 times)".** This is false if "between conditions" includes separate-state against shared-state.
   - Muon seed 0, separate − shared, held-out math at round 96: **−4.88 points (1.13 times the 4.3 gap, at the noise level)**.
   - At round 80 it is −4.20 (0.98 times).
   - The claim is true for comparisons against math-only only.

6. **§6.3: "the share of updates with no math gradient changes by only +7 and −8 points".**
   - Seed 0 moves from 20/64 to 24/64 updates (31.25% → 37.5%), so **+6.25, or +6**. The "+7" comes from subtracting rounded percentages (38 − 31).
   - Seed 1 (20/64 → 15/64, −7.8) is correct.

7. **§7.3: "Checkpoints took about 20–126 GB per run."**
   - The smallest committed checkpoint in `ckpt_log.jsonl` (`existing_gb`) is **15.0 GB** (A-muon-H-s1).
   - Muon HR is 24.4 GB, Muon HRsep 28.0 GB, Adam H 20.6 GB, SOAP HRsep 126.2 GB.
   - Correct range: about 15–126 GB.

8. **§4.1 and Conclusion 1: "gaps over single 8-round blocks reach about 10 points, comparable to the 8.2-point noise gap".**
   - The largest Adam math-only − shared-state gap in an 8-round block is **11.5 points** (seed 1, 1.40 times 8.2). Seed 0's largest is 7.0.
   - The 3/7 stall row in `stalls_reach.md` also gives 11.5.

9. **Small rounding and wording errors.**
   - §5.1: "On seed 1, the shared-state run leads in every 16-round block from round 33 to 112, by up to 3.2 points." The exact largest lead is **3.12**, so 3.1. The 3.2 comes from subtracting rounded table values (38.7 − 35.5).
   - §5.1: "8.1, 4.1 and 1.1 points". The exact values are 8.11, **4.15** and 1.12, so the second is 4.2 by usual rounding. This is trivial.
   - §3: "At round 128 the repeat truncates 5% … and its clip binds on 27.1% of updates against 7.8%". 27.1% and 7.8% are **whole-run** rates. In rounds 113–128 the rates are 34.4% and 14.1%. Move the clip rates out of the "At round 128" sentence.
   - Summary 3 and §6.1: "the math-only runs decline after 32–48 rounds" and "improve for 32–48 rounds, then decline".
     - Muon math-only seed 0 has its 16-round best equal at rounds 17–32 and 49–64 (9.5 and 9.5). Its 8-round means stay at 8.0–10.9 through round 64, and it declines only after round 64.
     - Seed 1 peaks at rounds 41–48 (14.1).
     - Better: "plateau after about 16–48 rounds, then decline".
   - §6.1: "shared-state puzzle training success reaches only 34.2% and 51.3%". These are the values in rounds 113–128. The peaks were 44.5% and 59.1%. Write "ends at".

10. **Omission, not a wrong number.** §4.5 and §4.6 never compare held-out math between separate-state and shared-state for Adam.
    - Adam seed 0, separate − shared: **−6.9 points at round 128 (1.6 times, beyond noise)** and −9.6 at round 96 (2.2 times).
    - Seed 1: −1.8 points at round 128.
    - Conclusion 4 ("their effect on math training success is inconsistent") covers only training success.

### Checks that passed (recomputed from raw logs unless noted)

1. **Restart counts** (from `run_start_*.json`, the 19 non-SGD runs):
   - 11 runs have more than one start;
   - 9 runs have `resumed_from_round` > 0 (adam-HR-s0, adam-HRsep-s0/s1, muon-H-s1, muon-HR-s1, muon-HRsep-s0/s1, soap-H-s1, soap-HR-s1);
   - 3 runs have more than one start from round 0 (adam-H-s1, adam-HRsep-s1, soap-HRsep-s1);
   - adam-HRsep-s1 is the run that did both.
2. **Noise gaps:**
   - 4.846 (rounds 1–128) and 3.979 (rounds 1–64) for training success;
   - every 8-round block positive, largest 8.20;
   - largest 16-round block 7.67;
   - held-out math −1.76 to +4.30;
   - panel math +6.45;
   - bootstrap interval [3.74, 6.24] matches `contrasts.md`.
3. **Reference-copy sensitivity:** −7.88 (1.62 times); 16.0 − 11.6 = +4.39 (1.02 times); repeat held-out puzzles 1.5% at round 128.
4. **The stall rule on the noise pair** flags all three threshold pairs, 8.2 deep (2/5: blocks 5, 10, 12, 13; 1/3: 5, 10, 12, 15; 3/7: 11, 12).
5. **Stall onsets, depths and ratios:** Adam rounds 49/65/113 (7.0, 0.85 times) and 25/41/73 (10.2, 1.24 times); Adam separate-state seed 0 from round 89 (12.9, 1.57 times); SOAP rounds 73–88 (7.2, 0.88 times); Muon separate-state from rounds 57 and 81 (8.8 / 8.4; 1.07 / 1.02 times).
6. **Paired effects:**
   - All 18 effects over rounds 1–128 and all ratios in Table 4. Adam seed 0 is 0.625, shown as 0.62 against 4.85.
   - All effects over rounds 1–64: −1.51 (0.38), −5.92 (1.49), SOAP −1.76/+0.38, Muon +2.87/+4.66.
   - The two sign changes (+0.95 and +1.43) are the only ones.
   - Seed means −4.06, −1.07 and +6.92.
7. **Tables 1–3:** all 16-round block means, best blocks, rounds 113–128, and held-out math and puzzles at round 128. One correct Muon separate-state seed-0 answer (round 116) gives 0.05%, and math success is 0 in rounds 65–112.
8. **Held-out differences:**
   - Adam: 4.8 at round 64 (1.1 times), 7.8–8.9 (1.8–2.1 times), −4.7 (1.1 times) and −3.3; separate-state +1.8/−1.6.
   - SOAP: +7.0 (1.63 times), +5.0 (1.16 times), 4.4–6.4 at rounds 80–112, separate-state +4.0/+2.7, earlier lead of at most 6.1.
   - Muon: peaks 8.0/7.6; below 4.10 from round 48 (seed 0) and 64 (seed 1, 4.004); separate-state −4.4 at round 16.
   - Table 4 held-out rows: +48.7, +47.4, +44.3, +37.2, +12.2, +16.2.
   - Puzzle leads of at least 12 points from round 64 hold for the runs named.
   - Truncation 21–28% against 5%, and 20–41% against 2–21% at round 64.
9. **Panel:** shared − math-only at round 128 is 2.05–8.79 (at most 1.36 times 6.45); panel puzzles 25.3–27.0 (17.3–27.0 with separate-state); separate-state within 6.4 in all six pairs (Muon −5.27, −6.25); Muon shared-state seed 0 3.5%.
10. **Update sizes, rounds 1–48:** Adam separate 0.026 against shared 0.018; SOAP 0.039–0.041 against 0.027–0.029; Muon 0.104–0.106 against 0.079.
11. **Relative math update (`mechanism.md`):** 0.51–0.68; 0.351–0.477 against √s 0.322–0.361 (gap 0.015–0.138); 0.48–0.70 against 0.35–0.53 (gap 0.09–0.25); above √s in 32 of 32 blocks; s 0.104–0.278; Adam separate 0.91–1.22; SOAP 0.51–0.80 and 0.83–1.25; Muon separate 0.86–1.06 through round 104, then 0.86/0.46/0.31 (seed 0) and 0.83–0.86 (seed 1).
12. **Cosines:** shared-state raw means 0.0045 (Adam), 0.0011 (SOAP), 0.0112 (Muon). Adam `pre_cos` 0.00035 (shown as 0.0004). SOAP `pre_cos` at most 0.000124 in size.
13. **Clip-binding rates:**
    - shared-state: Adam 78.4% (coefficient 0.64), SOAP 60.7%, Muon 51.0%;
    - math-only: Adam 8.2%, SOAP 11.9%, Muon 5.3%; the original 7.8% and the repeat 27.1%;
    - separate-state, math and puzzle clips: Adam 15.0/68.6, SOAP 10.5/54.4, Muon 2.6/35.3.
14. **Signal:**
    - Adam informative groups 41–46 → 55–66%; updates without a math gradient 12–20 / 9–11%; SOAP 41–54 → 55–65%.
    - Muon 31 → 88 / 55% and 41 → 6 / 45 → 26%; truncation 2 → 59 / 48%; shared-state 25–28 → 53–61%; separate-state 100 / 95%.
    - Update-size ratios 0.97–1.07 against 0.71–0.98.
    - Tokens 2,604 → 4,095 and 2,463 → 4,144.
    - Muon separate-state truncation 16 → 58 → 85–95% and 55–79%.
    - Puzzles 20–39% against 34–59%.
15. **Puzzle-noise attempt** (36.5/70.1 against 33.9/43.2; 26.9 and 2.6; shared-state 58.5%). The same-code claim is consistent with DECISIONS 19:55Z and CHECKLIST.
16. **Separate states lower puzzle success in 6 of 6 pairs**, both in training (rounds 113–128) and on held-out puzzles (round 128).
17. **Cost:** every Table A1 value; GPU-hours recomputed (total 586.23); cost ratios 1.2–1.7, 1.8–2.3 and 1.2–1.4; separate-state Adam about the same as shared-state; puzzle tokens 739–2,252; Muon puzzles 1.6–2 times Adam; SOAP separate-state 126 GB.
18. **Phase B (against `phaseB_screen.md`):**
    - every Table 5 row; math training with the reserve pool [199, 30, 19, 21, 15, 8];
    - 1,590 of 1,804 math candidates; 61,632 answers, 4.55% truncated; 53 of 463 reserve items, 1,360 answers, 3.9%; 1,443 puzzles, 68,176 answers, 0.36%;
    - 7 of 24 math screening parts unfinished;
    - pilot values 44%, 4.2%, 1.2%, 15.6k tokens and "about 8 times" (DECISIONS 2026-12-07).
19. **No contradictions found between the Summary, §§4–6, §7 and the Conclusions**, apart from errors 4a–4c and 5.