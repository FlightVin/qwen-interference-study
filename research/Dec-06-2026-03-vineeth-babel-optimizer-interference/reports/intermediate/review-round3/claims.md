# Claims check (summary of findings, round 3)

About 600 table cells (Tables 1–13, A, B1) match build/out/ to the shown precision. About 170 prose numbers were checked; 22 problems found:

1. §7.1 "clearly larger … All other single-seed effects are inside the noise": overstated (−6.01, +5.60 only ~1 point above 4.62) and false ("all other": Adam intervention s1 +6.97; SOAP intervention s0 +5.59 at R96; held-out SOAP s1 r80 +5.1, SOAP HRsep s0 r96 +6.1; all puzzle effects).
2. "puzzles cause no loss" on held-out: Adam s1 r48 −4.7 [−8.4, −1.3]; Muon s1 r16 −2.5 [−5.1, −0.1]; Adam s1 r64 −3.3.
3. Adam s0 stall flagged again at blocks 15–16 (rounds 113–128) after recovery.
4. §7.2 held-out range 7.3–16.0 → 6.2–16.0 (SOAP H s1 r128 6.2).
5. Summary 5 puzzle ranges cover only Adam/SOAP shared-state and Adam/SOAP math-only originals.
6. App. B Adam s0 panel +8.8 (not 8.7) and exceeds the 6.45 repeat gap.
7. "two to three times smaller" holds for rounds 9–64 only (1.4–2.1× later).
8. 0.02–0.14 → 0.01–0.14.
9. Limitations truncation pair mixes sources (training 5.8/5.7 vs 15.1/18.5; held-out 5/5 vs 20/22).
10. "SOAP math-only cheapest": Adam repeat 13.70 GPU-h is cheaper.
11. "Muon rounds slowest / answers longest": holds for math-only rounds and puzzle answers only.
12. "mixed round 1.2–1.4×": shared-state only (separate-state 0.83–1.02, 47 rounds).
13. §7.2 truncation ranges exclude the repeat (2% r64, 5% r128).
14. §6.1 "12–19%" zero-math share: math-only originals only (repeat 20.3; shared-state 9.4–10.9; Adam HRsep s0 21.9).
15. Summary 3 Muon "about 32 rounds" vs 32–48; "most of signal" fits seed 0 only.
16. Summary 5 "78–84% in rounds 113–128" covers the three shared-state runs that reached 128.
17. §7.1 held-out list should include SOAP seed 1 (round 80, +5.1).
18. Pre-registered window 1–64 not shown; Adam s0 interval there includes zero.
19. Block gaps (6.5, 8.1) are within the repeat's 16-round block gaps (up to 7.7).
20. "repeat stays above from round 17": no per-round table; say "in every 16-round block".
21. Claims without a build table (pilot facts, attempt details, checkpoint sizes, SGD LR) → cite source.
22. App. C SGD seed-1 run: 80 valid rounds (86 logged).
