# Review round 1: claims checked against code and data (draft 1, 9 Dec 21:05Z)

Tally: 12 WRONG (3 of them overclaims: items 3, 9 and 12), 1 UNSUPPORTED, 1 partly supported, and 1 correct but needs a note.

1. **WRONG: "Puzzle runs score the same or higher on held-out math for all optimizers" (§1, §7).**
   - Counter-cases:
     - Adam s1: r16 5.66 vs 6.45, r32 6.25 vs 8.69.
     - Muon s0: r16 4.98 vs 8.01.
     - Muon s1: r16 5.08 vs 7.62, r48 4.88 vs 6.93.
   - The §5.2 claim "SOAP ahead at every matched round" is also wrong:
     - SOAP s1 r16: 6.15 vs 6.93.
     - SOAP HRsep s1 r32: 6.45 vs 7.23.
   - The effect is mixed by seed and round.
2. **WRONG: "Adam/SOAP 8–15% at latest eval".** The actual range is 6.45–15.43. For Muon, use 1.27–4.00.
3. **WRONG (overclaim): "lead over Muon understated by the length cap".** At r64, Muon truncates more (20–41%) than Adam (6–11%) and SOAP (3–5%). The claim holds only at r128.
4. **WRONG: "−0.7 to −3.5 for Adam and SOAP".** SOAP s1 is +0.05.
   - The seed mean is recomputed at the shorter R. Adam s0 over rounds 1–36 is −0.17, so the Adam lag comes mostly from s1.
   - SOAP s0 at R=48 is −1.50.
   - Show each seed at the seed-mean R.
5. **WRONG: "about 21% truncation for Adam and SOAP at r128".** Only two runs are at r128: Adam HR s1 (21.29) and SOAP HR s0 (20.80). SOAP H s0 is 13.18.
6. **WRONG: Adam ratio "0.35–0.41 after block 1".** The range is 0.35–0.48 (s1 block 2: 0.477). The ratio lies above √s in every block, by 0.015–0.14. Say "slightly above".
7. **WRONG: "seeds differ by up to 4 points".** Adam HR r64 differs by 5.4. Muon H r48 differs by 4.9.
8. **WRONG: "pre-registered windows 1–64 and 1–96".** Only 1–64 was pre-registered. 1–96 is the amendment-3 common horizon. The primary window is 1–128 (PROJECT.md:27–28, 58).
9. **WRONG (overclaim): "Muon does not learn math".** Muon training success reaches 10%. Muon H held-out peaks at 8.01 and 7.62 at r16. Write: "gains early, then declines below baseline".
10. **WRONG: puzzle range "24–52" / "29–47".** SOAP HRsep s1 at r32 is 19.14.
11. **Imprecise: "Muon falls below baseline after r16".** It falls below from r48 (s0) and r64 (s1).
12. **Overclaim: "Gradient conflict is not the cause".**
    - The cosine covers only steps where both gradients are nonzero (n=500/780).
    - The clipping comparison (79.0 vs 5.1) pools runs with different horizons.
    - Write: "does not appear to be".
13. **UNSUPPORTED: checkpoint and memory size claims for separate-state runs.** DECISIONS gives adam-HR 42 GB and adam-HRsep 43 GB. Cite this or remove the claims.
14. **Partly supported: "silent updates become rarer for Adam/SOAP".** Adam H s1 is flat (25.0, 23.4, 25.0). Adam H s0 rises to 37.5 before it falls.
15. **CORRECT, needs a note: panel of 64 math and 62 puzzle items.** This matches the data, but PROJECT.md:126 plans 64 + 64. State the deviation and its reason.

## Checked CORRECT
- **Design facts (§2):** token limit, sampling, selection rule, item counts, round structure, all optimizer hyperparameters, LRs, clip, weight decay, eval schedule, panel rounds, precision policy, L40S, and the drift calibration facts.
- **Analysis code:**
  - The paired effect is mean(HR − H) over rounds 1..R, recomputed for Muon s0 R=64 and Adam s0 R=63.
  - The bootstrap is a moving block of 8 with 2000 resamples. The seed-mean interval averages per-seed draws.
  - The zero-math metric is as described.
  - The norm ratio matches the pre-registered sqrt_test, with s = Σv_H/Σ(v_H+v_R).
  - GPU-hours = (round + eval seconds)/3600.
  - Tests pass 11/11.
- **Coverage and other values:** the coverage table and every other contrast, cost, held-out, panel, stall, signal, SGD and baseline value match.
