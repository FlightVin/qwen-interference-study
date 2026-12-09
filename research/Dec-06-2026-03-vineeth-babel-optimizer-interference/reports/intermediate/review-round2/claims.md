# Review round 2: claims check of draft 2 (9 Dec ~21:05Z)

Tally: 5 WRONG, 4 OVERCLAIM, 7 OK-but-imprecise.

1. **WRONG.** "Largest gap SOAP r48". The largest is SOAP s0 r128 (15.4 vs 8.4, +7.0) and then r112 (+5.6). Round 48 is the only round where both seeds have data.
2. **WRONG.** "Without puzzles held-out puzzle 2–6%". That range holds only at the latest eval; any round gives 1–10% (Muon H s1 r48 9.86, s0 r16 8.20; SOAP H s0 r80 1.17).
3. **WRONG.** Panel 62 items. roles_manifest gives dup_cross_role_panel 1 and dup_within_panel 1, both Caesar cipher (14/16 kept). "Duplicate" means same task and same normalised answer.
4. **WRONG.** "Above √s by 0.015–0.14 in every block". Adam s0 block 1 is 0.677 vs 0.365 (a gap of 0.31). Summary "slightly above" overclaims: s1 block 2 is 0.477 vs 0.339.
5. **WRONG.** SOAP math-only held-out puzzle "1.6–6.7, does not rise". The minimum is 1.17 (r80). s1 r48 is 6.7 with interval 4.7–9.1, which excludes the baseline.
6. **OVERCLAIM.** "Muon gap larger than seed spread (5.4)". This holds only from about r112 on. Muon is higher at r16.
7. **OVERCLAIM.** Muon §6.2 "similar or higher later": at r48, s1 HR is 4.9 vs 6.9. "Falls after r96" rests on s0 only.
8. **OVERCLAIM.** "Panel tells the same story". It has only 3–4 pairs, gaps inside panel noise (baseline interval 8.1–18.9), and no Adam math-only panel. The Muon math-only r128 panel values are omitted.
9. **Imprecise.** SOAP summary should quote the primary window (1–128): −3.25 [−5.04, −1.92].
10. **Imprecise.** Clipping: Adam's m/√v cancels a common scale, so only step-to-step variation of the clip factor matters.
11. **Imprecise.** "Mixed round ≈ 2× cost" holds for Adam and SOAP. For Muon it is 1.0–1.5×.
12. **Imprecise.** Muon cost: its math answers are not always the longest; its puzzle answers (2,000–2,290 tokens) also drive the cost.
13. **Imprecise.** 43 vs 42 GB is correct (42.87 vs 41.90), but needs a clause: the shared-state checkpoint already holds diagnostic buffers and is about 2× math-only (20.6 GB).
14. **Imprecise.**
    - Muon truncation of 41–47% applies to math-only runs; shared-state runs peak at 27–36%.
    - Muon held-out puzzle peaks are 26–38%.
    - The r16 rows lack intervals (5.7–10.6, 5.0–10.6).
    - Item half-widths are about ±2–5.
15. **Imprecise.** "Compute-matched" should be "token-matched". Mixed runs cost 1.84× in seconds but 1.61× in tokens.

## Checked OK
- GRPO description.
- Settings and learning rates.
- Stall rule and the SOAP stall.
- Block tables.
- Contrasts.
- Held-out cells and intervals.
- Muon truncation and signal numbers.
- Coverage table.
- Cost table.
- Clip and cosine values.
- SGD section.
- Figure references.
- No internal IDs in the body.
