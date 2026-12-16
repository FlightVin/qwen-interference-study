# Round 2 (second reading): decisions

Reviews: `cold-reader.md` (second cold reading), `numbers-check.md` (independent recheck of every number). The lead
author verified items marked "verified" with independent code on 16 December 2026.

## Applied
1. Rank correlations (numbers 1; verified): the Phase A script ranked ties in arbitrary order. A corrected copy
   (`reports/final/build/muon_collapse.py`, average ranks) gives Muon 0.37–0.93 and Adam/SOAP math-only −0.79 to −0.36.
   The text now says the correlation is with the truncation share, not answer length. The Phase A report and its build
   stay unchanged.
2. Restart causes and code changes (numbers 2; checked against DECISIONS 2026-12-08 00:20Z): the 64→128-round
   extension is named as a cause (seven runs stopped and resumed; finished 64-round runs retrained from the start);
   the code-change sentence now lists what changed and states that the training computation did not change.
3. Negative-cosine range over all 12 mixed runs: 35–53% (numbers 3).
4. Verdicts (numbers 4, cold reader 1, 3.1): Summary uses the three-tier rule; SOAP seed-0 separate states 0.996 times,
   within noise; Adam seed 0 against the repeat is 1.62 times, beyond noise, stated in Section 3 and Conclusions.
5. Muon held-out separate vs shared at round 96 (numbers 5): −4.9, 1.1 times, added.
6. +6 not +7; checkpoints 15–126 GB; Adam 8-round gaps up to 11.5 (1.40 times); SOAP 3.1 and 4.2; clip rates are
   whole-run; Muon math-only "plateau after 16–48 rounds, then decline"; Muon puzzle "ends at" with peaks (numbers 6–9).
7. Adam held-out math, separate vs shared (numbers 10; verified): seed 0 −9.6 at round 96 (2.2 times), −6.9 at round
   128 (1.6 times, beyond noise); seed 1 −1.8. Added to Section 4.6.
8. Separate-state puzzle pattern (cold reader 3.3; verified): holds at the end of training; SOAP seed 0 leads on
   held-out puzzles at rounds 32–80 by 6–8 points. Reported as an end-of-training sign count over six pairs.
9. Wording: "transfers" → "generalises to held-out puzzles"; learning-rate paragraph rewritten; update-size sentence
   simplified; clip "cancels" qualified; Figure 5 and Figure 6 captions corrected; "parts" replaced; layer analysis
   named by its question; "puzzle gap" in Section 5.3.

## Not applied
- Reducing stall paragraphs to one sentence (cold reader 7): the mandate requires stalls per optimizer; they are short.
- Muon drift as a multiple of Adam's (cold reader 4): the number is not in the sources.
- Relabelling Figures 2 and 10 inside the images: figures are not regenerated; captions define the labels.
- Removing tool paths from Appendix C: the build commands must be runnable.
