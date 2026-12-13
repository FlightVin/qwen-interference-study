# STATE — study Dec-06-2026-03 (2026-12-09 01:00Z)

Objective: does adding hard puzzles slow GRPO math learning, and which mechanism (direction, clipping,
optimizer state, sparse reward) explains it, across SGD/Adam/SOAP/Muon and four model/thinking phases.

Scope (owner, 2026-12-13 ~00:47Z, PROJECT A4): Phases C and D cancelled. Phase A complete (19 runs to r128; SGD
descoped 9 Dec). Phase A report refreshed with all data (export9, 13 Dec ~01:10Z). Numbers check of the refresh done (01:20Z). Phase B (Qwen3-1.7B, thinking on) forecast
drafted and sent to the owner 13 Dec ≈02:55Z (artifacts/inv/phaseB-forecast-2026-12-13.md: ≈4,600–8,200 L40S GPU-h
without SGD, mixed run 9–18 days on one L40S, ≈1 TB checkpoints vs 500 GB). Waiting for owner answers on budget, SGD
and storage; no Phase B submission before. Code-freeze items (CHECKLIST) come first.

Established:
- Harness works on Babel. Phase A data final (selection v2 after the grader audit). Precision policy verified by an
  independent code audit (audits/implementation-audit.md; 3 minor issues deferred to B–D).
- LR calibration (training-only pilots, fp32 probe drift; amendments 2–4 in DECISIONS): Adam 2e-6, SGD 2.5e-3,
  Muon 1.2e-5, SOAP 4e-6. SOAP runs at ~7× less probe drift than the reference (its 1.2e-5 failed the step gate).
- Mechanism notes from pilots: at equal LR, Muon and SOAP change the policy far less than Adam for similar weight
  motion; the bf16 per-token KL is a rounding floor (fp32 probe used instead); k3 max is single-token dominated.
- First primary run (Muon H s0): training math success 5.3% → 7.9% (rounds 1–16 vs 49–64; baseline expectation
  4.6%); held-out math fell 3.9% → 1.2% (r16 → r64; baseline 4.1%) and the unscreened math panel 13.3% → 6.1%.
  One seed; descriptive only; held-out results never drive decisions.

Uncertain / risks:
- Whether H vs H+R differences exceed GPU run-to-run noise (same-seed replicate and adam-HR attempt-1 vs retry
  will measure it).
- Babel NFS incident (8 Dec ≈16:57–17:50Z): 10 runs failed or hung. All 7 committed fp32 checkpoints passed CRC-32 and
  logged-weight-norm checks and are resumed from them; 4 runs without a usable checkpoint restart from round 0
  (DECISIONS 2026-12-08 23:30Z).
- Storage is the binding constraint: 62 GB free of 500 GB (00:43Z 9 Dec). Rolling checkpoints are 15–62 GB per run
  (SOAP largest) and ≈440 GB is held, ≈250 GB of it by 6 queued resumes. Three running runs have no checkpoint yet
  (guard skipped). The guard no longer deletes a committed checkpoint before writing (code 8561288); jobs started
  earlier still carry the old delete-first path.

Owner amendment 2 (2026-12-07 ~23:55Z): all 96 runs go to 128 rounds; the 10 completed 64-round runs restart from the
original weights (old results archived in superseded-64r, not analysed); running runs are extended only from full
fp32 checkpoints; no final weights kept. 64-round findings above are superseded descriptive context only.

Owner amendment 3 (2026-12-09 ~01:55Z): all runs stay at 128 rounds; an intermediate Phase A report (Markdown + PDF,
fully reviewed) is due 11 Dec 16:00Z using all verified results then; every Phase A run should have ≥ 96 rounds;
paired comparisons use a common horizon; incomplete runs are flagged; the report is updated after 128 rounds.

Next actions (2026-12-09 03:20Z): 8 general runs train. The 16 remaining Phase A jobs wait on preempt (24-GPU cap,
L40S) and move to general if a general GPU frees first. Read-only export (export1) feeds the report pipeline in
reports/intermediate/build/. Data cutoff ≈11 Dec 06:00Z, then review and rewrite before 16:00Z.

Owner instruction (2026-12-10 ~19:55Z): the intermediate report is Markdown only. No PDF is created; this supersedes the PDF part of amendment 3. The stale 9 Dec report.pdf draft was removed from reports/intermediate/ (kept in git history).

Intermediate report delivered (2026-12-11 ≈07:05Z, ahead of the 16:00Z deadline): reports/intermediate/report.md, commit 77ce934, tag study03-intermediate-report-2026-12-11. Data cutoff 11 Dec 06:47Z (export6). Three runs from archived attempts (SOAP HRsep s1 r96, SOAP HR s1 r80, Adam HRsep s1 r80); below r96 also Muon HRsep s0/s1 (r47). Key results: Adam interference direction consistent on both seeds, size not resolved against the same-seed repeat (4.62 over r1–96); SOAP seeds disagree; Muon positive vs degraded math-only reference; held-out math not lower with puzzles at r96/r128; puzzles learned (47–52% held-out). Training continues to r128 for the final update (intermediate version preserved by tag).

Report refreshed in place (2026-12-11 ≈19:50Z, owner request: "rebuild in place … state the time and updates from right now"): reports/intermediate/report.md now uses export7 (cutoff 19:37Z), no archived substitutes (new attempts cover ≥ the archived rounds), Muon HRsep to r76/r79. New finding: the SOAP HRsep s1 restart (attempt 3) vs its archived attempt 1 differ by up to 26.9 points of puzzle training success (r81–96: 43.2 vs 70.1; math 33.9 vs 36.5); cause not yet checked; puzzle effects between mixed runs no longer judged against noise. First version preserved under tag study03-intermediate-report-2026-12-11 (tag not moved). No review round for the refresh beyond a numbers check.

Second refresh (2026-12-12 ≈10:05Z, after SOAP complete): report.md now uses export8 (cutoff 2026-12-12 09:57Z). Adam and SOAP complete at r128 (17/19 runs DONE); Muon HRsep at r106/r111 (ckpt r96). Changes: SOAP s1 interference +1.18 (r1–96) / +1.12 (r1–128), held-out math +5.0 at r128 (beyond noise); Adam s1 intervention +5.62 (r1–128); Muon intervention −8.16/−7.64 (r1–96); Muon collapse check rerun (Muon HRsep update ratio 0.98/0.94; truncation→later zero-share lead no longer present in Muon, −0.12 to +0.22). One subagent numbers check; its fixes applied (SOAP s1 held-out r96 +4.4 > 4.3 gap; held-out beyond-noise list split by table/non-table rounds).
