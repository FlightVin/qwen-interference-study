# CHECKLIST — study Dec-06-2026-03 (live plan)

## 0. Owner instructions
- [x] Mandate saved verbatim (`OWNER-INSTRUCTIONS.md`) — NON-NEGOTIABLE items: precision policy; no Modal spend;
      never replace weak seeds; held-out never drives decisions; Phase A report before B–D primary training.

## 1. Setup
- [x] Branch, study folder, launcher (`env.sh`, `ae-run`), harness init, `config.sh`, `ae setup`/`doctor`
- [x] Self-tests `ae-smoke`, `ae-smoke-dep`, `ae-smoke-gen` passed
- [x] Preemption recovery (job 11418650): requeued mid-phase; `once` ran once; `count` resumed from 60 on another node; final 240
- [x] Storage deletion: target absent on verified mount; recorded (DECISIONS); pdc-study read-only remainder deleted 12:51Z 7 Dec after owner confirmation (delete4)
- [x] Env build: venv + model and dataset pins
- [x] Register study in `research/README.md` on main (4eb3659)
- [x] Hourly review scheduler: test wake fired 2026-12-06T19:24Z (late: fires only when idle); hourly job dc8c5b57 at :13 (+jitter) confirmed by CronList; limitation in reviews/README.md

## 2. Implementation and verification
- [x] CPU tests 37/37 (job 11419110, commit d42a604)
- [x] GPU smoke (L40S, driver 610, decoding exact, templates OK, 8.8K tok/s)
- [x] Trainer GPU canaries (dev items, H+R, 3 rounds incl. checkpoint/resume) for all four rules pass (audit §3–4)
- [x] GPU resume fidelity: confounded by kernel nondeterminism across node types → L40S pin + separate math call (DECISIONS)
- [x] Precision audit file `audits/implementation-audit.md` (policy holds; 3 minor issues; fixes scheduled for B–D)
- [x] Same-seed replicate control boi-A-adam-H-s0-rep (queued after the 16 primary runs) — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [ ] Eight-round audit per arm: pairing, coverage, 32 steps
- [ ] Interrupted vs uninterrupted resume on GPU (real model, 2 rounds)

## 3. Phase A data (blocks Phase A training only)
- [x] Candidate universes + frozen roles (rebuilt once before screening; DECISIONS)
- [x] Puzzle level pilot on dev items; levels chosen (DECISIONS)
- [x] Math screen 12/12 complete; every bin of both splits filled from Omni-MATH alone
- [x] AIME expansion screen 4/4 complete
- [x] Puzzle screen wave 1 complete; every bin of both splits filled (wave 2 not needed)
- [x] Grader audit (audits/phaseA-grader-audit.md): 44 puzzle flags cleared (true failures); omni-1244 excluded (Math-Verify false positive); boundary tests k=5/6 in test_select
- [x] Seeded balanced selection v2 (job 11421790): all four splits 64 items, every bin at target, no moves; v1 archived
- [x] 128 baseline draws (math, puzzle) and phase baseline eval (panel + held-out) complete

## 4. Phase A optimizer calibration (training-only pilots, seeds 100/101)
- [x] KL measurement check: bf16 floor ~4e-4 (boi-A-klfloor); calibration amendment 2 (fp32 probe drift)
- [x] Canary of the fp32 probe code (2 rounds): drift and fp32 finite-change fields present, finite, nonzero
- [x] Calibration amendments 3 (reference exempt) and 4 (max-round gate on mean |Δ log p|); checkpoint storage guard (tests 40/40; GPU canary)
- [x] Frozen: Adam 2e-6, SGD 2.5e-3
- [x] Frozen: Muon 1.2e-5 (3.6e-5 unstable)
- [x] Frozen: SOAP 4e-6 (1.2e-5 unstable; 3.6e-5 collapsed). Limitation: SOAP drift ~7× below reference (report)
- [ ] Note for report: learning gate cannot fire at Phase A base rates (~4–6%); stability rests on drift and step gates

## 5. Phase A primary matrix (16 runs) and analysis; reviewed initial report
- [x] ACTIVE: all 16 Phase A primary runs: seed 0 (8) running on general; seed 1 (8) pending on general (moved from preempt 06:45Z) — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [x] adam-HR-s0 retry resumed correctly at r17 (19:45Z check) — RUNNING since 18:29Z (babel-m5-20) (r32 checkpoint NFS write error; resume from r16; attempt-1 logs kept in attempt1/; recovery job done)
- [x] Muon H s0 complete (held-out decline noted; descriptive)
- [x] Adam H s0, SOAP H+R s0, SGD H+R s0 complete; SOAP s0 −4.1 pts, SGD s0 −4.6 (63 rounds)
- [x] Storage: HRsep canary checkpoints removed (209 GB; 15:40Z). [x] reclaimed space confirmed (checkpoints 16:13–16:16Z: 318–332 GB free)
- [x] SOAP H s0 complete (learns 4.7→25.8%; held-out up; drift 7× below Muon H; descriptive)
- [x] Check Muon H+R s0 r48 evaluation completes (r49–r63 logged) (no round logged 11:33–12:40Z; grading reached 12:31Z)
- [ ] Report limitation: drift matched on H+R pilots; H-only drift is 3–4× higher per rule (Muon H 4.8e-3)
- [x] Replicate adam-H-s0-rep HELD 10:45Z so the adam-HR-s0 retry starts first; released 03:16Z 8 Dec (last in the queue)
- [x] Storage forecast (check5, 10:42Z): 165 GB free; completed runs remove their checkpoints; seed-1 peak fits; no deletion
- [x] Seed-1 Muon pair (muon-H-s1 running since 11:22Z): does the s0 reversal (H+R learns math faster than H) repeat? Check rel_motion/update rank. 16:45Z: so far yes (r1–20: H 7.5% vs H+R 11.0%) — closed 13 Dec 10:45Z: answered in report §1 item 3 (Muon +5.60 / +6.81, both seeds)
- [x] Phase A end re-estimated ~02:00Z 8 Dec (slower rounds); milestone update when the report is reviewed — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
## 5a. Owner amendment 1: separate optimizer states + independent clipping (third condition, +32 runs)
- [x] Amendment recorded verbatim (OWNER-INSTRUCTIONS.md, end); PROJECT.md updated (criteria, H5, condition, plan, reporting)
- [x] Implementation: Trainer(separate=True), cond HRsep; counterfactual shadows SS/SI/PS/PI on layers 0/13/27
- [x] CPU suite incl. tests/test_separate.py passes (boi-cpu-tests6: 78/78 at 3c10438)
- [x] Independent code review: no blocking defect; 11 findings fixed or dispositioned (audits/separate-state-review.md)
- [x] GPU canaries HRsep, all four rules passed (resume ok). MaxRSS GiB / checkpoint GB: SGD 80/27, Adam 124/40, Muon 87/~30, SOAP 320 (at limit, survived)/118
- [x] Host requests: SGD/Adam/Muon 180G, SOAP 360G; first checkpoint sized from the stores; storage guard
- [x] ACTIVE: Phase A 8 HRsep runs submitted 14:20–15:05Z; first (adam s0) started ~19:30Z (queued behind 6 shared runs; replicate held last) — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [ ] Phase A analysis and initial report cover all three conditions (contrasts, replay decomposition)
- [x] Analysis: zero-gradient-step share and group mix (all-wrong/mixed) per run and block; motion on zero-gradient steps (carry); test whether Muon H s0's signal starvation (zero-grad steps 33→75%) repeats in Muon H s1 — done 11 Dec (build/muon_collapse.py; report Table 10a): Muon update size on zero-grad steps 0.97–1.00 (Adam 0.86–0.89, SOAP 0.82–0.83); answers lengthen before the signal fades; repeats in s1 and both HRsep
## 6. Phases B–D: cap pilots (thinking), mining, calibration, matrices (24 runs per phase incl. HRsep); final report
- [x] Phase B cap frozen: 30,720 tokens (cap pilots on dev items; DECISIONS)
- [x] Phase B puzzle levels decided (DECISIONS 16:55Z: caesar L0–2, letter_jumble L1–3, word_sorting L3–4, spell_backward L0–1, historical)
- [ ] Phase B screening plan and wave size (after the RTX PRO throughput probe)
- [x] RTX PRO 6000 throughput probe: 1,197 tok/s vs ~800 on L40S (≈1.5×); 12.2 h to start on preempt (04:58Z 8 Dec)
- [x] Phase D cap = 30,720 (owner, 17:05Z; same as B). [x] D math pilot (done 20:45Z 8 Dec: success 65.4 %, truncated 7.8 %, 22/64 items 16/16, 13/64 0/16; D screen must mine harder items) —: report truncation/success at this cap (attempt 1 timed out 18:59Z with no output; batched rerun boi-D-pilot-cappilot-math2 job 11432684 submitted 19:28Z; was running on preempt; one 64-item batch, ~9.7 h in at 16:45Z, limit ~19:05Z; on TIMEOUT resubmit resumable with --batch-items 8)
- [ ] Lesson for Phase B screens/pilots: use small --batch-items so progress survives time limits and preemption
- [ ] Before Phase B code freeze: full-tensor vLLM sync assert at r1; SOAP fp64 eigh fallback; load_ckpt falls back to ckpt.old and refuses to truncate logs without a checkpoint; clean stale ckpt.tmp*
## 7. Close-out: reconcile 64 trajectories with ledger; clean-checkout reproduction; stop reviews
- [ ] Standing (owner, 18:55Z): every review/update reports puzzle success (H+R training by block; held-out H vs H+R) next to math
- [x] SOAP HRsep s0/s1 HELD 21:50Z (free 201 GB); release when free ≥ ~250 GB — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [x] Final weights question superseded by owner amendment 2 (no final weights kept)
- [ ] Exclude babel-m5-32 from GPU recipes (CUDA init failure 23:38Z; also excluded in cpu-tests)

## Owner amendment 2 — 128 rounds (2026-12-07 ~23:55Z)
- [x] Recorded verbatim (OWNER-INSTRUCTIONS) and implemented (commit 20c3cbb; DECISIONS 2026-12-08 00:20Z)
- [x] Code: 16-pass schedule (rounds 1–64 unchanged, test_schedule.py), eval every 16 rounds to 128, panel r64 + r128, no final weights; recipes 46 h
- [x] Archived 10 completed 64-round runs (cluster superseded-64r; local results/superseded-64r); final_bf16 deleted (33 GB)
- [x] CPU suite boi-cpu-tests7 on the new code: 79 passed
- [x] Extensions resumed from r48: Muon H s1, SGD H+R s1, SOAP H s1 (cancelled 23:46Z before r64 completion)
- [x] Cancel + resume after next checkpoint (handoff script): DONE Adam H+R s0, Muon H+R s1 (r48, 00:10Z), Adam HRsep s1 (r16, 01:08Z), Adam HRsep s0 (r48, 01:29Z), SOAP H+R s1 (r48, 03:15Z) — all done
- [x] Release the held fresh restarts: 15 released 03:16Z after SOAP H+R s1 started (replicate last); SOAP HRsep s0/s1 remain held for storage (separate item)
- [ ] Update PROJECT completion criteria, resource forecast (Phase A and B at 128 rounds; C and D cancelled), analysis/report plans
- [x] Phase B forecast drafted 02:50Z 13 Dec: artifacts/inv/phaseB-forecast-2026-12-13.md (≈4,600–8,200 L40S GPU-h without SGD; mixed run 9–18 d; ≈1 TB checkpoints vs 500 GB)
- [ ] Owner answers on Phase B: budget/wall-clock, SGD in B, storage (more space / node-local / staggered) — no Phase B submission before
- [ ] Analysis: resume-continuity check for extended runs (r49–64 vs discarded attempt-1 rounds; no step change at r49)

## Babel NFS incident (8 Dec)
- [x] Diagnose: NFS (nas5) faults on compute nodes ≈16:57–17:50Z; 6 FAILED, 1 NODE_FAIL, 3 I/O-hung (cancelled 18:30Z); 29 GB free
- [x] Correct the record: login nodes have no /data (the "lost mount" inference was wrong)
- [x] Delete 7 partial uncommitted checkpoint folders (boi-storage-incident-clean 11445277): done 20:31Z, free 56 → 125 GB
- [x] Verify 7 committed checkpoints (boi-ckpt-verify 11445278: CRC-32 + logged w_norm): all pass (DECISIONS 23:30Z)
- [x] adam-HR-s0 r64 and adam-HRsep-s0 r48 verified (21:40Z); adam-HRsep-s0 released, adam-HR-s0 resubmitted (resume r65)
- [x] soap-HR-s1 r48 and muon-HR-s1 r64 verified (22:40Z); resubmitted (resume r49 / r65)
- [x] soap-H-s1 r80 and sgd-HR-s1 r80 verified (23:26Z); resubmitted (resume r81). All 7 checkpoints passed.
- [x] Resubmitted from scratch: adam-H-s0, adam-H-s1, sgd-H-s1, adam-HRsep-s1
- [x] Phase A schedule and storage forecast after the incident; tell the owner (restarts cost) — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [x] Code fix: the storage guard never deletes a committed checkpoint first ("replace" → "skip"; 8561288, unit test passes)
- [x] 6 pending resumes resubmitted on 8561288 (00:50Z 9 Dec); 9 fresh starts held so resumes run first (DECISIONS 00:55Z)
- [ ] Exploratory starvation metric (post hoc, labelled as such): per run and 16-round block, fraction of zero-math-gradient steps and update norm on those steps vs signal steps (muon-H-s1: 43%, equal norms 0.076 vs 0.078); compare optimizers at matched rounds
- [x] Release held fresh starts (resubmit --replace on current code, then let them run) as runs finish and free disk ≥ ≈110 GB per start — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [x] Watch running jobs on the old guard (soap-H-s0 next "replace" at r80; soap-HR-s0 at r64); a failed write → cancel at next checkpoint, resume on fixed code — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)

## Owner amendment 3 — intermediate Phase A report (due 11 Dec 16:00Z = 11:00 ET)
- [x] Amendment recorded verbatim (OWNER-INSTRUCTIONS; 3960d7c)
- [x] 16 queued Phase A jobs (5 resumes, 10 fresh primaries, replicate) moved to preempt, L40S kept (DECISIONS 02:05Z)
- [x] Hedge (04:40Z: preempt backfill ETA was 11 Dec 00Z; 8 fresh starts queued on general behind the running jobs, jobs 11449275–11449290, start automatically): when a general GPU frees and a preempt job is still pending, move that job to general (it has not started); fresh starts first (most rounds to r96)
- [x] Wave 2 (06:40Z order: soap-HR-s1, muon-HR-s1, adam-HR-s0, sgd-HR-s1, soap-H-s1; slots ≈ 10 Dec 06:30–18:30Z): as general runs reach r128, move the 5 resumes + adam-HRsep-s1, sgd-HRsep-s1, rep from preempt to general if preempt has not started them (resumes first; they need 2.5–9 h to r96) — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [x] Checkpoint guard: first write sized from live state for all optimizers (df74617); 16 pending jobs resubmitted on it (05:50Z)
- [x] Muon r64 evals: muon-H-s0 2 h 11 m, muon-HR-s0 2 h 56 m (06:40Z) — long generations, not hangs (muon-H-s0 since 02:36Z, muon-HR-s0 since 03:25Z): confirm r64 line by 06:30Z, else inspect processes before any action
- [x] Reviews are session-bound: 07:40–11:40Z missed (session blocked 6 h), logged in reviews 13:05Z; 01:40Z 10 Dec interrupted by a GitHub/Babel connectivity failure, logged 02:45Z — closed 13 Dec 10:45Z: logged
- [x] sgd-H-s0 zero math success r101–103: held-out math truncation 75% at r96 (export2) → length blow-up, consistent with learning collapse; run descoped at r111
- [x] Owner 14:35Z/14:50Z: priority Adam > SOAP > Muon; SGD descoped (5 jobs cancelled, data kept); nice order set (DECISIONS 14:55Z)
- [x] Report: SGD section reframed as descoped/exploratory (sgd-HR-s0 r128, sgd-H-s0 r111, sgd-HR-s1 r80) — closed 13 Dec 10:45Z: report Appendix C (SGD, exploratory)
- [x] Descoped SGD checkpoints sgd-HR-s1 r80 (20.6 GB) and sgd-H-s0 r96 (13.8 GB): owner approved ≈22:44Z; deleted by storage-delete5 (22:46Z); verify free space at 23:40Z review
- [x] Every in-scope Phase A trajectory ≥ r96 by the data cutoff (target 11 Dec ≈06:00Z); track per run in each review — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [x] 22:40Z: adam-HRsep-s1 r80 write watched (check21/22) → FAILED 23:15Z (iostream); archive6 verified; resumed from r64 as job 11469076
- [x] Report: Adam s1 separate-state at r80 from archive (validity substitute "A-adam-HRsep-s1": "../export_archive/A-adam-HRsep-s1-attempt-r80"), flagged — closed 13 Dec 10:45Z: moot: run complete at r128; validity.json has no substitutes
- [x] Stagger adam-HRsep-s1 resumed r80 write (committed 07:14Z)
- [x] soap-HRsep-s1 r32 write FAILED 23:24Z; cancelled 23:40Z; archive7 verified (attempt2-r32); fresh restart job 11469259 running 23:50Z
- [x] try_save_ckpt (failed write → skip, keep committed ckpt) tested (cpu-tests9 91/91) and deployed 00:23Z to adam-HRsep-s1, soap-HRsep-s1, muon-HRsep-s1, muon-HRsep-s0 (sha 79820a5)
- [x] Moved jobs started: soap-HRsep-s1 r1 (00:29Z), muon-HRsep-s1 r17 (00:53Z), muon-HRsep-s0 r17 (00:54Z), adam-HRsep-s1 r65 (01:26Z, job 11469624)
- [x] muon-HR-s1 r112 write committed 01:41Z (2422 s)
- [x] soap-HR-s1 r64 write failed 03:11Z (old code); archive9 verified (attempt2-r64); resumed r48 on new code (job 11471373) — "start round 49" confirmed 04:43Z
- [x] Reviews 02:40Z and 03:40Z missed (session idle 01:50–04:35Z); logged in reviews 2026-12-11 — closed 13 Dec 10:45Z: logged
- [ ] If a second library-load failure: copy venv to node-local disk at job start
- [x] Free space: 116 GB SOAP partial still unreclaimed at 00:42Z (100 GB free) — recheck ≈03Z — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [x] Report limitation: nas5 write failures and archived attempts — in delivered report §3/§8
- [x] try_save_ckpt validated live: muon-HRsep-s0 r48 write failed 07:35Z, caught, run continued on r16
- [x] muon-HR-s1 DONE 07:41Z (harvested)
- [x] Final update: soap-HRsep-s1 first checkpoint (r48, 126 GB); muon-HRsep-s0 next ckpt r64 — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [x] muon-HRsep-s0 r32 write failed again 23:57Z (alone); archive8 verified
- [x] muon-HRsep-s0 r32 training round very low (math 1.6%, pz 3.1%) — watch r33–36 — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [x] SOAP-HRsep checkpoints: soap-HRsep-s0 r64 written ✓ (21:32Z, free 181 GB); soap-HRsep-s1 r48 SKIPPED (22:36Z, 55 GB free; needs 166 GB) — runs without checkpoint until disk frees (≈ 09Z 10 Dec) — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [x] adam-HR-s1 DONE r128 (19:39Z harvest): held-out math 10.35 / puzzle 51.76, panel 23.93 / 26.61; math truncation 21%
- [x] soap-HR-s0 DONE r128 (19:50Z harvest): held-out math 15.43 / puzzle 46.88, panel 23.14 / 27.02; math truncation 21%
- [x] adam-HRsep-s0 DONE r128 (21:42Z harvest): held-out math 9.08 / puzzle 43.36, panel 16.7 / 24.9; math truncation 24%. adam-H-s0-rep started
- [ ] Report: show truncation next to every pass@1 (adam-HR-s1 math truncation 0.5% → 21% over training; fixed cap affects optimizers unequally)
- [x] Verify adam-HR-s0 resumed from r64 (started 19:38Z; "start round 65" at 20:01Z)
- [x] Harvest cap 20 MB (owner; harness a0fc058)
- [x] export1 harvested ✓ (03:09Z); export2 ✓ 13:08Z; export3 ✓ 20:28Z (job 11454803; validity.json updated: adam-HR-s0, adam-H-s1 now training); refresh ≈ every 12 h; final export at cutoff — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [x] Analysis + figure scripts in reports/intermediate/build/ (13a3c6f, 11 tests pass; verified 13:00Z) (from artifacts/results only): primary endpoint at common
      horizons (1–64 pre-registered; 1–96 common), three contrasts (interference, intervention, residual) per optimizer
      and seed, raw + smoothed curves, stalls/reach, held-out by 16 rounds, puzzles, cost (tokens, GPU-h), mechanism
      diagnostics (cosines, clipping, sqrt test, zero-gradient steps), incomplete runs flagged
- [x] PDF toolchain: pypandoc-binary (pandoc 3.9) in ~/.venvs/qis-analysis + xelatex; test build passes
- [x] First full draft ✓ (20:46Z, export3) → round-1 reviews done (claims 12 WRONG; comprehension; editor), records in reports/intermediate/review-round1/
- [x] Rewrite → draft 2 ✓ (20:56Z, 21 pp): build adds 16-round block means, held-out item intervals, matched-round table, per-seed values at seed-mean R, MIN_R=16; figures fixed (SGD dropped from cross-optimizer figures)
- [x] Second reading of draft 2 ✓ (claims: 5 WRONG, 4 OVERCLAIM; cold read: paired held-out, primary window, length) → draft 3 ✓ (21:04Z, 20 pp; records in reports/intermediate/review-round2/)
- [x] At final cutoff (export6 at muon-HR-s1 DONE or 06:45Z, decided 05:40Z) — done 06:47Z: final export → validity.json → rebuild → recompute every headline number in report.md against build tables → quick claims check → deliver by 16:00Z, tag/preserve commit, milestone update
      → substantial rewrite → second reading → recompute headlines → check the Markdown renders (images, tables); review notes kept separate
- [x] Deliver reports/intermediate/report.md (Markdown only) — delivered 11 Dec ≈07:05Z, commit 77ce934, tag study03-intermediate-report-2026-12-11; milestone update sent
- [x] After all runs reach 128: update the report with complete results (intermediate version preserved) — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [x] 22:40Z review: storage-check12 (51 GB free; ckpts 452 GB); adam-H-s1 r48 + adam-H-s0-rep r16 + soap-HRsep-s1 r48 checkpoints skipped; replicate r1 matches
- [x] 23:40Z review: storage 83 GB free after SGD deletion (check13); Adam checkpoints fit again; replicate vs original r17–31 gap 3.5 pts (noise yardstick for the report)
- [x] Report: compare one-seed H-vs-HR gaps against the same-seed replicate spread (adam-H-s0-rep), not only the round bootstrap — replicate gap +1.2 (r1–16), +3.9 (r17–32), +5.5 (r33–42); blocks.md now has a noise-reference table (make_all.replicate_gap, tested on export4); report text still to use it at the cutoff rewrite — closed 13 Dec 10:45Z: report §2 noise rule (repeat gaps 3.98/4.62/4.85; block 7.7)
- [x] 00:20Z 10 Dec: adam-HR-s0 r80 checkpoint write failed (NFS I/O, not full); r64 intact; partial deleted (clean2); resubmitted job 11456251 nice 200 from r64
- [x] export4 harvested (00:41Z); validity.json → export4, adam-HR-s0 = 64; scratch rebuild OK (11 tests pass)
- [x] adam-HR-s0 resume printed 'start round 65' (01:22Z) ✓
- [x] 00:40Z (10 Dec) review: soap-H-s1 resumed r81 ✓; export4 ✓; replicate gap ≈ Adam s0 H–HR gap → noise yardstick
- [x] export5 submitted 12:45Z (job 11462670)
- [x] export5 pulled; scratch rebuild with validity {sgd-HR-s1: 80}; 11 tests pass; replicate +4.62 at R=96 ≥ every single-seed HR−H effect
- [x] muon-HR-s0 DONE r128 (00:58Z); harvested; held-out math 3.81 / puzzles 15.04; adam-HR-s0 started on n5-24
- [x] 02:40Z (10 Dec) review: 87 GB free (check15), no orphans; replicate gap r33–48 +6.7, r49–63 +3.1
- [x] 03:40Z review: adam-H-s0 r96 ✓ (ckpt r96), soap-H-s1 r96 ✓ (ckpt r80 kept); soap-HRsep-s1 long r64 eval, GPU 100% (not hung); replicate gap r49–64 +4.1
- [x] 04:40Z review: soap-HRsep-s1 r64 eval 8,275 s, training again; adam-HRsep-s1 ckpt r48; replicate offset steady ≈ +4 (persistent divergence)
- [x] Report: describe the replicate as a persistent offset (≈ +4 from r17 on), not per-block noise; state n = 2 per cell limits — closed 13 Dec 10:45Z: report §2 noise reference (repeat above original)
- [x] 05:40Z review: r80 checkpoints adam-HR-s0 ✓ adam-H-s1 ✓, rep skipped (concurrent-write race, guard worked); Adam r65–80 gaps 6.0 / 7.9 vs replicate +4.2
- [x] 06:40Z review: soap-HRsep-s0 r96 ✓ (ckpt r64 kept); SOAP s0 r81–96 math-only 37.0 / shared 29.0 [76.0] / separate 36.2 [72.4]; Adam replicate partial r81–96 offset ≈ +7
- [x] Report (trigger met 07:40Z: replicate r81–96 +7.6 vs Adam gaps 2.9–3.9): present Adam as "direction consistent on both seeds; size not resolved against replicate spread ≈ 4–8" — closed 13 Dec 10:45Z: report §1 item 1 (direction same on both seeds; size not resolved)
- [x] soap-H-s1 DONE r128 (07:30Z); harvested; held-out math 6.15 / puzzles 2.34; soap-HR-s1 started on o9-32 (confirm r49)
- [x] 07:40Z review: rep r96 ckpt ✓; soap-HR-s1 loading r48 (confirm r49); adam-H-s0 r128 eval
- [x] soap-HR-s1 "start round 49" confirmed 08:06Z
- [x] adam-H-s0 DONE r128 (09:34Z); harvested; held-out math 7.32 / puzzles 3.22
- [x] muon-HR-s1 started t5-24 ≈ 09:37Z
- [x] muon-HR-s1 "start round 65" confirmed 09:52Z
- [x] 08:40Z review: adam-H-s1 r96 ckpt ✓ (147 GB free); soap-HRsep-s1 r80 (no ckpt, needs 166); Adam r81–96 gaps 2.9/4.5 vs replicate +7.6
- [x] 09:40Z review: adam-HR-s0 r96 ckpt ✓; adam-HRsep-s1 long r64 eval (GPU 100%, busy); Adam r81–96 gaps 2.3/4.5; replicate r97–112 +6.9
- [ ] Report (exploratory): Adam separate-state mixed across seeds (s0 ≈ −10 in r97–112; s1 ≈ +1 in r49–64); SOAP separate-state tracks math-only; recheck adam-HRsep-s1 r65–96
- [x] 10:40Z review: adam-HRsep-s1 r64 ckpt ✓ at 168 GB free; SOAP HRsep checkpoints now fit (166) → expect free ≈ 42 GB after soap-HRsep-s1 first write (accepted)
- [x] adam-H-s0-rep DONE r128 (11:40Z); harvested; held-out math 11.62 vs original 7.32 (same-seed +4.3 → held-out noise yardstick); muon-HRsep-s0 started q9-20
- [x] 11:40Z review: soap-HRsep-s0 r112 ckpt ✓ (first since r64); concurrent-write risk 12–14Z recorded (soap-HRsep-s1 first write + soap-HR-s1 r64 + adam-H-s1 r112), no intervention
- [ ] Report: SOAP s0 shared-state gap peaks 8 (r81–96) and closes to ≈1 by r113–128 → "delay, not lower ceiling" (one seed); compare held-out r128 soap-H-s0 vs soap-HR-s0
- [ ] Report: held-out math at r128 favours shared-state on SOAP s0 (15.4 vs 8.4) despite slower training math; noisy between evals → use build held-out trajectories + CIs, not point values; state generalization direction separately
- [x] Report: use same-seed held-out gap (+4.3 math, +6.5 panel at r128) as the held-out noise reference; truncation also drifts between same-seed runs (4.6% vs 21.6%) — closed 13 Dec 10:45Z: report noise table (held-out math 4.30, panel 6.4)
- [x] 12:40Z review: adam-H-s1 r112 ckpt ✓ (188 GB free); muon-HRsep-s0 fresh r1 started 11:41Z; Adam r97–112 gaps 3.7/3.6 vs replicate +6.9
- [x] INCIDENT 13:34Z soap-HRsep-s1 first ckpt write failed (iostream; concurrent with muon-HRsep-s0 r16 write); job cancelled 13:43Z (hung)
- [x] archive2 verified (r1–96, cmp) and partial ckpt.tmp deleted; restart 11463299 released ≈ 14:00Z
- [x] soap-HRsep-s1 restart "start round 1" 14:21Z (p9-16)
- [x] muon-HRsep-s0 FAILED 14:01Z (NFS EINTR on log append); resubmitted 11463714 from r16
- [x] Free space 124 GB at 14:41Z (check16): lazy NFS reclaim; no .nfs files
- [x] Confirm muon-HRsep-s0 "start round 17" (16:59Z)
- [x] Build supports validity.json "substitute" (tested on simulated restart); export6 recipe exports phaseA/archive too
- [x] At cutoff: submit export6; pull export + export_archive; validity.json substitute {"A-soap-HRsep-s1": "../export_archive/A-soap-HRsep-s1-attempt1"}; flag crash + restart in report — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [x] Report: state that no single-seed HR−H effect at R=96 exceeds the same-seed replicate gap (+4.62) — closed 13 Dec 10:45Z: superseded by the final noise rule (Adam s1 now 'a little larger than the noise')
- [x] 14:40Z review: soap-HR-s1 r64 ckpt skipped (41 GB, before reclaim); Adam s1 gap closed by r113–128 (29.3 vs 29.7)
- [x] Report: shared-state gap closes late on 2 of 3 complete pairs (SOAP s0 −1.1, Adam s1 −0.9 at r113–128) but NOT on Adam s0 (−6.7 at r113–127, inside replicate spread) → "inconsistent late closing; not resolved at n = 2" (checked 17:40Z) — closed 13 Dec 10:45Z: report §4 (gap does not close in the same way on both seeds)
- [x] adam-HR-s0 DONE + harvested 19:46Z: held-out math 16.0 vs H 7.3 (rep 11.6); puzzles 52.0 vs 3.2
- [x] 15:40Z review: adam-HRsep-s1 r80 write stuck > 70 min (check17: sizes final, mtimes advancing → NFS resend loop)
- [x] 16:40Z: adam-HRsep-s1 r80 write hung 2 h 10 min → cancelled 16:41Z (node v9-28 draining, Kill task failed); resubmitted job 11465313 nice 0 (resume r64); clean3 SKIPPED (same-name pending job) → clean4 by job id
- [x] clean4 deleted ckpt.tmp2483574 (16:49Z; committed r64 intact)
- [x] adam-HRsep-s1 "start round 65" (17:25Z)
- [x] adam-HRsep-s1 restart: watch its r80 write (> 3 h hang → report at last complete round, flagged) — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [x] muon-HRsep-s1 r16 write completed after 3126 s (slow, not hung)
- [x] Escalated nas5 NFS instability to owner (16:55Z; second I/O hang)

- [x] adam-H-s1 DONE r128 + harvested (held-out math 10.16 vs HR 10.35; puzzles 4.4 vs 51.8)
- [x] soap-HRsep-s0 DONE r128 + harvested (held-out math H 8.4 / HR 15.4 / HRsep 12.4; puzzles 2.5 / 46.9 / 45.4)
- [ ] Report: at r128, held-out math of puzzle-mixed runs ≥ math-only on SOAP s0 and Adam s1 (within held-out noise); puzzle gain large — use as generalization evidence with CIs
- [x] 19–21Z: four checkpoint writes may overlap (muon-HRsep-s0 r32, muon-HR-s1 r96, soap-HR-s1 r80, adam-HRsep-s1 r80) — check each completes; failure → resume at once — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [x] muon-HR-s1 reached r96 (19:36Z) — in scope for the intermediate report
- [x] soap-HR-s1 r80 write FAILED 20:11Z (iostream) → archive3 verified r1–80 → partial ckpt deleted → resubmitted job 11467478 from r48 (nice 0)
- [x] soap-HR-s1 "start round 49" (21:01Z)
- [x] At cutoff: validity.json substitute also {"A-soap-HR-s1": "../export_archive/A-soap-HR-s1-attempt-r80"}; export6 must export phaseA/archive (check it picks up both archive folders); SOAP s1 pair at common horizon r80, flagged — closed 13 Dec 10:45Z: moot: all runs complete; no substitutes
- [ ] Final r128 update: archived soap-HR-s1 r49–80 vs resumed r49–80 = same-state replicate reference
- [x] Owner instruction 10 Dec ~19:55Z: Markdown report only, no PDF — recorded (OWNER-INSTRUCTIONS, STATE, DECISIONS); stale report.pdf removed
- [x] Report rewrite: remove pandoc-only syntax (e.g. `{width=62%}` after images, LaTeX-only constructs) so report.md renders as plain Markdown; drop the PDF build command from the report — closed 13 Dec 10:45Z: report.md has no pandoc syntax or PDF command
- [x] muon-HRsep-s0 r32 write FAILED 20:19Z → archive4 verified r1–32 → partial ckpt deleted → resubmitted from r16 (nice 800)
- [x] muon-HRsep-s0 "start round 17" (20:56Z, second resume)
- [x] At cutoff: muon-HRsep-s0 — use the longer of resumed committed rounds vs archive A-muon-HRsep-s0-attempt-r32 (substitute if archive longer) — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [x] muon-HRsep-s1 cancelled 20:41Z before its r32 write (stagger vs soap-HRsep-s1 126 GB write); archive5 verified r1–31; resubmitted job 11467804 nice 800, StartTime 21:43Z → moved to 00:00Z (21:42Z) to stagger after tonight's four large writes
- [x] Confirm "start round 17" for muon-HRsep-s1 after 00:00Z — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [x] Watch soap-HRsep-s1 r32 write (126 GB, since 20:25Z) and adam-HRsep-s1 r80 write (≈21:50Z); on adam failure → archive r1–80, report at r80, resume r64 — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [x] r48 writes: both FAILED and caught (soap-HRsep-s1 09:00Z, no ckpt; muon-HRsep-s1 09:19Z, on r16); runs continue
- [x] Crash exposure until r128: soap-HRsep-s1 now r64 (resolved 12:19Z), muon-HRsep-s0/s1 (r16). If r64 writes fail again (2–3, no success) → raise node-local checkpoints with owner — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [x] Final r128 update: forecast adam-HRsep-s1 ≈18–20Z 11 Dec; SOAP pair ≈01–04Z, Muon HRsep ≈04–08Z 12 Dec — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [ ] Final update: soap-HR-s1 r49–64 run twice from the same r48 checkpoint (archived attempt vs resumed) → second same-state noise reference (label as re-run segment)
- [x] soap-HR-s1 r64 write COMMITTED 10:47Z (952 s, ≈65 MB/s; nas5 recovered)
- [x] adam-HRsep-s1 r96 COMMITTED 11:42Z (253 s); soap-HRsep-s1 r64 COMMITTED 12:19Z (1673 s; first ckpt of attempt 3)
- [x] muon-HRsep-s0 r80 write (≈21Z); still on r16 — closed 13 Dec 03:45Z: Phase A complete (all 19 runs r128, export9, report refreshed)
- [x] muon-HRsep-s0 r64 eval finished 15:44Z (15284 s, not hung); r64 ckpt SKIPPED (free 62 GB) → still on r16; next try r80 (≈21Z)
- [x] muon-HRsep-s1 r64 COMMITTED 14:45Z (253 s)
- [x] SOAP r80: soap-HRsep-s1 COMMITTED 15:57Z; soap-HR-s1 FAILED 15:44Z (space race with the concurrent 126 GB write; caught; on r64)
- [ ] Before Phase B code freeze: checkpoint guard must reserve in-flight bytes of other runs' writes (shared reservation file); full volume also risks log-append crashes
- [x] Report refreshed in place to cutoff 19:37Z (export7), owner request 19:35Z; commit 81924d2
- [x] SOAP HRsep s1 attempt 1 vs 3: identical run_start config and schedule.json; round 1 identical; code differs only in checkpoint save (df74617→79820a5) → the 26.9-pt puzzle gap is GPU nondeterminism (19:55Z)
- [x] r96/r80 writes 11 Dec: soap-HR-s1 r96 (20:59Z), muon-HRsep-s1 r80 (20:48Z), soap-HRsep-s1 r96 (19:52Z) all COMMITTED
- [x] Missed hourly review 20:40Z (owner interrupted the tool call; owner questions handled instead) — logged — closed 13 Dec 10:45Z: logged
- [x] adam-HRsep-s1 DONE 22:06Z (harvested); Adam Phase A complete
- [x] muon-HRsep-s0 r80 eval (127 min) + ckpt r80 written 23:00Z (140 s, free 262 GB)
- [x] soap-HRsep-s1 r112 ckpt written 23:42Z (687 s, free 262 GB)
- [x] muon-HRsep-s0 wall-time forecast: 43 rounds + 3 evals ≈ 19–25 h vs 21.8 h left (00:38Z 12 Dec); reassess after r96 eval; if short, resume from last full checkpoint; 01:40Z: 40 rounds + 3 evals vs 20.8 h left, rounds now 19–23 min; 04:40Z: s1 margin ≈ 2 h; s0 ≈ 18 h needed vs 17.8 h → at s0 r112 ckpt (≈ 12–13Z) recompute; if short, cancel right after the write and resubmit (resume from full r112 ckpt); 06:40Z: s0 ckpt r96 written, ≈ 15–16 h needed vs 15.8 h; 10:40Z: end ≈ 22:00–22:40Z vs limit ≈ 22:28Z → resubmit just after r112 write (≈ 14:15Z) if end forecast > 21:45Z; 11:40Z: s0 r111 at 11:28Z, r112 write ≈ 13:35–14:15Z, end ≈ 21:05–22:55Z → decision unchanged; 12:40Z: s0 r112 evaluation since 11:48Z, decision at its write (≈ 13:35–14:20Z); 13:40Z: evaluation 1.8 h so far, GPU 100% (not hung); wait bwq1azal5 armed for the write; 14:05Z: r112 written 14:02Z (eval 2.2 h), end ≈ 21:40–22:50Z → cancelled 11469536, resubmitted 11487156
- [x] soap-HR-s1 r112 eval (95 min) + ckpt written 02:34Z
- [x] soap-HRsep-s1 DONE ≈ 05:00Z, harvested (held-out math 8.9%, puzzles 28.3%)
- [x] soap-HR-s1 DONE 09:53Z (final eval 3.3 h), harvested; SOAP complete
- [x] export8 → rsync → report rebuild (SOAP complete; Muon sep r106/r111); numbers check by subagent, fixes applied
- [x] muon-HRsep-s1 r112 checkpoint written 10:47Z (eval 1.8 h, 449 GB free); end forecast ≈ 17:30–18:40Z vs limit 22:27Z
- [x] 11:40Z (12 Dec) hourly review
- [x] 12:40Z (12 Dec) hourly review
- [x] 13:40Z (12 Dec) hourly review
- [x] muon-HRsep-s0 job 11487156: started 14:06Z babel-n9-28; "start round 113" (fp32, separate=True); r113 14:30Z (18.5 min); end ≈ 21:50–23:00Z
- [x] 14:40Z (12 Dec) hourly review
- [x] muon-HRsep-s1 DONE 19:01Z (final eval 3.7 h); harvested; held-out r128 math 0.7 / puzzles 14.9
- [x] muon-HRsep-s0 DONE 00:40Z 13 Dec (final eval 5.4 h; truncation 99%); harvested; export9 submitted (11491879)
- [x] export9 DONE → rsync, rebuild (11/11 tests), report final Phase A refresh (f8ed939)
- [x] Subagent numbers check of the final refresh: 0 wrong numbers, 0 wrong labels; 8 wording/stale points fixed
- [x] 15:40Z (12 Dec) hourly review
- [x] 16:40Z (12 Dec) hourly review
- [x] 17:40Z (12 Dec) hourly review (s1 final evaluation 2.3 h, GPU 100%)
- [x] 18:40Z (12 Dec) hourly review (s1 final evaluation 3.3 h, within the panel-round reference 2.5–3.8 h)
- [x] 19:40Z (12 Dec) hourly review (s0 final evaluation since ≈ 19:15Z)
- [x] 20:40Z (12 Dec) hourly review (s0 final evaluation 1.4 h; export9 recipe ready)
- [x] 21:40Z (12 Dec) hourly review (s0 final evaluation 2.4 h)
- [x] 22:40Z (12 Dec) hourly review (s0 final evaluation 3.4 h)
- [x] 23:40Z (12 Dec) hourly review (s0 final evaluation 4.4 h; own reference 3.8–6.9 h → end by ≈ 02:10Z; stall check at ≈ 03:00Z)
- [x] 00:40Z (13 Dec) hourly review (s0 final evaluation 5.4 h; GPU busy)
- [x] Owner 00:47Z 13 Dec: Phases C and D cancelled (PROJECT A4, DECISIONS, OWNER-INSTRUCTIONS)
- [x] 01:40Z (13 Dec) hourly review (no jobs; Phase A complete; report refreshed)
- [x] Hourly review 02:40Z (13 Dec): no jobs; Phase B forecast drafted
- [x] Hourly review 03:40Z (13 Dec): Babel login resets SSH (cluster-side); last good check 02:42Z = 0 jobs; 25 stale Phase A items closed
- [x] Re-run `ae status` when Babel answers again (outage ≈03:38–04:42Z 13 Dec): 04:55Z 0 jobs, all Phase A COMPLETED + harvested
- [x] Hourly review 04:40Z (13 Dec): Babel still resets SSH (≈1 h); stuck SSH master closed; watcher alive
- [x] Hourly review 05:40Z (13 Dec): 0 jobs; Phase A complete; waiting for owner on Phase B
- [x] Hourly review 06:40Z (13 Dec): Babel slow again (status/squeue unanswered); last good 05:46Z = 0 jobs; stale status process stopped
- [x] Hourly review 07:40Z (13 Dec): 0 jobs; stuck SSH master was the cause of slow status (reset; RESTART step 7 added)
- [x] Hourly review 08:40Z (13 Dec): 0 jobs; no change; waiting for owner on Phase B
- [x] Hourly review 09:40Z (13 Dec): 0 jobs; no change; waiting for owner on Phase B

- [x] Hourly review 10:40Z (13 Dec): 0 jobs; 14 open items found done in the final report or moot, closed with references
- [x] Hourly review 11:40Z (13 Dec): 0 jobs; no change; waiting for owner on Phase B
- [x] Hourly review 12:40Z (13 Dec): 0 jobs; no change; waiting for owner on Phase B
- [x] Hourly review 13:40Z (13 Dec): 0 jobs; no change; waiting for owner on Phase B
- [x] Hourly review 14:40Z (13 Dec): 0 jobs; no change; waiting for owner on Phase B
