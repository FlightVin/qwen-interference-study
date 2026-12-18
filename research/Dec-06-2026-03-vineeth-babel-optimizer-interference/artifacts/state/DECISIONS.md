# DECISIONS — dated decisions with their reasons

## 2026-12-06 — storage deletion target is absent; nothing deleted
The mandate authorises one deletion of `/data/user_data/arnav/deep_rl_project/data`. Job `boi-storage-inspect`
(11418627, node babel-n5-24, as `vineethb`) found that `/data/user_data/arnav` does not exist on the verified
autofs mount `/data/user_data` (`/etc/auto.usrdata_lookup`). `getent passwd arnav` returns no account. The closest
account is `arnavgoe`; that is a different path, so it is out of scope and untouched. Recorded as "already absent on
the verified mount". No deletion was run; the deletion will not be retried or widened.
Follow-up (job `boi-storage-inspect2`, 11418692): the phase-2 data tree that older records place at
`/data/user_data/vineethb/arnav/deep_rl_project` is also absent on the verified NFS mount
(`nas5:/srv/nfs/data/user_data/vineethb`, 500 GB, 183 GB used before this study). Its small dataset files survive
on the laptop (`../babel-export/data/final/`, SHA-256 matching study 01 records); the ids and roles this study needs
are copied to `data/historical/historical.json`. **Storage operation status: complete — target already absent;
0 bytes reclaimed.**

## 2026-12-06 — harness and compute choices
- Use the Slurm harness only; spend no Modal credits (mandate §1, §3).
- `AE_BRANCH=babel-optimizer-interference`; the study registers on `main` through `research/README.md` only.
- Pools: measured choice per experiment; both `general/normal` (8 GPU) and `preempt/preempt_qos` (24 GPU).

## 2026-12-06 — optimizer settings and LR calibration protocol (fixed before any pilot)
Fixed settings (all weight decay 0, fp32 state, global clip 1.0 before the rule, constant LR):
- SGD: momentum 0.9, dampening 0, Nesterov off (PyTorch semantics).
- Adam: AdamW betas (0.9, 0.999), eps 1e-8; reference LR 2e-6 (kept if stable).
- SOAP: reference implementation (Vyas et al.), betas (0.9, 0.999) to match Adam, shampoo beta 0.95 (paper's
  LM setting), preconditioner refresh every 10 steps by one QR power iteration, max_precond_dim 10000 (the
  151,936-row embedding side uses the identity), 1-D tensors unpreconditioned; first call initialises the basis
  and does not move (reference behaviour).
- Muon: momentum 0.95, Nesterov, 5 Newton–Schulz steps in fp32, update scale 0.2·sqrt(max(rows, cols))
  (Moonshot RMS matching, so the LR is on Adam's scale); 2-D hidden matrices only; the tied embedding/LM head
  and all 1-D tensors use AdamW (Adam settings, same LR).
Calibration (training split, H+R, pilot seed 100, 16 rounds = 64 steps, separate `pilots/` directory):
- Grids: Adam {1e-6, 2e-6, 4e-6}; SOAP {1e-6, 2e-6, 4e-6}; Muon {1e-6, 2e-6, 4e-6}; SGD {c/3, c, 3c}, with c
  the LR at which SGD's median relative step ‖u‖/‖θ‖ matches the Adam 2e-6 pilot's.
- Stable = finite throughout; max per-step relative step ≤ 10× the Adam reference median; median k3 KL at step
  position 4 ≤ 4× the Adam reference; math and puzzle training success in rounds 13–16 not below rounds 1–4 by
  more than 10 points.
- Choose per optimizer the stable LR whose median relative step over the 64 steps is closest (log scale) to the
  Adam 2e-6 reference. Adam keeps 2e-6 if stable. A seed-101 repeat is run only if two LRs tie within 10%.
- Learning (training success) is reported for every grid point but is not the selection criterion, so that the
  comparison across optimizers is at matched movement rather than tuned for the outcome.

## 2026-12-06 — role rebuild before screening (v0 superseded)
The first role build resolved cross-pool duplicate puzzles with a fixed "held-out wins" rule. Caesar-cipher
plaintexts repeat across generator seeds, so the training pool kept only 19 Caesar items (held-out 187). No
screening had read the roles (math screens were held). Fix: split cross-pool duplicate clusters 50/50 by a seeded
hash of the cluster key. Rebuilt with `boi-roles-rebuild` (job 11419000); math.jsonl is byte-identical
(SHA-256 123c8a2d…); puzzle pools now train 1950 / held-out 1971 (Caesar 97/109). v0 kept at
`candidates.v0-superseded/`. The running dev-item level pilot is unaffected (dev roles unchanged).

## 2026-12-06 — phase A puzzle levels to screen (chosen on development items only)
Level pilot `boi-A-pilot-levelpilot-puzzle` (175 dev puzzles × 16 draws, thinking off, cap 8192): per-draw success
word_sorting L0 4.5%, L1 5.7%, L2+ 0; letter_jumble L0 2.3%, L1 5.7%, L2 2.5%, L3+ 0; spell_backward L0 8.3%,
L1 3.6%; caesar_cipher 0 at every level. 12% of answers had no box (counted as failures, as for math).
Screen word_sorting L0–2, letter_jumble L0–2, spell_backward L0–1, caesar_cipher L0 (supplies k=0 items and
diversity), plus the historical hard puzzles. Wave 1 = a seeded half of these candidates (train and held-out pools
alike); wave 2 (the complement) only if a k bin of either split is short. Caesar may end up only in k=0 bins.

## 2026-12-06 — amendment to the LR calibration rule (before any calibration pilot ran)
Evidence (engineering canaries on development items, rounds 1–2): SGD at lr 0.1 moved the weights 2–4× as far as
Adam at 2e-6 (‖u‖/‖θ‖ 1.5–4.9e-5 vs 1.0–2.1e-5) but changed the policy ~200× as much (k3 KL per token
0.07–0.15 vs 4e-4; ratios up to 35; 18% of tokens outside the clip range); math success fell from 11.7% to 0 and
answers degenerated. SGD concentrates its motion in a few directions, so parameter movement is not a comparable
"step size" across rules with different update geometry.
New rule (replaces the movement-matching rule above): among stable grid points, choose the LR whose median
per-token k3 KL(behavior‖current) over step positions 2–4 (math answers, rounds 1–16) is closest on a log scale to
the Adam 2e-6 pilot's. Relative movement and learning are reported for every grid point. Stability gate unchanged.
Grids: Adam {1e-6, 2e-6, 4e-6}; SOAP {1e-6, 2e-6, 4e-6}; Muon {1e-6, 2e-6, 4e-6}; SGD {2.5e-3, 7.5e-3, 2.5e-2}
(centred where KL ∝ lr² extrapolation from the canary meets the Adam reference). If no grid point is stable, or the
closest point is at a grid edge, extend the grid by one factor-3 step in that direction.

## 2026-12-06 — math candidate expansion (AIME) before any redistribution of bin slots
After 4/12 math shards, the TRAINING pool projected ~9 items at k=2 and ~9 at k=5 (targets 11 and 10); held-out is
ample. The mandate requires expanding scarce bins before redistributing. Expansion 1: AIME 1983–2024
(`di-zhang-fdu/AIME_1983_2024`, integer answers), near-duplicates of any existing candidate dropped, roles 50/50
train/held-out by seeded hash (both pools, so source mix stays symmetric), screened with the identical rule. The
frozen Omni-MATH roles and manifest are unchanged; the expansion has its own manifest. Selection draws from
frozen + expansion pools with family round-robin (AIME is one family).

## 2026-12-06 — sampling pairing: one GPU type per phase, math sampled in its own engine call
Evidence: canary-adam (A100 80GB) and canary-sgd (same node) drew identical round-1 samples; canary-adam-unint (same
code, weights, seeds; L40S node) differed already in round 1 (omni-1217: 12 vs 10 correct of 16). vLLM's samples depend
on GPU kernels and on batch composition (smoke test: a seeded draw alone ≠ the same draw inside a batch).
Decisions: (1) all phase-A pilots and primary runs carry `constraint=L40S` (the general pool's majority type, 48 GB,
memory verified by the SOAP/Muon/Adam canaries after the memory fix); (2) math and puzzle rollouts use separate
engine calls, so H and H+R produce identical math samples whenever their weights are identical (round 1).
Resume fidelity: bit-exact on CPU for every rule (tests); on GPU the comparison is confounded by kernel
nondeterminism across node types, so it cannot be tested more tightly than "same distribution".

## 2026-12-07 — grader audit outcome and re-selection (before any primary run)
Audit (`audits/phaseA-grader-audit.md`): the 44 puzzle zero-success flags are true failures under Reasoning Gym's
checker → cleared; omni-1244 is a Math-Verify false positive (1 of 312 successes) → excluded as not reliably gradable.
The grader stays frozen (it is also the training reward); LaTeX-space answers (0.015% of puzzle answers) stay wrong.
Selection v2 replaces v1; v1 outputs are archived, not deleted. The pilots and baselines that had started on v1 were
cancelled and re-run on v2 so all calibration runs share one item set. No held-out outcome informed this decision.

## 2026-12-07 — storage cleanup authorised by the owner (outside this study's folder)
Owner instruction (chat, 2026-12-06): delete /data/user_data/$USER/pdc-study in full and envs/{ogpo-cu12,
discrete-critics,wllms}. Done by boi-storage-delete2/3 with path, symlink and owner checks: the three envs deleted
(19.3 GB); pdc-study reduced from 153 GB to 25 GB. The remainder, pdc-study/ars/runs (3,532 files, mode 444, folders
555, set read-only on Nov 28), was not deleted: removing it requires restoring write permission first, which I asked
the owner to confirm. Free space now 447 GB.
Addendum (2026-12-07 12:51Z): the owner confirmed in chat ("You may delete it"). boi-storage-delete4 restored
owner-write permission inside /data/user_data/$USER/pdc-study only (find -xdev, no symlink following; 0 files owned by
others; 0 chmod errors) and removed it: 25 GB, 3,532 files, 0 rm errors. pdc-study is gone. Free space 213 → 237 GB.

## 2026-12-07 — second amendment to LR calibration: drift measured in fp32 on a fixed probe (before any LR choice)
Evidence. (1) The first five pilots (Adam 1/2/4e-6, Muon 1/2e-6) gave per-token k3 KL(behavior‖current) of
3.7–4.5e-4 at step positions 2–4: flat across positions and across a 4× LR range, while relative motion scaled with
the LR. (2) Check `boi-A-klfloor` (job 11422579; original weights, 8 math answers, 6,142 tokens): under bf16 autocast,
any weight change, even one that alters the bf16 cast of 0.01% of weights (step 1e-8), gives k3 ≈ 4e-4 (|Δlogp|
≈ 0.009/token); a random-sign step gives the same floor up to 3e-5. In fp32 the same steps give k3 ∝ step² (6e-7 at
1e-8, 6e-5 at 1e-7, 5e-3 at 1e-6 along the gradient sign; 2e-9 for a random sign at 1e-8). bf16 vs fp32 at w0: 3e-4.
The bf16 activation rounding re-randomises with any weight change, so the bf16 KL measures rounding, not policy motion.
Rule (replaces the KL statistic of the first amendment; grids, Adam reference and edge rule unchanged):
- Statistic: median over rounds 1–16 of the fp32 k3 drift of a fixed probe across each round's four steps, math
  probe. Probe: 16 math and 16 puzzle TRAINING items (seeded), the first baseline answer of each (original model),
  completions cut to 1,024 tokens; log-probs without autocast or TF32 at every round boundary (`drift_fp32` in
  rounds.jsonl). Choice: the stable LR whose statistic is closest on a log scale to the Adam 2e-6 pilot's.
- Stability gate: finite; max per-step relative motion ≤ 10× the Adam reference median; max per-round fp32 drift
  ≤ 10× the Adam reference median; training success rounds 13–16 not below rounds 1–4 by more than 10 points.
- All 12 pilots re-run with this code (tag `pilot2`), so every grid point has the same diagnostics. The first-round
  pilots stay in `pilots/` as stability evidence only.
Consequences for the main runs: the per-step bf16 KL and the bf16 finite-change diagnostic are floor-limited; the
code now also logs fp32 versions (round drift of the probe; L_H change before/after the replay step in fp32). Training
itself is unchanged: PPO ratios carry ~1% per-token rounding noise, far inside the 0.2 clip range.

## 2026-12-07 — third amendment to LR calibration: the reference is exempt from its own relative gates; grid extensions
Evidence (pilot2, training items only; no held-out data read). The Adam 2e-6 reference had a median per-round math
probe drift of 1.14e-3 and a single spike of 1.17e-2 in round 14 (10.3× its own median), so it failed the
"max per-round drift ≤ 10× the reference median" gate by 3%. Taken literally, the rule would then drop the
pre-registered reference and choose Adam 4e-6. The relative gates are defined by the reference, so it cannot fail
them in a meaningful way; the spike shows only that the probe's k3 mean is heavy-tailed (Adam 4e-6 max/median 4.3×,
Muon ≤ 2×, SGD 2.5e-3 105×).
Rule change (minimal): the reference is exempt from the two relative gates (relative step, drift max); the gates
apply unchanged to every other grid point. With current data this changes only the Adam choice (2e-6 stays, as
pre-registered). The report will state that a 10× drift gate sits close to the statistic's own spread.
Grid extensions under the existing edge rule:
- Muon: drift at 1e-6 and 2e-6 is 9.2e-6 and 4.3e-5, 25–120× below the reference at the same LRs, with similar
  relative step (5.0e-6 vs 7.3e-6 at 2e-6). Its closest point will be 4e-6 (top edge; still running), projected
  ~2e-4. Extended by one factor-3 step to 1.2e-5, submitted before 4e-6 finished to save an hour; the choice still
  follows the rule over all completed grid points.
- SGD: 2.5e-3 fails the drift gate (max 0.26 = 230× the reference median; spikes in rounds 6, 10, 14, 15) and its
  median (2.5e-3) is already above the reference; 2.5e-2 is collapsing (math success 0 from round 5). Extended by one
  factor-3 step down to 8.3e-4.
Mechanism note (for the report, not a decision input): at matched LR Muon moves the weights about as far as Adam
but changes the math probe's log-probs ~25× less; SGD changes math answers more than puzzle answers, the reverse of
Adam.
Addendum (same day): Muon 4e-6 drift 1.88e-4 (stable). Drift scales ~lr^2.1 over 1e-6–4e-6, so 1.2e-5 is projected
~1.9e-3, which would be the closest point and a top edge; the rule then requires one more factor-3 step, 3.6e-5,
queued now (it confirms the bracket; it can be chosen only if it is stable and closer).

## 2026-12-07 — fourth amendment to LR calibration: the max-round stability gate uses mean |Δ log p|, not k3 (before any LR choice)
Evidence (training-item probe only). The per-token k3 term exp(d)−1−d, with d = log p_cur − log p_prev on fixed
probe text, grows exponentially when a probe token that the previous round made unlikely becomes likely again, so a
round's k3 mean can be set by one token. The cancelled SGD 2.5e-2 pilot shows it directly: round-2 k3 = 307 while
its cumulative k3 from the original model was 0.08 before and after that round. Max/median of per-round k3 vs of the
symmetric mean |d| per round: Adam 2e-6 10.3 vs 1.8; Adam 4e-6 4.3 vs 2.4; Muon 4e-6 3.8 vs 1.4; SGD 2.5e-3 105 vs
1.4; SGD 2.5e-2 (collapsed) 2,860 vs 1.4. The k3 max therefore measures single tokens, not instability; the
"reference fails its own gate" problem of amendment 3 is a symptom of the same defect.
Medians are regular: median k3 ≈ (4.7–7.1)·(median |d|)² across all completed pilots, so the median k3 remains a
valid choice statistic. Unchanged: the choice statistic (median k3 per round, math probe), the reference, the grids,
the edge rule, the other gates.
Rule change: the max-round drift gate becomes "max over rounds of mean |Δ log p| (math probe) ≤ 10× the Adam 2e-6
reference's median" (reference 1.30e-2, threshold 0.13). The choice under a matched-|Δ log p| criterion is reported
beside the k3 choice as a sensitivity check (`pick_by_abs`); so far they agree for every rule.
Effect on current data: SGD 2.5e-3 passes (max 3.2e-2); SGD 2.5e-2 still fails (median 0.16, collapsed, also
incomplete). SGD 2.5e-3 is still a bottom-edge choice, so the 8.3e-4 extension stays required. Muon's choice is not
affected (all Muon points pass either gate).
Addendum (same day): SOAP 1e-6 / 2e-6 median drift 7.7e-6 / 3.2e-5 (stable), far below the reference, like Muon.
SOAP's drift is concentrated in rounds 1–3 (mean |Δ log p| 1–2e-2 in round 1, then ~1–2e-3), while its eigenbasis
settles; afterwards its drift is ~100× below Adam's at the same LR. Extended to 1.2e-5 and 3.6e-5 (as for Muon;
submitted before 4e-6 finished). The round-1 burst scales with LR, so the max-round gate may reject the upper
points; the rule decides. SGD: 8.3e-4 median 3.95e-4 (stable), so 2.5e-3 (2.51e-3) is the closest point and now
interior. The |Δ log p|-matched sensitivity would pick 8.3e-4 for SGD (the k3 and |Δ log p| targets differ for SGD
because its per-token changes have lighter tails: k3/|Δ log p|² ≈ 4.7 vs 6.7 for Adam); the pre-registered k3
statistic decides, and the report shows both.

## 2026-12-07 — Phase A configurations frozen: Adam and SGD (Muon and SOAP pending their grid extensions)
By the calibration rule as amended (amendments 2–4; `python -m boi.pilot_summary artifacts/results`):
- Adam: lr 2e-6 (reference; stable).
- SGD: lr 2.5e-3 (median drift 2.51e-3 vs reference 1.14e-3, log distance 0.79; neighbours 8.3e-4 at 1.06 and 7.5e-3
  at 2.63; interior; stable). Sensitivity (|Δ log p| matching) would choose 8.3e-4; reported, not used.
Other settings as fixed on 2026-12-06 (momentum, betas, clip 1.0, weight decay 0, constant LR). Primary runs: 64
rounds, held-out evaluation after rounds 16/32/48/64, checkpoint every 16 rounds (general pool) with the storage
guard, L40S, 16 h wall. Adam and SGD start now (seed 0 first); Muon and SOAP join when frozen. Start order does not
affect any run (same code, items, seeds and GPU type).

## 2026-12-07 — Phase A Muon configuration frozen: lr 1.2e-5
Grid 1e-6, 2e-6, 4e-6, 1.2e-5, 3.6e-5 (amendment 3 extensions). Median drift 9.2e-6, 4.3e-5, 1.9e-4, 1.57e-3,
1.43e-2. 3.6e-5 is unstable (max relative step 9.46e-5 > 10× reference median 7.25e-5; puzzle training success
fell to ~0 with lengthening answers). Choice 1.2e-5 (log distance 0.32 to the reference; interior; stable); the
|Δ log p| sensitivity agrees. Muon seed 0 on general now; seed 1 on preempt (8-round checkpoints) with Adam/SGD seed 1.
Mechanism note: the matched-drift Muon LR is 6× Adam's; Muon's hidden-matrix update moves weights ~4× as far
(relative step 3.1e-5 vs 7.3e-6) for the same probe drift.

## 2026-12-07 — Phase A SOAP configuration frozen: lr 4e-6 (below matched drift; recorded limitation)
Grid 1e-6, 2e-6, 4e-6, 1.2e-5, 3.6e-5. Median drift 7.7e-6, 3.2e-5, 1.70e-4, 4.27e-3, (3.6e-5: cancelled at r05
after collapse; partial record: mean |Δ log p| 0.3 in round 1). 1.2e-5 is unstable: max relative step 1.51e-4 >
7.25e-5 (10× the reference median), from SOAP's large early steps while its eigenbasis settles (round-1 mean
|Δ log p| 0.09, falling to 0.01 by round 14); its training success also fell (math 3.1% → 0.8–1.6% by r15–16).
Choice by the rule: 4e-6 (stable, log distance 1.91; the |Δ log p| sensitivity agrees).
Limitation: SOAP runs at ~7× less probe drift than the reference (1.7e-4 vs 1.14e-3), so its comparison is not at
matched movement. A finer grid point between 4e-6 and 1.2e-5 is not allowed by the pre-registered rule (factor-3
steps only, edge-triggered), and adding one after seeing these pilots would be selection on observed results; the
report states the mismatch and treats SOAP's H vs H+R contrast (the within-optimizer interference effect, which the
study targets) as the primary SOAP result, not cross-optimizer levels.
Seed 0 on general; seed 1 on preempt with the other seed-1 runs.

## 2026-12-07 — implementation audit outcome; same-seed replicate control
`audits/implementation-audit.md`: precision policy holds; three minor issues (partial vLLM sync check; no fp64 eigh
fallback in SOAP; a crash during a checkpoint write can restart a run from round 0). Phase A code is not changed
mid-matrix (all 16 runs share revision e9abf6d); fixes go into Phases B–D. New control: `boi-A-adam-H-s0-rep`, an
identical same-seed replicate of Adam H seed 0, queued behind the 16 primary runs, to measure divergence caused by
GPU kernel nondeterminism alone (sampling seeds derive from phase, purpose, seed, task, item, round and draw, not
from the run id). H vs H+R differences are read against this floor.

## 2026-12-07 — owner amendment 1: separate optimizer states and independent clipping (implementation and schedule)
Owner instruction (chat, ~13:10Z; verbatim at the end of OWNER-INSTRUCTIONS.md): a third condition, H+R with separate
optimizer states and independent clipping, for every phase, optimizer and seed (+32 runs, 96 in total).
- Implementation: `Trainer(separate=True)`, `--cond HRsep`. The shared H and H+R code paths are unchanged; running and
  queued shared runs use their submitted revisions. HRsep samples exactly as HR (same schedule, seeds and separate
  engine calls per task), so round-1 math samples are identical across H, HR and HRsep.
- Clipping: g/max(1, ‖g‖) per task, the amendment's formula. The shared runs use min(1, 1/(‖g‖+1e-6)); the relative
  difference is ≤ 1e-6 when clipping binds. The counterfactual shared coefficient uses the shared runs' formula.
- Learning rates: the frozen Phase A rates (Adam 2e-6, SGD 2.5e-3, Muon 1.2e-5, SOAP 4e-6); not retuned or rescaled.
- Counterfactual replay: persistent shadow states SS, SI, PS beside the live PI on the first, middle and last decoder
  layer and the final norm (Qwen3-1.7B: L00, L14, L27, norm; ~151M weights, ~9%; embedding excluded for host and GPU
  memory). Fixed-gradient replay along the HRsep trajectory; reported apart from training contrasts.
- Verification: CPU suite 78/78 (boi-cpu-tests6, rev 3c10438), including the amendment's section-5 checks and the SGD
  replay control; independent review with no blocking defect (audits/separate-state-review.md, all should-fix items
  fixed). GPU canaries on training items, seed 900, no held-out evaluation: boi-canary-sep-{adam,sgd,muon,soap}.
- Schedule: the 8 Phase A HRsep runs follow the queued shared runs and precede the replicate control (held). The
  canaries were given the next free general GPUs by holding the 6 queued shared jobs until all canaries started (start
  order only). Preempt GPUs are saturated (551 pending GPU jobs at 13:25Z).
- Memory and storage: HRsep roughly doubles optimizer state (review estimate for SOAP: ~119 GB host, ~126 GB
  checkpoint). Host memory requests are set from the canaries' MaxRSS. The first checkpoint write is now sized from the
  run's actual stores. SOAP HRsep checkpoints need ~170 GB free for an atomic write; the guard replaces or skips when
  space is short, so a skip costs only resume ability. Qwen3-4B SOAP (phases C/D) needs its own plan.
- Phase A report: waits for the HRsep runs and covers all three conditions (amendment section 8).

## 2026-12-07 — Phase B (Qwen3-1.7B, thinking on) generation cap: 30,720 tokens (frozen before any Phase B screen)
Evidence: cap pilots on development items only (boi-B-pilot-cappilot-{math,puzzle}; 64 math × 16 and 175 puzzles ×
16 draws at a 30,720 cap), reduced per cap by boi.cap_curve (boi-B-capcurve):

| cap | math trunc | math success | math success kept | math mean tokens | puzzle trunc | puzzle success |
|---|---|---|---|---|---|---|
| 16,384 | 44% | 36.8% | 82% | 12.8k | 7.5% | 20.0% |
| 20,480 | 29% | 40.8% | 91% | 14.3k | 2.1% | 20.1% |
| 24,576 | 14% | 43.8% | 98% | 15.2k | 1.3% | 20.1% |
| 30,720 | 4.2% | 44.8% | 100% | 15.6k | 1.2% | 20.1% |

Choice: 30,720 (max_model_len 32,768 = Qwen3's native context; prompts ≤ 2,048 tokens). Mean cost rises only 3% from
24,576 to 30,720 while math truncation falls from 14% to 4%; at 16,384 (the provisional value) 44% of math answers
would be cut and items would be mis-screened. One cap for both tasks (one decoding config per phase). Consequence:
Phase B math answers average ~15.6k tokens, ~8× Phase A, so Phase B rollouts and training steps cost several times
Phase A per round. Phase D (4B) is decided separately when its pilots finish.

## 2026-12-07 16:55Z — Phase B puzzle levels to screen (development items only)
Evidence: B puzzle pilot (`boi-B-pilot-cappilot-puzzle`, 175 dev puzzles × 16 draws, thinking on, cap 30,720).
Per-draw success by level, and the estimated share of items with 0–5 successes in 64 (beta-binomial predictive,
Jeffreys prior): caesar L0 4.7% / 67%, L1 4.0% / 70%, L2 1.0% / 85% (12 truncations), L3 0% / 90% (18 truncations);
letter_jumble L0 18.2% / 47%, L1 15.9% / 61%, L2 5.6% / 75%, L3–L4 0%; spell_backward L0 27.6% / 25%,
L1 43.8% / 10%; word_sorting L0–L2 ≥ 34.7% / ≤ 10%, L3 26.9% / 26%, L4 4.4% / 78%.
Decision: screen caesar_cipher L0–L2, letter_jumble L1–L3, word_sorting L3–L4, spell_backward L0–L1, plus the
historical hard puzzles. Excluded: caesar L3 and letter_jumble L4 (only k = 0 supply, already plentiful; caesar L3
is truncation-heavy), word_sorting L0–L2 (≤ 10% eligible).
Limitation: Reasoning Gym's spell_backward draws from a 3–10-letter word list (`words3to10.txt`; lengths 11+ raise
an empty-sequence error, checked by `boi-pz-ext-inspect`), so it cannot be made harder. With thinking on, it
supplies few hard items (B) and almost none (D, 0–3%). It stays in the B screen for diversity; the report states the
imbalance. Note: `reasoning_gym.__version__` prints 0.1.19, but the frozen environment has reasoning-gym==0.1.25
(venv-freeze); the module string is stale.
Screen size (seeded waves, as in Phase A) is set with the B screening plan once the throughput probe reports.
Phase D: word_sorting has no hard items at L0–L4, so D needs new levels (word_sorting 16–20 and 20–25 words are
valid generator settings); decided with the D cap.

## 2026-12-07 17:05Z — Phase D cap = 30,720, same as Phase B (owner decision)
Owner instruction (chat): "Keep phase B and D at the same budget, just like we've kept phases A and C at the same
8,192 cap." Phase D (Qwen3-4B, thinking on) now uses max_tokens 30,720 and max_model_len 32,768
(`code/boi/common.py`, frozen), so each thinking/non-thinking pair shares one cap and model size is the only
difference within a pair. This replaces the planned data-driven D cap choice. The running D math pilot
(`boi-D-pilot-cappilot-math`, already at 30,720) is kept: it now reports D truncation and success at this cap, which the
report must state. The D puzzle pilot (also 30,720) stands as the level evidence. Qwen3-4B's native context is 32,768,
so the cap fits without rope scaling.

## 2026-12-08 00:20Z — Owner amendment 2 (128 rounds): implementation
Recorded verbatim in OWNER-INSTRUCTIONS.md. Implementation (commit 20c3cbb):
- Schedule: 16 passes of 8 rounds (was 8). Pass p is seeded stream_seed(phase, "perm", task, seed, p), so rounds 1–64 are
  exactly the original schedule (code/tests/test_schedule.py checks every round of phases A–D, seeds 0–1, both
  tasks); passes 9–16 are new independent shuffles. Everything else (LRs, clipping, group size, steps per round,
  decoding, data, seeds) is unchanged.
- Held-out evaluation every 16 rounds through 128 (8 evaluations). The common panel stays at step 256 (r64, mandate)
  and is added at the final step 512 (r128).
- No final model weights or optimizer states are kept: final_bf16 export removed; the rolling checkpoint (every 16
  rounds, fp32 weights + optimizer states + RNG + sampler) exists only for preemption recovery and is deleted on
  completion. Run time limit 46 h (general partition max 48 h).
- Completed 64-round runs (10): restarted from the original pretrained weights with the same seeds and configurations.
  Their run dirs were archived to phaseA/superseded-64r (results, logs, diagnostics, schedules kept; final_bf16 files
  deleted, 33 GB) and the local copies to artifacts/results/superseded-64r. They are not used in any analysis.
- Running runs: extended only from a full fp32 checkpoint (weights, optimizer states, RNG, sampler, diagnostic
  accumulators) under the new code. Continuity argument: the H/H+R training path of the new code is numerically
  identical to the pinned code of these runs (diff since 27821da/5b2f1e0 only adds the HRsep path, store-size records
  and a copy=True in host streaming; HRsep since 5b78f4e: no trainer change), and the schedule for rounds ≤ 64 is
  identical. Rounds after the checkpoint are re-run (as after a preemption) and attempt-1 rounds after it are
  discarded. Three runs about to finish r64 (Muon H s1, SGD H+R s1, SOAP H s1) were cancelled at 23:46Z so their r48
  checkpoints survived (completion would have deleted them); they resumed at r49. The five other running runs
  (Adam H+R s0, Muon H+R s1, SOAP H+R s1, Adam HRsep s0, Adam HRsep s1) continue on their pinned code to their next
  checkpoint (r48 / r48 / r48 / r48 / r16), are then cancelled and resumed under the new code.
- Queue order: the 17 fresh restarts (10 completed runs, 6 HRsep, the replicate) were submitted on hold and are
  released as slots free, after any pending resume (Slurm Nice is not available to the harness).
- Pending owner question on final-weight precision is moot: the amendment says no final weights are kept.

## 2026-12-08 23:30Z — Resume policy after the Babel NFS incident (amendment 2 continuity)
A run that failed or was cancelled because of the 8 Dec NFS incident resumes only from its committed fp32 rolling
checkpoint written by its own 128-round job, and only after `boi.ckpt_verify` passes: CRC-32 of every record of every
.pt file, and the saved weights reproduce the logged w_norm at the checkpoint step (fp64, rel. err < 1e-9). A run with
no committed checkpoint, or one that fails the check, restarts from round 0 (same seed and configuration; logs truncated
to round 0). Outcome: 7/7 committed checkpoints passed (max rel. err 1.8e-16); 6 resumes, 4 restarts from 0.
Partial, never-committed checkpoint folders are obsolete study checkpoints and were deleted (amendment 2).
Why: amendment 2 forbids resuming without guaranteed full training-state continuity; four checkpoints had files
rewritten after commit, so continuity had to be proven, not assumed.

## 2026-12-09 00:55Z — Queue order by disk footprint; storage guard never deletes first

- Evidence: 62 GB free of 500 GB (storage check10, 00:43Z). Six queued resumes hold ≈250 GB of verified checkpoints
  while waiting; the next jobs by Slurm priority were 9 fresh starts, each of which adds a new 15–62 GB checkpoint.
  The guard's delete-first "replace" plan fired three times in the last 8 h (adam-HR-s1 r48, soap-HR-s0 r48,
  soap-H-s0 r64); it is the path that cost adam-HRsep-s1 its only checkpoint in the 8 Dec NFS incident.
- Decision: (1) hold the 9 fresh starts (sgd-HRsep s0/s1, muon-HRsep s0/s1, adam-H-s0-rep, adam-H s0/s1, sgd-H-s1,
  adam-HRsep-s1) so the 6 resumes run first; release them as runs finish and disk allows. (2) The guard now returns
  "write" or "skip" only: a committed checkpoint is never deleted before its successor is committed (8561288).
  (3) The 6 pending resumes were resubmitted on 8561288 before starting; held jobs are resubmitted on the fixed
  code when released. Running jobs keep their code (no mid-run restarts).
- Fairness: run order and the checkpoint guard do not touch training. Every run keeps its seed, config and data;
  a skipped checkpoint costs only preemption protection.
- Would change this: free space ≥ ≈150 GB sustained (release fresh starts sooner); another write failure on a
  running job's "replace" path (then cancel that run at its next checkpoint and resume on the fixed code).

## 2026-12-09 02:05Z — Amendment 3 scheduling: queued Phase A runs move to the preempt pool

- Goal (amendment 3): every Phase A trajectory ≥ 96 rounds by the report data cutoff (target 11 Dec ≈06:00Z, ≈10 h
  before the 16:00Z deadline), with all runs continuing to 128.
- Evidence: on the 8 general GPUs alone, the last fresh starts would begin at ≈35–42 h and reach r96 at ≈52–58 h,
  so they would miss the cutoff. preempt_qos allows 24 GPUs per user and has L40S nodes; recipes already handle
  preemption (exit 143 → requeue → resume from the last committed checkpoint, or round 0 if none).
- Decision: the 5 verified resumes and the 11 runs not yet started (10 primaries + the adam-H-s0 replicate) are
  resubmitted on part=preempt with constraint=L40S kept (same GPU type as every general run, so pairs share hardware).
  The 8 running general jobs are untouched (no interruption). Code 8561288 (guard: write or skip, never delete first).
- Risk accepted: disk (≈77 GB free) cannot give every preempt run a checkpoint, so a preempted run without one
  restarts from its last committed checkpoint or round 0 (exact state; logs are truncated to that round; no double
  counting). Preemption is youngest-first with a 2-min grace.
- Would change this: repeated preemptions of the same run (≥2) → move it back to general at the next free slot;
  an NFS fault under the higher load → reduce concurrency.

## 2026-12-09 03:20Z — Harvest cap raised to 20 MB (owner instruction)

- Owner: "You may raise it to 20MB. Please also push a fix to slurm agentic engineering that updates the limit to 20MB."
- Done: harness default AE_HARVEST_MAX_KB 2048 → 20480 in bin/ae, config.example.sh, README and OPERATOR docs
  (FlightVin/slurm-agentic-engineering main a0fc058; pushed over SSH, the HTTPS remote has no credentials). Correction (03:25Z):
  the study config.sh did set AE_HARVEST_MAX_KB=2048 (missed by a truncated search; export1 was refused at 10 MB);
  it is now 20480 there too. The Phase A export (≈10 MB) is harvested normally.

## 2026-12-09 05:50Z — checkpoint guard sizes every first write from the live state
- Finding: the first checkpoint of a non-HRsep run assumed 70 GB (+40 GB reserve = 110 GB free needed). With 76 GB free, every
  fresh H/HR start would skip all checkpoints until the disk frees, so a node failure on general would cost the run from round 0.
- Change (code/boi/run.py): `est_gb = store_gb(trainer)` for every run (it was HRsep only). The estimate (fp32 weights + all stores,
  +5%) matches the measured checkpoints: adam-HR 44 vs 42 GB, sgd-HR 21.7 vs 21, muon-HR 25.6 vs 24, muon-H 15.8 vs 15,
  soap-HR 64.9 vs 62, soap-H 57.7 vs 55, adam-HRsep 45.0 vs 43. The guard still never deletes before the new copy is committed.
- Scope: checkpoint write/skip only; no effect on training. The 16 pending jobs (none started) are resubmitted on the new commit in
  the same order; the 8 running jobs keep the old rule.

## 2026-12-09 14:40Z — owner priority: Adam > SOAP > Muon > SGD
- Owner instruction (verbatim in OWNER-INSTRUCTIONS): "Prioritize Adam runs > SOAP > Muon > SGD."
- Running jobs are not touched (amendment 3: do not interrupt). All 14 pending jobs go to general (the preempt pool gave no
  start estimate earlier than 11 Dec 00Z; general self-schedules as our running jobs finish) and are ordered with Slurm `nice`
  (lower nice starts first among our jobs, which all wait on QOSMaxGRESPerUser):
  Adam: adam-H-s0, adam-H-s1, adam-HR-s0 (resume r64), adam-HRsep-s1, adam-H-s0-rep;
  SOAP: soap-H-s1 (resume r80), soap-HR-s1 (resume r48);
  Muon: muon-HR-s1 (resume r64), muon-HRsep-s0, muon-HRsep-s1;
  SGD: sgd-HR-s1 (resume r80), sgd-H-s1, sgd-HRsep-s0, sgd-HRsep-s1.
  Within a tier, core H/HR pairs first, then HRsep, then the replicate.
- Consequence for amendment 3 (≥ r96 by 11 Dec 06Z): forecast all Adam and SOAP runs and muon-HR-s1 reach r96; Muon HRsep
  and SGD runs that are not already running are expected to be incomplete at the cutoff and are reported as such.

## 2026-12-09 14:55Z — SGD removed from scope (owner); queue order Adam > SOAP > Muon
- Owner instruction (verbatim in OWNER-INSTRUCTIONS). Cancelled: sgd-H-s0 (running, job 11435733, at r111 of 128; never
  resumed, so every logged round is valid), and the pending sgd-H-s1, sgd-HRsep-s0, sgd-HR-s1, sgd-HRsep-s1. sgd-HR-s0 had already
  finished r128. All SGD data, logs and evaluations are kept. The sgd-HR-s1 rolling checkpoint (r80, ~21 GB) is NOT deleted:
  deletion was not requested and the deletion scope is not expanded without the owner.
- The freed general GPU goes to the next job by priority. Priority set with Slurm `nice` (spacing 100 so job age cannot reorder):
  adam-H-s0 0, adam-H-s1 100, adam-HR-s0 200, adam-HRsep-s1 300, adam-H-s0-rep 400, soap-H-s1 500, soap-HR-s1 600,
  muon-HR-s1 700, muon-HRsep-s0 800, muon-HRsep-s1 900.
- The 14:40Z order entry above listed SGD jobs; they are now out of scope. The report states that SGD was descoped on 9 Dec,
  reports sgd-HR-s0 (complete) and sgd-H-s0 (to r111) and sgd-HR-s1 (to r80) as exploratory, and makes no SGD H-vs-HR claim
  beyond what one pair at a common horizon supports.

## 2026-12-09 22:50Z — descoped SGD checkpoints deleted (owner-authorised)
- Owner, in chat, to the question "may I delete the checkpoints of the two descoped SGD runs?": "Yes, you may."
- Deleted by boi-storage-delete5 (job 11455647, 22:46Z): phaseA/runs/A-sgd-HR-s1/ckpt (r80, 20.6 GB) and
  phaseA/runs/A-sgd-H-s0/ckpt (r96, 13.8 GB). Only the ckpt/ directories were deleted, after checks of round, owner, real path and no queued job.
  Rounds, evals, groups, steps, ckpt_log, probe and run-start records are kept. These two runs cannot be resumed;
  their data stops at r86 (sgd-HR-s1, with r81–86 not covered by a checkpoint) and r111 (sgd-H-s0).
- Purpose: free disk so the Adam checkpoints (61–82 GB needed with reserve) can be written again. A SOAP-HRsep checkpoint
  (166 GB needed) is still out of reach until runs finish.

## 2026-12-10 00:25Z — adam-HR-s0 checkpoint-write failure: resume from r64
- The r80 checkpoint write failed with an NFS I/O error; the disk was not full (≈ 20 GB minimum free). The committed r64 fp32 checkpoint is intact.
  The never-committed partial (ckpt.tmp2378689, 39 GB, no meta.json) was deleted by boi-storage-clean2 under the 8 Dec
  incident rule. The run was resubmitted (job 11456251, nice 200) to resume from r64; rounds 65–80 run again and the
  abandoned attempt's r65–80 records are excluded (validity 64 until the run trains again).
- Known limitation, not changed now: ckpt_plan checks free space per run with no shared reservation. Two runs that start
  writing at the same time can both pass and dip below the 40 GB reserve (seen here: ≈ 20 GB minimum). A failed write never
  touches the committed checkpoint, so the cost is at most one lost checkpoint interval. A code change mid-matrix would put
  running and resubmitted jobs on different guard code, so none is made.

## 2026-12-10 07:45Z — Adam effect size reported against the replicate spread
- Trigger set at 06:40Z: if the same-seed replicate offset stays at 7 points or more for rounds 81–96, the report presents Adam as "direction consistent, size not resolved".
- Observed: the replicate offset for rounds 81–96 was +7.6 points. The Adam shared-state gaps were 2.9 points (seed 0, partial) and 3.9 points (seed 1).
- Decision: the intermediate report states the Adam direction (math-only above shared-state on both seeds in every block). It quotes no Adam effect size without the replicate spread of about 4–8 points next to it. Runs are unchanged.

## 2026-12-10 13:50Z — soap-HRsep-s1 crashed at its first checkpoint (r96); archive attempt 1, restart from r1
- **Event.**
  - At r96 (12:47Z) soap-HRsep-s1 began its first checkpoint write (126 GB; guard: 188 GB free).
  - At 13:05Z muon-HRsep-s0 began its r16 write (guard: 102 GB free, need sized from live state), while the SOAP write was still in progress.
  - At 13:34Z the SOAP write failed with `RuntimeError: basic_ios::clear: iostream error`, the same signature as adam-HR-s0 at 00:17Z.
  - The process then hung in CUDA teardown; the job showed RUNNING with no progress, so it was cancelled at 13:43Z.
  - The run had never committed a checkpoint.
- **Cause.** The known concurrent-writer race: the guard reads free space at the start and does not count bytes still to come from a write already in progress. This is the second failure of this kind (adam-HR-s0 00:17Z). Muon's write succeeded.
- **Decision.**
  1. Archive every log of attempt 1 (rounds, evals, steps, groups, ckpt log, schedule, probe, run_start; r1–96 including the r96 eval) to `phaseA/archive/A-soap-HRsep-s1-attempt1/` and verify byte-identical copies. Only then delete the partial `ckpt.tmp125460` (no meta.json).
  2. Restart soap-HRsep-s1 from r1 with the same seed and the same code. `git diff df74617 HEAD -- code/` is empty. This is a fresh start, not a mid-run reset of optimizer state, and it does not resume from BF16.
  3. **Intermediate report (r96 horizon):** use attempt 1 for soap-HRsep-s1. It is a complete, uninterrupted trajectory through r96 with its r96 eval. Flag in the report that this run crashed after r96 and was restarted.
  4. **Final r128 update:** use the restarted run (r1–128). Report attempt 1 vs restart at matching rounds as a second same-seed replicate (SOAP), labelled as such.
- **Safety.** The restart job was submitted with `afterany` on the archive job and then **held** by hand. It is released only after the archive output is checked, so a failed archive cannot let the restart truncate the logs. archive1 aborted correctly because the held restart has the same job name. archive2 accepts only a user-held same-name job.
- **Not changed.** The guard code is pinned per job. A shared write reservation would only work if every writer used it, so it is recorded as a known limitation for any future study.

## 2026-12-10 16:45Z — adam-HRsep-s1 r80 write hung 2 h 10 min; cancelled, resumed from r64
- **Event.** The r80 checkpoint write began at 14:29Z (guard: write, 160 GB free). By 16:40Z there was still no "checkpoint r80" line; earlier writes took 4–20 min. check17 showed final file sizes with mtimes advancing every minute (NFS client resending data to nas5). The GPU was idle.
- **Action.** Cancelled job 11452835 at 16:41Z. Slurm could not kill the task (the process was in an uninterruptible NFS wait); node babel-v9-28 is now draining for reboot ("Kill task failed"). After the job left the queue (16:46Z), boi-storage-clean3 deleted only the partial `ckpt.tmp2483574`. Resubmitted as job 11465313 (sha 50a0483, nice 0), which resumes from the committed fp32 r64 checkpoint with optimizer state. Rounds 65–80 rerun; the validity rule drops the old r65–80 records.
- **Not changed.** Checkpoint cadence (every 16 rounds). Data for r96 (train and eval records) is written before the r96 checkpoint, so a hang at r96 does not delay the cutoff data. A hang at r80 of the restart would; if it exceeds about 3 h, the run is reported at its last complete round and flagged.
- **Second I/O hang.** At 16:45Z muon-HRsep-s1's r16 write (started 16:13Z) showed the same pattern (check18: final sizes, meta.json written, mtimes advancing). This meets the escalation rule set at 14:40Z; the nas5 instability is escalated to the owner.

## 2026-12-10 19:55Z — Intermediate report is Markdown only (owner instruction)
- The owner instructed: "We only need a markdown report. You are not to create a PDF report." This supersedes the PDF part of amendment 3 and the PDF steps in the review plan.
- The tracked 9 Dec draft `reports/intermediate/report.pdf` is removed (recoverable from git history), so no PDF sits beside the delivered Markdown.
- The rewrite removes pandoc-only syntax (image width attributes) so report.md renders as plain Markdown. The final check renders the Markdown and confirms every image and table, in place of the PDF inspection.
- The figure files (PNG used by report.md) and the analysis build are unchanged. `pdf-header.tex` and the figure PDFs stay as build files only; no report PDF is produced.

## 2026-12-10 20:15Z — soap-HR-s1 r80 write failed; archive r1–80, resume from r48; report soap s1 at r80
- **Event.** The r80 checkpoint write (62 GB) began at 18:54Z, concurrent with muon-HRsep-s0 r32 (19:10Z) and muon-HR-s1 r96 (19:36Z). At 20:11Z it failed with `RuntimeError: basic_ios::clear: iostream error` in torch.save (the same signature as 00:17Z and 13:34Z). The job exited FAILED. The last committed checkpoint is r48 (written 7 Dec). This is the third failure from concurrent large writes on nas5.
- **Decision.**
  1. Archive every log of this attempt (r1–80, including the r80 eval) to `phaseA/archive/A-soap-HR-s1-attempt-r80/` with byte-identical verification (boi-storage-archive3), because a resume truncates logs to r48. Delete the partial `ckpt.tmp3840002` only after verification (no meta.json).
  2. Resume soap-HR-s1 from the fp32 r48 checkpoint with optimizer state, submitted only after the archive is checked. Rounds 49–80 rerun from the same state; this is a resume, not a reset, and not from BF16.
  3. **Intermediate report:** use the archived attempt for soap-HR-s1 (substitute in validity.json). The SOAP s1 pair is reported at a common horizon of r80, flagged. The resumed run reaches r96 at about 13Z on 11 Dec, which is too late for the cutoff and review.
  4. **Final r128 update:** use the resumed run. Rounds 49–80 of the archived attempt vs the resume, from the same r48 state, are a third same-state replicate reference (GPU nondeterminism only).
- **Not changed.** Checkpoint cadence and the guard code are pinned per job. The concurrent-write risk is recorded as the main study limitation on infrastructure; it does not bias the comparisons, because affected runs are resumed from exact fp32 state.

## 2026-12-10 20:35Z — muon-HRsep-s0 r32 write failed; archive r1–32, resume from r16
- Same iostream failure as soap-HR-s1 at 20:11Z, in the same three-writer window. archive4 verified r1–32 and then removed the partial ckpt.tmp. Resumed from the fp32 r16 checkpoint at nice 800.
- Report: muon-HRsep-s0 is flagged incomplete. The cutoff build uses the longer of the resumed run's committed rounds and the archived r1–32 (validity substitute if the archive is longer).
- Pattern: every failure today had two or more large writes in flight. This supports the concurrent-writer explanation over random nas5 faults. It does not bias the comparisons, because affected runs resume from exact fp32 state.

## 2026-12-10 20:41Z — Stagger large checkpoint writes by hand
- Every write failure today had two or more large writes in flight, and single writes have all succeeded. Running jobs cannot change their checkpoint cadence, because the code is pinned.
- Rule from now: when a large write is in progress and a lower-priority job is about to start one, cancel the lower-priority job before its write, if it has a committed checkpoint and loses little. Archive its logs first and resubmit it with a delayed StartTime so its next write falls in a quiet window. Never cancel a job that is in the middle of a write.
- Applied: muon-HRsep-s1 cancelled in its r32 eval (loses r17–31; archive5 verified), so it does not overlap soap-HRsep-s1's 126 GB r32 write (that run has no committed checkpoint). Resubmitted with StartTime 21:43Z.

## 2026-12-10 23:25Z — adam-HRsep-s1 r80 write failed; archive r1–80, resume from r64; report the Adam s1 separate-state run at r80
- **Event.** The r80 write (43 GB) began at 22:03Z, concurrent with the soap-HRsep-s1 r32 write (126 GB, since 20:25Z); the overlap could not be avoided without cancelling one job mid-eval or mid-write (21:40Z review). opt.pt stalled at 1.4 GB for ≥ 24 min (check21), reached full size by 22:56Z (check22), and at 23:15Z torch.save failed with `RuntimeError: basic_ios::clear: iostream error` (write_end_of_file). Job 11465313 exited FAILED. This is the fourth failure today with two or more large writes in flight; the committed checkpoint is r64 (fp32, with optimizer state).
- **Decision.**
  1. Archive every log of this attempt (r1–80, including the r80 eval) to `phaseA/archive/A-adam-HRsep-s1-attempt-r80/` with byte-identical verification (boi-storage-archive6); delete the partial `ckpt.tmp2662943` only after verification (no meta.json).
  2. Resume from the fp32 r64 checkpoint with optimizer state after the archive is checked. Rounds 65–80 rerun from the same state (resume, not reset, not BF16).
  3. **Intermediate report:** the resumed run reaches r96 only ≈ 10Z on 11 Dec, after the cutoff. Use the archived attempt (substitute in validity.json); the Adam s1 separate-state comparison is reported at a common horizon of r80, flagged. Adam is the top-priority optimizer, but this affects only the exploratory separate-state condition; the shared-state Adam pairs (both seeds, r128) are unaffected.
  4. **Final r128 update:** use the resumed run; its r65–80 vs the archived r65–80 (same r64 state) is another same-state replicate reference.
  5. The resumed run's r80 write (≈ 05Z) is staggered by hand against soap-HR-s1's r80 write per the 20:41Z rule.

## 2026-12-11 00:25Z — muon-HRsep-s0 r32 write failed with no other write in flight; failed writes no longer kill runs (try_save_ckpt)
- **Events.**
  - 23:24Z soap-HRsep-s1 r32 write failed (iostream error); process hung in CUDA teardown; cancelled 23:40Z. archive7 verified (`A-soap-HRsep-s1-attempt2-r32`, r1–32); partial (116 GB) deleted; fresh restart.
  - 23:57Z muon-HRsep-s0 r32 write (28 GB) failed with the same error **while no other study write was in flight** (5 jobs running, none checkpointing). The 20:41Z concurrency rule therefore does not explain every failure: nas5 also fails single writes. archive8 verified (`A-muon-HRsep-s0-attempt2-r32`); partial (26 GB) deleted.
  - Six write failures since 10 Dec 00:17Z, plus one hang. Each failure killed its job and lost every round since the last committed checkpoint (up to 32 rounds, ≈ 5–8 GPU-hours each).
- **Decision: code change `try_save_ckpt` (run.py, sha 79820a5).** A failed checkpoint write is caught (OSError/RuntimeError), the partial `ckpt.tmp<pid>` is removed, the last committed checkpoint is kept (restored from `ckpt.old` if the failure hit between the two renames), a `"plan": "failed"` record goes to ckpt_log.jsonl, and training continues, exactly like the existing guard 'skip'. A save only reads training state, so the trajectory is unchanged. Tested: new test with injected `torch.save` failures (opt.pt, optR.pt) and a rename failure × 4 optimizers: committed checkpoint intact, no partial left, continued trajectory bit-equal to uninterrupted, kept checkpoint resumes bit-equal; full CPU suite 91/91 (cpu-tests9). A write that *hangs* is not covered.
- **Jobs moved to the new code (00:23Z), none mid-write:** adam-HRsep-s1 (resume r64; lost r65–66 of this attempt, ≈ 30 min), soap-HRsep-s1 (fresh; lost r1–2, ≈ 35 min), muon-HRsep-s1 (resume r16; was still starting), muon-HRsep-s0 (resume r16; was pending, its 01:15Z delay dropped since a failed write now costs little). The truncated rounds re-run from the same state; they are third attempts of rounds already archived, so no unique result is lost.
- **Not moved:** muon-HR-s1 (r111, ckpt r96; r112 write imminent, then r128 DONE) and soap-HR-s1 (r63, ckpt r48; moving would lose r49–63 ≈ 3 h). They keep the old crash-on-failure path; their writes stay staggered by hand.
- **Escalation (owner):** nas5 now fails single checkpoint writes; staggering alone is not sufficient. No owner action is needed to continue; reported as context for Phase B–D storage planning.
- **Intermediate report:** muon-HRsep-s0 uses the longer of its archives (r32) and the resumed run at the cutoff; soap-HRsep-s1 uses attempt 1 (r96); adam-HRsep-s1 uses the r80 archive (DECISIONS 23:25Z). All flagged.

## 2026-12-11 07:05Z — Intermediate report delivered
- Cutoff 06:45Z (rule set 05:40Z: muon-HR-s1 DONE or 06:45Z); export6 06:47Z; validity substitutes as pre-registered (13:50Z, 20:15Z, 23:25Z on 10 Dec).
- Review process per amendment 3: three independent subagent reviews (claims check, comprehension, edit) → rewrite → second read and headline recomputation → fixes → Markdown render check. Records in reports/intermediate/review-round3/ and review-round4/.
- Reporting rule adopted in the report (Section 2.5): a single-seed effect is "beyond noise" only if larger than the same-seed repeat's gap for the same measure and horizon; round-bootstrap intervals are shown but not used to judge effects (the repeat's own interval excludes zero).
- Delivered: commit 77ce934, annotated tag study03-intermediate-report-2026-12-11 (pushed). The final r128 update will be a new version; the tag preserves this one.

## 2026-12-11 19:50Z — intermediate report refreshed in place (owner request)
- Owner asked (≈19:35Z) to rebuild the report in place with current data within one hour, stating the refresh time, rather than keeping a separate copy.
- export7 (read-only) → build → report.md updated; data cutoff 19:37Z. validity.json: substitutes removed, because every new attempt now has ≥ the archived attempt's rounds (Adam HRsep s1 127 > 80; SOAP HR s1 95 > 80; SOAP HRsep s1 96 = 96). This follows the same rule (use the attempt with more valid rounds; live attempt on ties, as it will reach r128).
- The tag study03-intermediate-report-2026-12-11 is not moved (no force-push of tags); it preserves the first version.
- Noise rule change in the report: puzzle training effects are no longer called "far beyond noise", because the SOAP HRsep s1 restart differs from its first attempt by up to 26.9 points of puzzle training success. To check before the final update: config/code/data identity of the two attempts.
- 19:55Z: checked. The two SOAP HRsep s1 attempts have identical run_start configuration (only git_sha, host, job and code hash differ) and identical schedule.json, and round 1 is identical (math 5.47%, puzzles 2.34%). The code diff df74617→79820a5 touches only checkpoint saving. Conclusion: the up-to-26.9-point puzzle divergence is GPU nondeterminism. Report item 8 updated.

## 2026-12-11 ≈21:00Z — Muon collapse log check (owner request), added to the report
- Post hoc, exploratory, no new compute: build/muon_collapse.py on export7. Findings:
  - Muon's math update is the same size with and without a math gradient (0.97–1.00), against 0.82–0.89 for Adam and SOAP.
  - Muon answers lengthen in rounds 17–32, before the zero-gradient share rises.
  - The zero-gradient share does not predict later truncation. Truncation weakly predicts a later zero-gradient share, but the same holds for Adam and SOAP.
- Report: Section 6.1 Table 10a and interpretation; Summary item 3; Section 9; Appendix D command. Framed as consistent-with, not causal. Testing the cause needs new runs (lower Muon LR; skip updates without a math gradient), which are not scheduled.

## 2026-12-12 ≈10:05Z — Report second refresh after SOAP complete
- Trigger: soap-HR-s1 DONE (09:53Z) completed Adam and SOAP. One export (export8) and one rebuild, as decided at 05:01Z.
- validity.json: export → boi-A-export8; no substitutes; Muon HRsep rounds after the r96 checkpoint are kept (live runs; flagged in Section 3).
- Muon collapse check rerun on export8. The earlier "truncation weakly predicts later zero-gradient share" lead disappears for Muon (−0.12 to +0.22); text changed to "neither lead is specific to Muon". The conclusion is unchanged (correlational, needs new runs).
- One subagent numbers check against build/out; all its findings applied. No full three-reviewer round.

## 2026-12-12 ≈14:05Z — muon-HRsep-s0 cancelled after r112 checkpoint and resubmitted (wall time)

- r112 evaluation took 7873 s (2.2 h); the full r112 checkpoint (fp32 weights and optimizer state) was written at 14:02:32Z (172 s, 449 GB free).
- Forecast for the old job 11469536: 16 rounds at ≈ 21.7 min (5.8 h) → r128 ≈ 19:50Z; final evaluation 1.8–3 h → end ≈ 21:40–22:50Z (central ≈ 22:00Z) against the limit at ≈ 22:28Z. Above the 21:45Z threshold set at 10:40Z. A timeout during the final evaluation would go back to r112 and lose 16 rounds (≈ 6 h).
- Action: scancel 11469536 at 14:03:59Z (r113 in progress, not committed); `ae submit boi-A-muon-HRsep-s0` → job 11487156 (sha d448a7d; no change in code/, the recipe or config since 79820a5). It resumes from the r112 checkpoint via load_ckpt; jl_truncate trims logs to r112. No BF16 resume; no optimizer reset.
- Fairness: same resume path as earlier resumed runs. The partial r113 rollout is discarded and redrawn; this is the same as any resume.

## 2026-12-13 ≈00:47Z — Phases C and D cancelled (owner)
- Owner, in chat: "Cancel phases C and D." Recorded verbatim in OWNER-INSTRUCTIONS and as PROJECT amendment A4.
- State at the time: all 19 Phase A runs complete; export9 finished; no C or D job running or pending. Phase D cap
  pilots (math, math2, puzzle) finished earlier and stay as records; nothing deleted.
- Effect: remaining work = Phase A final report update, then Phase B (forecast to the owner before primary training).
  Checklist items "B–D" now read "B".

## 2026-12-13 ≈01:10Z — Report final Phase A refresh (export9)
- export9 (job 11491879, sha f2a2fc4) rsynced to artifacts/results/boi-A-export9/ (untracked). Both Muon separate-state runs have rounds 1–128 once each and evaluations at 16…128 (s0 resume left no duplicate or gap).
- Rebuild: make_all (data checks 2, both SGD), test_analysis 11/11, muon_collapse. Only Muon separate-state rows and dependent totals changed.
- Report: cutoff 13 Dec 00:45Z; headline horizon stays rounds 1–96 (comparability across versions), with 1–128 added where it differs. Muon intervention r1–128: −10.17 (about twice the noise) and −9.18 (a little larger); residual −3.12 / −2.39 (within).
- Muon collapse check: pooled update ratio of the separate-state runs fell to 0.87 / 0.92 (overlaps Adam/SOAP 0.82–0.89) because zero-gradient steps concentrate late; per-block ratios stay 0.97–1.07 (Adam/SOAP 0.71–0.98). Report now states the per-block ratio as the fair comparison and gives both.
- Appendix B gains a separate-state round-128 panel column (all within panel noise). Scope text: Phases C and D cancelled.
- Subagent numbers check launched; fixes follow.
- ≈01:20Z: subagent numbers check found no wrong numbers or noise labels; 8 wording/stale points fixed (seed-0 r113–128 has one correct math answer, 0.05%; refresh note gives both seeds' new rounds; "ran in two jobs" → last part ran in a new job (the run had 5 run starts in total); stale table header and Section 9 bullet; noise summary scoped, Muon block gaps up to 18.4 points named as collapse; seed order; 1,500–1,700 tokens).

## 2026-12-13 ≈14:50Z — Owner answers on Phase B and the report (PROJECT A5)
- Phase B: 80 rounds, no other modification; SGD out; no more storage ("try any other methods"); report headline → rounds 1–128.
- Checked: LR is constant (optim.py "The scheduler is a constant learning rate"); schedule.py builds 16 passes of 8 rounds,
  so rounds 1–80 are passes 0–9 unchanged; `--rounds 80` stops the loop at 80 and evaluations fall at 16…80.
  Panel stays at r64 (PANEL_ROUNDS = (64, 128); r128 is not reached).
- Bug to fix before freeze: run.py checkpoint block uses `if r < S.ROUNDS` (global 128); with `--rounds 80` it would
  write a pointless checkpoint at r80 just before completion. Change to `r < a.rounds`.
- Storage facts: Phase A checkpoint sizes from logged store sizes + 6.9 GB fp32 weights — Adam H 21, HR 42, HRsep 43;
  Muon H 15, HR 24, HRsep 28; SOAP H 55, HR 62, HRsep 126 GB. 19 Phase B runs ≈ 850 GB (SOAP ≈ 490), plus one
  in-flight copy for an atomic write. Next: measure node-local disk on GPU nodes (size, persistence across jobs).

## 2026-12-13 ≈15:30Z — Report headline moved to rounds 1–128 (owner A5)
- Rewrite by a subagent (report.md only; 27+/23−); committed by the harness autocommit at the check28 submit (b550900, `--allow-dirty`), before the numbers check finished — the check then found no errors.
- Independent numbers check (second subagent): all numbers, signs, seed order and noise labels match contrasts.md (common max = R 128), heldout_paired.md and blocks.md; no 1–96 claim is false at 1–128. Applied its optional fixes: round-interval example now uses the 1–128 repeat gap (4.85, interval 3.74 to 6.24); "data cutoff" → "data cutoff of the first version"; removed a build file name from the Table 10a caption; the 1–96 comparison in item 7 and Section 7 now names Adam seed 1 (+6.82) as well as SOAP seed 0 (+5.59).
- Substantive changes vs the 1–96 headline: SOAP seed 0 separate − shared is within the noise at 1–128 (+4.83 vs gap 4.85; was +5.59, a little larger, at 1–96); Muon seed 0 separate − shared is about twice the noise (−10.17); held-out math at round 128 is beyond noise for Adam s0 (+8.7), SOAP s0 (+7.0), SOAP s1 (+5.0). Interference labels unchanged.

## 2026-12-13 ≈16:00–18:20Z — Local-first checkpoint code (A5 storage) and its review
- Code: boi/ckptstore.py (new) + run.py flags --local-root, --nfs-copy {direct,every,handover}, --stop-margin-min,
  --allow-fresh-restart. Defaults (direct, no local root, no planned stop) keep the Phase A path; differences on that
  path: a lineage log (ckpt_lineage.jsonl), start-up removal of partial ckpt.tmp*/ckpt.copy* folders, ckpt.old recovery,
  and an ABORT (exit 75) instead of a silent restart from round 0 when a run has logged rounds but no usable checkpoint.
- Independent code review (subagent) found 5 must-fix bugs, all fixed: (1) a preemption in handover mode deleted the
  only NFS copy → no deletion on preemption or planned-stop rounds; (2) a failed handover still requeued to any node →
  exit 75 without requeue (orchestrator resubmits on that node); (3) silent restart from 0 → abort unless the owner
  allows it; ckpt.old restored; (4) a stale higher-round local copy from an abandoned branch could win → lineage chain
  (uuid/parent per save; resume records re-anchor); off-lineage copies rejected and deleted; (5) NFS overfill → start-up
  cleanup of partial copies, reservations claimed under an O_EXCL lock. Also: timing maxima seeded from earlier jobs,
  retry of the copy at a planned stop in both modes, warning when the job end time is unknown.
- cpu-tests10 (pre-fix code): 32 passed, 1 failed (a wrong expectation in my own test_stop_needed: 3,000 s > 1.5 × 1,800 s).
  Resume from an NFS copy on "another node" equals an uninterrupted run for SGD/Adam/SOAP/Muon and for separate state.
  cpu-tests11 runs the fixed code and new tests (lineage, recovery, cleanup, lock, end-time parsing).

## 2026-12-13 ≈23:35Z — Phase B checkpoint storage method adopted (owner A5 answer 3)
- **Decision.** Phase B uses local-first checkpoints (`--local-root /scratch/$USER/boi`). Each run has an NFS copy policy:
  - `every` for the 7 small runs: Adam H, H repeat, HR; Muon H, HR. About 225 GB stand on NFS.
  - `handover` for the 12 others: every SOAP run, plus Adam/Muon HRsep. One copy at a time goes to NFS at a planned stop.
  - Every run gets a planned stop before walltime (`--stop-margin-min 14 --nfs-gbps 0.05`).
- Phase A memory requests per run are kept (SOAP HRsep 360G).
- **Why.** The owner cannot supply more than 500 GB of NFS. The 19 runs need ≈850 GB of checkpoints. Node-local NVMe has 2.9–6.5 TB free.
- **Evidence.** CPU suite 113/113. GPU tests `boi-ckpttest-every` and `boi-ckpttest-handover3` pass every criterion (see `inv/phaseB-checkpoint-storage-2026-12-13.md`, section Verification).
- **Numerics.** Training numerics are unchanged. Checkpoint content and resume are the same as Phase A; only the storage place and timing differ.
- **Code freeze.** Two more items close the freeze; neither changes training numerics. Proof of the full sync check on GPU (`boi-synccheck`) is pending.
  - A full vLLM sync check at each job start, which aborts on mismatch.
  - A SOAP eigh fp64 fallback, used only when fp32 fails, and logged.
- **Residual risk.** A run interrupted without notice after it moved node finds no checkpoint. It aborts with exit 75 rather than restart silently. I then resubmit it on its last node or decide.

## 2026-12-13 23:38Z — Phase B code freeze at 45091fb
- `boi-synccheck` passed on GPU: the full vLLM sync check compared 226 of 226 vLLM tensors, and all 226 are bit-equal. Nothing is unmapped (310 trainer tensors − 84 by q/k/v and gate/up fusion = 226).
- With cpu-tests14 (113/113) and the storage GPU tests, the code-freeze list is complete.
- Phase B runs use 45091fb or a later commit that changes only recipes and records. Any change under `code/` needs a new CPU test run and an entry here.

## 2026-12-13 ≈23:55Z — Phase B screening plan and wave size
- **Rule (unchanged from Phase A).** 64 draws per item, stopping at the 6th success. An item is eligible when it has 64 scored draws and k ≤ 5. The target is 11/11/11/11/10/10 items for k = 0–5, per split and task. Thinking is on and the cap is 30,720.
- **Candidates** (`boi-B-screen-count`, roles train + heldout):

  | Pool | Train | Held-out | Total |
  |---|---|---|---|
  | Omni-MATH | 769 | 1,035 | 1,804 |
  | AIME/expansion (`math_ext1`) | 463 | 466 | 929 |
  | Puzzles at the B levels, wave 1 | 597 | 623 | 1,220 |
  | Puzzles at the B levels, wave 2 | 583 | 572 | 1,155 |

- **Expected yield** (B cap pilots, beta-binomial predictive, Jeffreys prior):
  - Math: 35.5% of items eligible; the k = 5 bin, the scarcest, holds 2.2%. That gives ≈17 train / 23 held-out items for 10 slots.
  - Puzzles: 51% eligible; k = 5 holds 3.5%. Wave 1 gives ≈21 / 22 for 10 slots.
- **Expected cost** (800 tok/s; stop rule simulated on the pilot items):
  - Math: 36.7 draws and 660k tokens per item, ≈0.23 GPU-h per item.
  - Puzzles: 47.2 draws and 395k tokens per item, ≈0.14 GPU-h per item.
- **Plan.**
  - Wave M: all 1,804 Omni-MATH items in 24 shards on `preempt` (≈75 items, ≈17 h each; limit 36 h).
  - Wave P1: puzzle wave 1, 1,220 items in 8 shards on `general` (≈150 items, ≈21 h each; limit 40 h).
  - Total ≈580 GPU-h on 32 GPUs, ≈18–24 h wall time.
  - The math expansion set and puzzle wave 2 are screened only for a bin that is short, the same rule as Phase A.
- **Execution changes from Phase A** (no effect on draws or grading):
  - `--batch-items 8`, so a preemption loses at most one batch;
  - more shards;
  - `preempt` for math.
- Draw seeds are per item and draw, as in Phase A.
- **Canary.** Math shard 0 and puzzle shard 0 go first. The other 30 follow after both log the effective config and start generating.
- **After the screen.** Run the grader audit of zero-success items, as in Phase A, then `boi.select --phase B`. Phase B primary recipes are written after that.

## 2026-12-14 ≈06:10Z — Phase B screen: puzzle forecast update; math shards move to general as puzzle shards end

- **Forecast update (puzzle wave 1).** At 520 of 1,220 items (43%), the sum of projected shard times is ≈112 GPU-h, against 167 forecast (−33%). Projected shard times are 8.5–18 h, against ≈21 h planned. The rate rose after slow early batches (5–7 items/h at 2 batches, 8–18 items/h now). The projection can still move either way.
- **Math shards move to general.** All 24 math shards are still PENDING on `preempt` (≈780 jobs pending there; Slurm gives no start estimate). The general quota (8 GPUs) frees as puzzle shards end.
  - At each puzzle-shard DONE: harvest it and check its bins and unparsed rate. Then cancel one math shard on `preempt` and submit its copy `boi-B-mascr-gNN` on `general`.
  - Move only a shard that never started: Slurm state PENDING and no `batch*` files in its output. One writer per shard.
  - Move from shard 23 downward. `preempt` serves shard 00 first, so the shards most likely to start there stay.
  - The copies differ only in `part=general`: same command, same output directory, same draw seeds. A move does not change draws or grading.

## 2026-12-14 ≈11:05Z — Phase B puzzle wave 1 complete; held-out k = 5 short; screen wave 2, held-out role only

- **Result of wave 1** (8 shards, 1,220 items, 79.5 GPU-h by `sacct` Elapsed; 0.065 GPU-h per item). Unparsed answers 1.1–1.4% per shard; truncation 0.16–0.45%.

  | Split | k=0 | k=1 | k=2 | k=3 | k=4 | k=5 | Eligible |
  |---|---|---|---|---|---|---|---|
  | train | 189 | 59 | 34 | 32 | 20 | 12 | 346 |
  | held-out | 214 | 42 | 23 | 16 | 16 | **8** | 319 |
  | target | 11 | 11 | 11 | 11 | 10 | 10 | 64 |

  Every train bin is full. Held-out k = 5 has 8 of 10. (k = 0 counts are before the grader audit; it can only lower them, and they have ≥ 189 spare.)
- **Decision.** Follow the pre-registered scarce-bin rule (`boi.select` docstring; DECISIONS 2026-12-07): first expand the candidate pool, and move slots to a neighbour bin only if the bin is still short. Screen puzzle wave 2 for the **held-out role only** (572 items). Train is full, so screening train wave 2 cannot be justified by the rule.
- **Effect on selection.** `boi.select` reads every `shard*.jsonl` under the puzzle screen directory, so wave-2 held-out items join all held-out bins, not only k = 5. Selection stays outcome-blind (it uses only k and a seeded family round-robin), so this is allowed. I record it because it changes which held-out items fill the other bins.
- **Execution.** 4 shards (`boi-B-puscr-w2h-00` … `03`), ≈143 items each, on `general`, batch-items 8, limit 24 h. Same levels, draws, stop rule and seeds scheme as wave 1. The jobs pend until a general slot frees (all 8 run math shards now). While they pend, the move of math shards from `preempt` pauses: freed slots go to these 4 first.
- **Forecast.** 572 × 0.065 ≈ 37 GPU-h (best ≈30, worst 4 × 24 = 96). Expected held-out k = 5 yield: 8 / 623 ≈ 1.3%, so ≈7 items; the 2 missing are likely to fill. If not, the neighbour-bin move applies and is recorded by `boi.select`.

## 2026-12-14 ≈15:15Z — move wave-2 held-out puzzle shards from general to preempt

- Evidence: preempt started 14 math shards (02–15) between 13:24Z and 14:55Z, on B300, A100, L40/L40S and A6000 GPUs. The 4 wave-2 jobs (11509146, 11509229–31) are PENDING on general with QOSMaxGRESPerUser; general stays full with 8 math shards for ≈15–22 h more.
- Decision: cancel the 4 never-started general jobs (PENDING, no node, Start Unknown) and submit preempt copies `boi-B-puscr-w2h-p00..p03` (only `part=` differs). One writer per shard: cancel first.
- Fairness: same command, seeds and output directory; GPU type and preemption change wall time only. A preempted shard resumes from finished items with `--rerun`.

## 2026-12-14 ≈17:15Z — math screen re-forecast (L40-class shards +30%)

- Evidence (general L40/L40S shards, minutes per 8-item batch): g16 121, 208; g18 223, open > 235; g19 62, 106, open > 240; g20 123, 140, open > 206; g21 195, 186; g22 161, 242. Mean ≈ 180–200 min → ≈28–31 h per 75-item shard (was ≈22 h). All GPUs at 100% and 280–300 W: slow, not hung.
- Preempt L40/A6000 shards 03, 07, 09, 10, 11, 14, 15 started 14:10–14:55Z and have no batch line after 2.2–3 h, consistent with the same rate.
- Forecast: math screen ends ≈15 Dec 18Z–16 Dec 00Z (was ≈15 Dec 13Z) if no preemption. B300 shards end ≈3 h after start; A100 ≈15–20 h.
- No change of plan. A shard that hits the 36-h limit is resumed with `--rerun` (finished items are kept; g18 is the most likely). No split or duplicate of a running shard: one writer per shard.

## 2026-12-15 ≈02:35Z — stop puzzle wave 2 (held-out k = 5 filled); give its general GPUs to the math screen

- **Evidence.** Wave-2 shard 3 (`boi-B-puscr-w2h-p03`, 143 held-out items) COMPLETED: unparsed 1.52%, truncated 0.36%. Its eligible held-out k = 0–5: 42/12/4/7/6/4. Held-out pool with wave 1: 256/54/27/23/22/**12**. Every held-out bin now meets its target (11/11/11/11/10/10); k = 5 has 12 of 10. Train bins were already full (wave 1).
- **Why wave 2 ran.** Only to fill held-out k = 5 (DECISIONS ≈11:05Z, pre-registered scarce-bin rule: expand the pool first). That purpose is met.
- **Decision.** Cancel the remaining wave-2 jobs: `boi-B-puscr-w2h-00` (general, 16/143), `boi-B-puscr-w2h-01` (general, 32/143), `boi-B-puscr-w2h-p02` (preempt, PENDING, 16/143 saved). Move math 07 and 08 from preempt to the two freed general GPUs (cancel first; `boi-B-mascr-g07`, `g08`).
- **Why.** The math screen is the critical path (5 math shards wait on a closed preempt partition). Finishing wave 2 would hold 2 general GPUs for ≈8–9 h more and need a third slot for p02, with no change to any bin's ability to meet its target.
- **Validity.** Items enter shards by position (`i % nshards` over the wave-2 list), not by outcome. Completed items in the partial shards stay in the pool (each has its full 64 draws); an item's presence depends on its position, not on its k. Selection within a bin stays seeded and outcome-blind. The stop is triggered by bin counts, which is the stated end condition of the pool-expansion rule, not by any training or held-out evaluation outcome.
- **Risk.** Held-out k = 5 has a margin of 2. If the grader audit or quality rules remove > 2 of its items, the neighbour rule fills the gap from k = 4 (22 eligible) and records the move.

## 2026-12-15 ≈06:15Z — math 15 preempted; add it to the move order (last)

- **Evidence.** Slurm preempted `boi-B-mascr-15` (job 11504281) at 05:57Z on babel-u9-28 ("CANCELLED … DUE TO PREEMPTION"; runner logged "USR1 … this is PREEMPTION"). Slurm requeued it: PENDING, no node, expected start 17 Dec 07:45Z. 32/75 items are saved; the partial fourth batch (≈1.8 h of GPU time) is lost.
- **Decision.** Move order for the next free general GPUs becomes math 09, 14, 01, 15. The recipe `boi-B-mascr-g15` (same command, same output directory) already exists.
- **Why this order.** 09, 14 and 01 each have 8/75 saved; 15 has 32/75. Starting the shards with the most work left first shortens the time to finish all shards.
- **Validity.** Unchanged: the partition and GPU type do not change the command, seeds or item set; saved items carry over.

## 2026-12-15 ≈10:50Z — math bin check at 10 shards: no pool expansion yet

- **Evidence.** 10 of 24 math shards done (00, 02, 04, 05, 06, 12, 13, g17, g22, g23). Eligible items (n = 64, k ≤ 5), k = 0–5:

  | Split | Count | Linear projection to 24 shards | Target |
  |---|---|---|---|
  | held-out | 108/24/12/12/13/6 | 259/58/29/29/31/14 | 11/11/11/11/10/10 |
  | train | 90/19/5/10/10/4 | 216/46/12/24/24/9.6 | 11/11/11/11/10/10 |

- **Decision.** No bin is short yet. Do not screen the math expansion set now. Train k = 5 is projected at 9.6 of 10, so it is the one bin at risk.
- **Why.** The pre-registered rule (DECISIONS 2026-12-13 ≈23:55Z) screens the expansion set only for a bin that is short. A projection of 9.6 from 4 items is within noise of the target. Starting expansion now would also compete for GPUs with the 4 math shards that still wait (01, 14, 15 on preempt; 09 just moved).
- **Trigger and plan.** If the final tally leaves any bin below target, screen `math_ext1` for the short split only (train: 463 items). Expected train k = 5 yield ≈1.25% (4 of ≈320 train items so far) → ≈6 items. Cost at L40S speed ≈0.34 GPU-h per item → ≈155 GPU-h for all 463, ≈8 h on 20 GPUs. Earlier start: once no math shard is waiting and a general GPU frees, re-run this check; if train k = 5 is then projected < 10, start the train-only expansion on the idle GPUs.
- **Validity.** Pool size decisions use only bin counts, never item identities or training outcomes. Selection within bins stays seeded and outcome-blind.
- **Addendum ≈12:45Z.** Prepared, not submitted: `boi-B-mascr-x1t-00` … `-15` (train role only, 16 shards of ≈29 items over the 463 train items of `math_ext1`; general; 24 h limit; batch-items 8). Output goes to `phaseB/screen/math/math_ext1/`; `boi.select` reads it through its recursive search, the same as Phase A. `boi.summarize` reads only its own directory, so the main shard summaries stay separate. Candidate file verified on Babel: train 463, held-out 466.

## 2026-12-15 ≈14:00Z — bin re-check triggered: submit the train-only math expansion

- **Trigger (pre-registered ≈10:50Z).** No math shard waits, and a general GPU is free (g16 DONE 13:56Z).
- **Evidence.** 14 of 24 shards done; 436 train items screened of 769. Eligible items (n = 64, k ≤ 5), k = 0–5:

  | Split | Count | Projection by shards (×24/14) | Projection by items (×769/436) | Target |
  |---|---|---|---|---|
  | held-out | 156/32/19/16/15/10 | 267/55/33/27/26/17 | — | 11/11/11/11/10/10 |
  | train | 125/24/6/13/10/5 | 214/41/10.3/22/17/8.6 | k=2 10.6, k=5 8.8 | 11/11/11/11/10/10 |

- **Decision.** Train k = 5 and train k = 2 are projected short. Submit `boi-B-mascr-x1t-00` … `-15` now (train role of `math_ext1`, 463 items). Held-out is not screened: every held-out bin is projected full (held-out k = 5 already has 10).
- **Why now.** The rule screens the expansion set for a bin that is short. Waiting for the final tally would leave the free GPUs idle and add ≈1 day at the end. The jobs queue under the 8-GPU cap and start only as GPUs free, so they never delay a main shard (none waits).
- **Stop rule.** If the final tally (main + expansion) fills every train bin, cancel the expansion shards that have not started; items already finished stay in the pool, as with puzzle wave 2. Shards are position-based, so which items exist does not depend on their outcomes.
- **Forecast.** ≈0.34 GPU-h per item on L40S → ≈155 GPU-h. Expected yield: train k = 5 ≈1.15% of 463 ≈ 5 items; train k = 2 ≈1.4% ≈ 6 items. Expected totals after both pools: k = 5 ≈14, k = 2 ≈16.
- **Storage.** 16 worktrees ≈7 GB on Babel /home (41 GB free).

## 2026-12-15 ≈22:00Z — owner: cluster goes offline at 22:00 EST (03:00Z 16 Dec); halt all experiments, copy all data and logs to the laptop, write the final report

- **Owner instruction (chat, verbatim).** "The cluster will be going offline at 10PM tonight. Please halt all experiments now, and write the final report based on the instructions and writing pedagogy as given earlier. Ensure that all data and logs have been ported over to this laptop such that we can run analyses offline."
- **Halt.** Cancelled at ≈22:00Z: g01, g07, g08, g09, g14, g15, math 00 (pending requeue of a finished shard), x1t-01 … x1t-15. Math 10 (preempt) was kept as the only access path to `/data/user_data` (not mounted on the login node) until the copy was verified, then cancelled at ≈23:45Z. No study job remains in Slurm (`squeue` empty, 23:46Z).
- **Phase B ends at screening.** No Phase B training ran. Final screening state: puzzle screen complete; math main screen 17 of 24 shards complete, 7 partial (1,590 of 1,804 train + held-out candidates screened); train-only expansion 1 of 16 shards complete, 1 partial (53 of 463 items). Items in partial shards are complete items (each item is saved only after its draws finish); the open batch of each cancelled shard is lost.
- **Copy.** `artifacts/babel-export/` (git-excluded), 1.9 GB: the study data folder without `cache/` (19 GB model download cache) and `venv/` (750 MB; package list kept in `venv-freeze.txt`), and the harness runtime without `code/` (27 GB of per-job worktrees identical to git commits). Verified by file list and byte size against the cluster (23:40Z): every file present with equal size, except 476 terminfo files of the bundled Python toolchain that collide on the case-insensitive laptop disk (not needed). Manifest: `artifacts/EXPORT.md`.
- **Not copied because not on disk:** Phase A model and optimizer checkpoints (deleted earlier under the 500 GB limit). Training cannot be resumed offline; every logged analysis can be rerun.
- **Reviews.** Hourly reviews and the job watcher stopped (cron deleted, watcher stopped).

## 2026-12-18 ≈02:45Z — owner: delete Babel home and data folders (cluster back; no experiments restarted)
Owner, verbatim: "Please submit jobs to efficiently delete the following — From /home/vineethb 1. research/* 2. ae-pdc/
3. ae 4. ae-qis 5. tmp/ 6. projects/ From /data/user_data/vineethb, 1. research/*"
Before deletion: a git scan of 703 checkouts found work that existed only on Babel. The old `main` of the
`projects/qwen-interference-study` clone has 555 commits (to 2026-11-15) with no common history with GitHub `main`,
and none of it is on the laptop. Also: `Discrete-Critics` branch `inv/v1rec` (1 commit), `OGPO-discrete-critics` branch
`discrete-critic-inv/dc-advrb` (2 commits), 2 untracked `bitwise_storefix.py` in `ae-pdc/run/storefix/{new,old}`.
These were saved as git bundles plus copies, checksums matched, in `artifacts/babel-export/home-git-bundles/` (git-excluded)
and in `~/cleanup-logs/bundles` on Babel. All other hits were stale remote refs or modified `MUJOCO_LOG.TXT` files.
This study's data and harness results were already copied (EXPORT.md). Other studies' results in `ae-pdc`, `ae` and `ae-qis`
were not copied; the owner ordered their deletion knowing their sizes.
Method: CPU-only batch jobs (preempt_cpu_qos, requeue) run `~/cleanup-logs/delete.sh`. Path guard: only under the two
roots; no symlink following; one file system; read-only folders made writable first. Tested on a dummy tree. Logs in
`~/cleanup-logs/`. Consequence: the study's remote harness root and clone are gone; `ae-run` needs `ae setup` before reuse.

**Outcome (2026-12-18).** Jobs 11541087, 11541088 and 11541089 completed; all targets deleted, none refused. Home: 7.1 GB used of 100 GB. On the owner's order ("Delete cleanup logs"), `~/cleanup-logs` (deletion script, job logs, bundle copies) was then deleted from Babel. The only copy of the bundles is now `artifacts/babel-export/home-git-bundles/` on the laptop.

**2026-12-18 — owner: delete every git-ignored file in the laptop repository.** The owner chose this after being told it held the only copies of the Study 03 data. `git clean -fdX` removed 303 paths, about 2.3 GB. These are now gone everywhere: the Phase A raw data and git bundles (`artifacts/babel-export/`); the run results (`artifacts/results/`); STATE, FINDINGS, IMPLEMENTATION-LOG and LEDGER; reviews, log and `inv/`; the local W&B copies of Studies 01–02; `config.sh`, `harness/mx/_deploycfg.py` and `.claude/settings.local.json`. Consequence: the report figures and tables can no longer be rebuilt from this repository. The committed report, figures, CHECKLIST and DECISIONS remain.
