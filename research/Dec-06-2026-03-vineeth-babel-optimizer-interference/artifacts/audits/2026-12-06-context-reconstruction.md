# Context reconstruction for study Dec-06-2026-03 (read-only review, 2026-12-06)

Scope: the paper draft, the reports and records of the two earlier optimizer studies, and the code of one actual
run, traced end to end. Nothing outside this file was changed. Paths are relative to the repository root unless
they start with `/` or `../`. "Study 01" means `research/Nov-22-2026-01-vineeth-modal-optimizer-interference`;
"study 02" means `research/Nov-23-2026-02-vineeth-modal-interference-r128`. The traced run is `s01-h-s2`, which is
hard math alone, seed 2, rounds 1–64 (`artifacts/results/s01-h-s2-x64/` of study 01).

---

## A. The square-root prediction (paper, Section 4)

Source: `context/deep-rl-project-not-final.pdf`, pages 4–5 (text extracted with `pdftotext -layout`).

**Setting.** Hard math (H) and puzzles (P) share one Adam state. The second moment accumulates
(g_H + g_P)² = g_H² + g_P² + 2 g_H ⊙ g_P. Summed over weights, the cross term is bounded by
|Σ_i 2 g_H,i g_P,i| ≤ |cos(g_H, g_P)| (‖g_H‖² + ‖g_P‖²). When the gradients are nearly orthogonal and their cosine
changes sign, the cross term averages out, so v ≈ v_H + v_P.

**Split of the update.** The momentum is linear in the gradients, so the update splits exactly into a hard part
u_H = −η m̂_H / (√v̂ + ε) and a puzzle part. Define the hard share s = Σ_i v_H,i / Σ_i (v_H,i + v_P,i).
If v_H,i = s·v_i in every weight and ε is negligible, then √v̂_i = √(v̂_H,i / s) and
u_H,i = √s · (−η m̂_H,i / √v̂_H,i). The bracket is the update of a state that holds only hard-math gradients. Bias
correction scales v_H and v_P by the same factor and leaves s unchanged.

**Equation (1), the square-root law:** ‖u_H^shared‖ ≈ √s · ‖u_H^alone‖.

**Assumptions (paper's numbering).**

| # | Assumption | Evidence given |
|---|---|---|
| i | Cross term negligible | −0.06% to +0.09% of the second moment in every shared-state run |
| ii | Share similar across weights | Violated in part; it explains the offset with easy puzzles (Sec. 5.2) |
| iii | ε negligible | ε = 1e-8, three orders below a typical per-weight gradient ‖g_H‖/√d ≈ 1.1e-5 |
| iv | Same hard-math gradient statistics alone and in the mix | Holds only on average, so the law is tested on 8-round blocks |
| v | Memory longer than the run | β2 = 0.999 remembers about 1,000 steps; 64 rounds = 256 steps |

**Equation (2), frequency × magnitude.** If H has a gradient on a fraction f_H of steps with squared norm G_H², and
P on f_P with G_P², then s ≈ f_H G_H² / (f_H G_H² + f_P G_P²).

| Quantity | Value (medians) |
|---|---|
| f_H, G_H | 0.38, 0.46 |
| f_P, G_P | 0.83, 2.9 |
| s before clipping | ≈ 1.1%, predicted step ratio √s ≈ 0.10 |
| s after clipping (clip shrinks puzzle-only steps) | ≈ 2.5%, √s ≈ 0.16 |
| Puzzles keep | √(1 − s) ≈ 0.99 of their step |

**How it held (Sec. 5.1–5.2).** Measured block ratio with a shared state: 0.13–0.38 in every block of every seed;
per-gradient ratio 0.21–0.26. Hard-math gradient norm before clipping 0.44–0.49 against 2.63–3.26 for puzzles;
hard gradients on 36–41% of steps against 82–84%. Across predicted cuts 0.05–0.55, the measured block ratio was
within a factor of two of √s in 87 of 90 shared-state blocks. The law underpredicts the step with easy puzzles
(measured/predicted 1.27–1.60 per run), is close with hard puzzles (1.06–1.15) and related math (0.94). With
separate states (s = 1) the block ratio was 0.72–1.34 over 48 blocks. Section 7 adds a corollary: with equal
frequencies and a 33× squared-norm gap (Wu et al.), the small task keeps √(1/34) ≈ 0.17 of its step; GradNorm-style
equal norms would still leave s = f_H/(f_H + f_P) ≈ 31%, a step of about 0.56.

**How the code measures s.** `src/ri/grpo.py:251-256, 316-329`: the share is built from the *global* squared norms
of each task's gradient after clipping, in two forms: cumulative (`cum`, unweighted sum from step 1) and β2-weighted
(`b2`). The law tests in study 01 use √(cumulative share at block end) (`reports/build/analysis.py` header,
`reports/build/law.py`); study 02's Appendix A uses a memory-weighted share. Neither is the per-weight v of the
derivation.

---

## B. Protocol in prose versus code

### B.1 The protocol as written (paper Sec. 5, report §3.1, study 01 `artifacts/PROJECT.md` §4)

| Setting | Prose | Code (file:line) |
|---|---|---|
| Model | Qwen3-1.7B, non-thinking template, all weights trained | `src/ri/config.py:8-9` (revision `70d244cc…`); `src/ri/sampler.py:44-45` (`enable_thinking=False`) |
| Tasks per round | 4 hard problems + 4 puzzles | `src/ri/schedule.py:14` (`PER_ROUND = 4`) |
| Group size | G = 16 | `src/scripts/train.py:36` |
| Steps per round | 4; step k = hard group k + puzzle group k, separate backward passes | `src/scripts/train.py:397-403`; `src/ri/grpo.py:196-212` |
| Sampling | vLLM, T = 1.0, top-p = 1.0, ≤ 8,192 new tokens, context 12,288 | `src/ri/config.py:12-15`; `src/ri/sampler.py:54-55` |
| Reward | 1 for a correct last `\boxed{}`; truncated = 0 | `src/ri/grading.py:171-180` |
| Advantage | (r − mean)/(std + 1e-6), population std (÷ n) | `src/ri/grpo.py:42-46` |
| Loss | per answer: mean over tokens of the PPO-clipped surrogate; sum over answers ÷ 32 | `src/ri/grpo.py:153-162`, `LOSS_DIVISOR = 32.0` at :38 |
| Ratio clip | 0.2, no KL, no entropy term | `src/ri/grpo.py:37, 160` |
| Optimizer | AdamW, lr 2e-6, β (0.9, 0.999), ε 1e-8, wd 0, fp32 state | `src/ri/grpo.py:98-101`; `src/scripts/train.py:194-195`; `src/ri/arms.py:11-12` |
| Gradient clip | global norm 1.0 (per task with separate states) | `src/ri/grpo.py:49-53, 223-228` |
| Precision | fp32 weights and state, bf16 autocast | `src/ri/grpo.py:84-85, 112-116` |
| Rounds | 48; core seeds 2–4 and matched-step runs to 64 | `src/ri/arms.py:11`; recipes `artifacts/exp/s01-*-x64.sh` |
| Evaluation | held-out sets every 8 rounds, 8 attempts; final weights with 64 | `src/ri/arms.py:47-63`; `src/scripts/heldout_eval.py` |

### B.2 Discrepancies found

1. **The behaviour policy is the trainer, not vLLM.** The paper (p. 5) says "importance ratios against the sampling
   policy". The code recomputes old log-probabilities with the HF trainer at the round-start weights
   (`src/scripts/train.py:404-406`, `src/ri/grpo.py:173-185`). Step 1 uses `lp.detach()` as reference
   (`src/ri/grpo.py:158`, `src/scripts/train.py:411`), so its ratio is exactly 1. The vLLM–trainer gap of
   0.007–0.008 nats per token (study 01 FINDINGS F8) is never corrected. vLLM log-probabilities are not saved.
2. **No dual clip, and the clip metric is not actual clipping.** The surrogate is the one-sided PPO `min`
   (`src/ri/grpo.py:160`). A negative-advantage token whose ratio grows is unbounded: study 01 saw ratios up to 457
   and pre-clip gradient norms of 26–28 on problem `omni-2215` (F31). The logged `clipped_frac`
   (`src/ri/grpo.py:166`) counts |r − 1| > 0.2 regardless of advantage sign, so it is not the fraction of tokens
   whose surrogate was clipped.
3. **"Each hard problem returns every 8 rounds" is only true on average.** `src/ri/schedule.py:18-25` reshuffles
   the 32 problems every 8-round block, so the revisit gap ranges from 1 to 15 rounds (measured in `s01-h-s2`: gaps
   1…15, mode 8). Puzzles cycle 64 items at 4 per round, so a puzzle returns every ~16 rounds (`schedule.py:28-39`).
4. **The "exact numeric check" is a veto, not a fallback.** `src/ri/grading.py:115-118`: if Math-Verify says
   false, the answer is false; if it says true, the strict SymPy/60-digit check may overturn it. The check never
   accepts what Math-Verify rejects. The mandate's phrase "numeric fallback" should be read this way. The 10-second
   limit on that check (`grading.py:70-100`, commit `dc095fd`) was added after study 01's runs; it only affects
   answers whose SymPy simplify hangs.
5. **Candidate count.** The paper (p. 5) says the 64 hard problems came from "1,310 Omni-MATH problems". The phase-2
   candidate file has 1,961 problems after the filter (`../babel-export/data/candidates/omni_candidates.jsonl`), of
   which 1,780 were screened (`data/screening/hard/hard_state.json`: 928 too hard, 733 too easy, 118 qualified,
   1 length-limited); 74 survived hand review (`previous-phases/qwen-interference-study-phase-2/curation/hard_review_decisions.json`).
   The number 1,310 is not traceable in the repository.
6. **Hard-puzzle band.** Report §3.1 says "kept if solved 3 to 5 times in 64". The rule is 2–6 of 64
   (`src/scripts/build_pools.py:247`), filled closest to 4/64 (`:216-227`). The selected items happen to be 3–5
   (train: 3:2, 4:59, 5:3; held-out: 3:4, 4:56, 5:4).
7. **Loss scale changes meaning with group count.** Old protocol: 16 answers per task per step ÷ 32, so each task
   contributes half a group mean. The new mandate (32 answers ÷ 32) doubles a task's gradient per step whenever both
   groups are informative. The old lr 2e-6 and the clip at 1.0 were tuned at the old scale; the clip will bind more
   often (study 01's initial study already had 70–77% of updates past the clip).
8. **Precision of log-probabilities.** The paper says fp32 state; the code keeps fp32 weights and AdamW state
   (`grpo.py:84-85`), but the `lm_head` matmul runs under bf16 autocast and is cast to fp32 afterwards
   (`grpo.py:131`): logits are bf16-rounded, log-softmax is fp32. The diagnostic directions d_H, d_P are bf16
   (`grpo.py:512`). The new precision policy must decide whether bf16 logits are acceptable.
9. **Package version recorded differs from the pin.** Every one of the 66 `run.json` files of studies 01–02 reports
   `reasoning_gym 0.1.19` (and `math_verify None`), while `envs/grpo_wb/requirements.txt` and every pool rule string
   say 0.1.25. Most likely a stale `__version__` string, but it is unverified; use `importlib.metadata.version`.
10. **Sampling parameters are not fully explicit.** `src/ri/sampler.py:54-55` sets only `n`, `temperature`,
    `top_p`, `max_tokens`, `seed`. `top_k`, `min_p` and the penalties are left at vLLM defaults; whether vLLM 0.31
    merges Qwen3's `generation_config.json` defaults into user-built `SamplingParams` was never checked in the logs.
11. **"Same sampling seeds" does not give the same draws across conditions.** vLLM is not batch-invariant: at
    identical weights, arms whose batch differs (h vs u) differed by up to 3 of 64 correct answers in round 1
    (study 01 `reports/tables/diagnostics.md`, D7). Pairing across conditions is by seed, not by draw.
12. **One GPU type, in fact two variants.** PROJECT §4 requires one GPU type per test; Modal mixed A100 PCIe and SXM4
    within seeds 4–6 (study 01 DECISIONS D31). Round-1 samples were bit-identical across variants (10 of 10 pairs).
13. **Step-1 artifact.** At Adam's first step every weight moves ±lr; the linear split then inflates both parts
    (cos −0.986 in `u` s3; D23). The paper excludes step 1 from ratios; the pre-set tests of study 01 kept it.
14. **Empty answers and zero-advantage answers are skipped silently** (`grpo.py:155`). The gradient is identical,
    but no record of empty masks exists, which the new mandate requires.
15. **Rescue states were copies, not fresh states.** `src/ri/grpo.py:619-646` copies the shared m and v (and step
    counter) into both separate states. This is why the study-02 rescue never restored the step (Appendix A.4).
16. **The 301-item held-out set includes items rejected by phase 2's hand review** (see Section C.4 and G).
    Report Appendix A.5 does not say so.

---

## C. Datasets

### C.1 Hard math (Omni-MATH)

| Item | Detail |
|---|---|
| Source | `KbsdJames/Omni-MATH`, HF revision `40ba231d…`, file SHA-256 `7c87be8e…` (phase-2 `ri/config.py:57-59`) |
| Filter | difficulty ≥ 4; one numeric answer (≤ 40 chars; no `,;=<>%`; only whitelisted LaTeX commands; no letters); not guessable (\|integer\| ≤ 2 dropped); no proof wording; reference solution ≥ 200 chars; deduplicated (`previous-phases/qwen-interference-study-phase-2/scripts/prepare_candidates.py:1-60`) |
| Candidates | 1,961 (`../babel-export/data/candidates/omni_candidates.jsonl`) |
| Screening (phase 2) | A: 32 draws, ≥ 2 correct → too easy; B: +32 (64), 0 → too hard, ≥ 5 → too easy; C: +64 (128), keep 2–4 of 128 with truncation ≤ 10% (`scripts/screen_hard.py:168-182`) |
| Review | 118 qualified; 74 kept by hand reading; 44 dropped (19 coincidental right numbers, 15 bare assertions, 5 guessable, 2 unverifiable gold, 1 grader false positive, 1 wrong gold, 1 needs a figure) |
| Training set | 32 problems, base 2–4 of 128 (13 × 2, 9 × 3, 10 × 4); pinned list `previous-phases/.../curation/hard_train_ids.json` |
| Held-out set | 32 problems, same rule; base pass@1 2.34% (study 01 base eval) |
| Files | `../babel-export/data/final/hard_train.json` (SHA `bdc13de7fc30`), `hard_heldout.json` (`f42c448591e3`); each item holds problem, answer, solution, screening counts and stored correct solutions |

### C.2 Easy puzzles (Reasoning Gym)

`../babel-export/data/final/companion_unrelated.json` (SHA `4d1216f3822e`), built by phase-2
`scripts/build_unrelated.py` (version "v2", reasoning-gym 0.1.25, generator seeds 1000+level and 2000+level).

| Task | Levels (generator kwargs) | Items |
|---|---|---|
| `word_sorting` | L1 `min_words=3,max_words=4` (16); L2 `min_words=4,max_words=5` (6) | 22 |
| `letter_jumble` | L1 `min_words=1,max_words=2` (16); L2 `min_words=2,max_words=3` (5) | 21 |
| `spell_backward` | L1 `min_word_len=4,max_word_len=6` (11); L2 `min_word_len=5,max_word_len=7` (10) | 21 |

Rule: 5–11 correct of 16 base draws, closest to 8/16 first. Pool pass@1 45% at build; 41.2% on the easy held-out
set in study 01's base evaluation. Dropped families: `syllogism` (guessable), `sentence_reordering` (ill-defined
gold), `word_sequence_reversal` (the question's own "comma-separated list" line beats the `\boxed{}` instruction).
Easy held-out: `artifacts/results/s01-pools/pools/easy_heldout.json` of study 01 (SHA `f3338b3df9ae`; seeds
7001/7002; quota 22/21/21; `build_pools.py:48-55, 289-331`).

### C.3 Hard puzzles (study 01, report §3.1)

`src/scripts/build_pools.py:39-47`, reasoning-gym 0.1.25, 150 candidates per level, generator seed = 5000+level
(train) or 6000+level (held-out). Spell-backward is capped at 10 letters by the word list.

| Task | L1 | L2 | L3 |
|---|---|---|---|
| `word_sorting` | `min_words=4,max_words=5` | `5,6` | `6,8` |
| `letter_jumble` | `min_words=1,max_words=2` | `2,3` | `3,4` |
| `spell_backward` | `min_word_len=7,max_word_len=9` | `8,10` | `10,10` |

Screening: stage 1, 16 draws, keep 0–3 (2,124 of 2,611); stage 2, +48 draws, keep 2–6 of 64; ≥ 16 per task, fill
to 64 closest to 4/64. In band: 243 (train) and 285 (held-out). Selected train 16/16/32 (sort/jumble/spell), SHA
`a9c74968f448`; held-out 18/19/27, SHA `aae42b0fe50a`. Base pass@1 on held-out 5.9%. Grader hand-checked on 12 right
+ 12 wrong per type (F9). Files and manifests: study 01 `artifacts/results/s01-pools/pools/` (`hardpz_train.json`,
`hardpz_heldout.json`, `probes_hardpz.json`, `manifest_hardpz.json`, `manifest_easy.json`, `stage1_hist.json`,
`hardpz_reading_sample.json`); easy probes in `artifacts/results/s01-canary/pools/probes_easy.json`. All SHA-256
values were recomputed today and match the manifests.

### C.4 The 301-item held-out set (study 02; report Appendix A.5)

| Item | Detail |
|---|---|
| File | study 02 `artifacts/results/s02-hx-screen/pools/hard_heldout_large.json` (full problems and answers), SHA-256 `dce8620f3af1…` (recomputed today); manifest beside it; reading check `artifacts/results/s02-hx-screen/reading_check.json` |
| Builder | `src/scripts/build_heldout.py` (study-02 DECISIONS D1–D2) |
| Band | 1–8 correct of 128 base draws, truncation ≤ 10% (`build_heldout.py:40-41, 176-178`) |
| Groups | P0 phase-2 screened in band 174; P0-old-heldout 32 (all of study 01's held-out); P1 never screened 35 of 181; P2 (phase-2 stage A = 2/32) 60 of 107 |
| Exclusions | the 32 training problems; near-duplicates (≥ half of 8-word shingles) of a training or MATH-500 problem (`:153-157`) |
| Counts of 128 | 1: 76, 2: 60, 3: 34, 4: 41, 5: 37, 6: 23, 7: 18, 8: 12; mean screen rate 2.61%; base pass@1 2.28% on the 269 new items, 2.34% on the old 32 |
| Evaluation | 8 draws per item, seed `seed_for(id, "eval")` (`src/ri/evaluation.py:31`) |

The "disjoint portion" for study 03 is the 269 items outside the old 32; any of them may also collide with new
training items mined in study 03 and must be removed from the sensitivity set if so. **44 of the 301 items are
problems that phase 2's hand review dropped**, including one with a wrong gold answer, one grader false positive and
one that needs a missing figure; `build_heldout.py` never reads `hard_review_decisions.json`.

### C.5 Other sets and data locations

- MATH-500 check: 100 problems, `../babel-export/data/final/math500_check.json` (SHA `6ad274fd7956`), base 76.0%.
- The phase-2 export with all candidates, screening states and 128-round run logs is on the laptop at
  `../babel-export/` (`MANIFEST.sha256`, 5,358 files verified, study 01 D32). Every Modal Volume was deleted on
  2026-11-23/24 (D32; study-02 handover). Checkpoints: laptop only, `~/qis-checkpoints/s01/` and `s02/`.
- On Babel, phase 2's data lived under `/data/user_data/vineethb/arnav/deep_rl_project` (study 01
  IMPLEMENTATION-LOG, 2026-11-22), not under the `/data/user_data/arnav/...` path named in the mandate.

---

## D. Reusable components for the Babel study

Target: Slurm on Babel; vLLM + HF transformers; Qwen3-1.7B and Qwen3-4B, thinking off and on; four optimizers;
4 sequential steps per round with 8 problems × 16 answers per task (2 problems per task per step); PPO clip 0.2;
per-task loss = (sum of 32 answer losses)/32.

| Module | Reuse as-is | Must change |
|---|---|---|
| `src/ri/seeds.py` | `seed_for(id, tag)` (SHA-256 → 32-bit) | Add draw and purpose to tags if single draws must be retried |
| `src/ri/prompts.py` | Prompt prefix and wrapper | — |
| `src/ri/metrics.py` | Unbiased pass@k, pass^k, token budgets | Add pass@128 and mixed-group rate 1 − p¹⁶ − (1−p)¹⁶ |
| `src/ri/grading.py` | `last_boxed`, Math-Verify + strict veto, RG checker with `strip_format` | Thinking mode: grade only text after `</think>` (`last_boxed` scans the whole text, :15); record parser failures |
| `src/ri/sampler.py` | In-process vLLM with sleep mode and weight reload by reference (:25-104); sync check in `train.py:62-77` | Set `top_k=-1, min_p=0`, all penalties explicitly; `enable_thinking` as a parameter (:45); larger `MAX_MODEL_LEN`; return vLLM log-probs if the behaviour policy should be vLLM's; `_model()` (:80-83) relies on vLLM internals |
| `src/ri/schedule.py` | Seeded, string-keyed independent streams | `PER_ROUND` 4 → 8, 64-item math pool, 8 passes, two problems per step |
| `src/ri/grpo.py` | `advantages`, `token_logps` (chunked, checkpointed), PPO loss, two exact backward passes per task, fp64 clip arithmetic, atomic checkpoints, `weights_for_vllm` | Optimizer is hard-wired `torch.optim.AdamW` (:98-101); share and update split read `exp_avg`/`exp_avg_sq` (:339-470). Needs an optimizer interface for momentum SGD, SOAP, Muon (fp32 state, tied-weight and non-matrix fallback rules). One answer per forward pass is slow |
| `src/scripts/train.py` | Round loop, resume logic, round record, eval hooks | Step pairing `hard_g[k:k+1]` (:403) → two groups per task per step; remove `MX_*` env use (:127, 148, 231, 251-257, 264); checkpoint on SIGTERM / preemption, not only every 8 rounds (:494) |
| `src/ri/evaluation.py`, `src/scripts/heldout_eval.py`, `base_eval.py` | Paired evaluation with fixed per-item seeds; weight loading from bf16 or `ckpt.pt` | Output paths (`MX_RESULTS`); sets per phase |
| `src/scripts/build_pools.py`, `build_heldout.py` | Generators, two-stage screening, chunked resumable sampling, manifests with SHA-256 | New rule 0 ≤ k ≤ 5 of 64 with stop at the sixth success; `n=16` group requests cannot stop early mid-group |
| `src/ri/data.py`, `config.py`, `arms.py` | Pattern only | Phase-2 hash table and `/data` Modal mount (:27); new optimizer × condition matrix |
| `tests/test_trainer.py` | 30+ CPU tests (exact split, clip, resume, fp32 state, schedule) | Extend per optimizer |
| study 01 `reports/build/*.py` | `analysis.py`, `law.py`, `cosine_check.py`, `heldout.py` read `rounds.jsonl` | Adam-specific quantities; new optimizers need their own transforms |

**Modal-specific code to replace:** `bin/mx`, `harness/mx/`, `harness/modal/CARD.md`, `envs/images.py` (Modal images
`grpo`, `grpo_wb`), the `#EXP` recipe headers and `phase` helper of `artifacts/exp/*.sh`, `study.toml` budgets,
`src/scripts/volume_hashes.py`, `src/scripts/wandb_export.py`, and the `PROJ_DATA=/data` default. The phase-2 Babel
scripts (`previous-phases/qwen-interference-study-phase-2/babel/setup_env.sh`, `requirements.txt`, `slurm/*.sbatch`)
are a working template for an env under `/data/user_data/$USER`.

**Pins of the earlier runs:** vllm 0.31.0, torch 2.13.0+cu130, transformers 5.10.4, math-verify 0.9.0,
reasoning-gym 0.1.25 (see B.2 item 9), CUDA 12.9 base image.

**Memory.** Hard alone on 1.7B peaked at 61 GiB of trainer memory on an A100-80GB with vLLM at 0.35 utilisation
(`s01-h-s2` round 11). Separate states add 13 GiB of moments. Qwen3-4B in fp32 needs about 16 GB weights, 16 GB per
held gradient (two task gradients are held at once), and 32 GB of Adam moments, so it needs sharding or offload on
Babel's GPUs.

---

## E. Source commits

Current HEAD: `c1a121f` (branch `babel-optimizer-interference`). The `sha` field of the last ledger submission per
experiment:

| Study | Experiments | Commit |
|---|---|---|
| 01 | `s01-pools` | `e295dd1` |
| 01 | `s01-canary` | `e0f8926` |
| 01 | `s01-base-eval`, `h/u/usep-s2` (rounds 1–48) | `d56499d` |
| 01 | `h/u/usep-s3` (1–48) | `70d5dd1` |
| 01 | `h/u-s2-x64` (49–64) | `c4a9680` |
| 01 | `usep-s2-x64`, `h/u/usep-s3-x64`, ablations (`hb2`, `hevent`, `hyoked-s2`, `peasy`, `phard`, `ualt`, `ub2`, `uh-s2`, `uhsep-s2`, `unoclip`) | `9b0cfae` |
| 01 | `uh/uhsep-s3` | `08eff86` |
| 01 | `h/u/usep-s4` and `-x64` | `8d2a500` |
| 01 | `hyoked-s3`, `hyoked2-s2` | `dce9475` |
| 01 | `hlr05-s2`; `hlr2-s2` | `1965bcc`; `3e5aec3` |
| 01 | `h/u/usep-s5`, `-s6` | `fc149e7` |
| 01 | held-out re-evaluation `s01-hx-s2..s5`; `-s6`; `-tail`; `-hpz` | `3e9a1f3`; `47ed8a7`; `8a8beba`; `ffa2fb0` |
| 02 | `s02-hx-screen`, `s02-hx64-s2/s3` | `ca16064` |
| 02 | extensions to 128: `x128-u-s2`; `h-s2`; `usep-s2/s3`; `u-s3`; `h-s3` | `c759a46`; `134eeab`; `ee36ea5`; `43b890e`; `a54358e` |
| 02 | `rescue-s2/s3`; `hx128-s2`; `hx128-s3`; `hx-rescue` | `16ff72f`; `4aa9a20`; `66e3865`; `2802a17` |

`git diff d56499d HEAD` on `src/ri` and `src/scripts/train.py` shows only additive changes: study-02 options (resume
check, `--init-from`, bf16 weights at chosen rounds, the large held-out set) and the grading time limit (`dc095fd`).
The GRPO step, loss, clip, schedule and sampler are byte-identical across all core runs and HEAD.

---

## F. Key findings of the earlier studies

1. No gradient conflict: the per-round mean of the Adam-corrected cosine between puzzle and hard-math gradients was
   −0.0001 (95% CI −0.0004 to +0.0003); in the 16 runs with both tasks it lay between −0.9e-4 and +5.1e-4.
2. Median |cos| was 0.014–0.020, about 600–800× the chance level for 1.7e9 weights, yet the signed mean was ≈ 0.
3. With a shared Adam state, easy puzzles stalled hard math: rounds 33–48 training success 3.6–5.9% (mean 4.6%)
   against 9.7–14.5% alone (mean 11.9%); base 2.3%. Every shared-state run was below every other run (5 seeds).
4. The hard step was cut to 0.13–0.38 of its size alone (block ratio); per-gradient ratio 0.21–0.26.
5. The square-root law held within 2× in 87 of 90 blocks across predicted cuts 0.05–0.55.
6. Matched step: hard math alone at the shared-state step size stalled like the shared state (within 1.2 points,
   2 seeds). Halving the lr gave 3.8%, doubling gave 8.1%, against 9.7% (1 seed).
7. Separate Adam states restored the step in every seed and success on average: 13.1% vs 11.9% alone and 4.6%
   shared; usep − h = +1.2 points (95% interval −4.3 to +6.6; range −5.0 to +7.2 over seeds).
8. Ablations: β2 = 0.95 still cut (0.15–0.35); no clipping cut more (0.11, 0.22 vs 0.15, 0.24); one task per step
   still cut (0.20, 0.37); hard puzzles cut less (share 7–10%, per-gradient ratio 0.29–0.36, slowdown 3.9 and
   5.8 points).
9. Hard puzzles were learned fast by `phard` (F13), so a "never-solved" companion was not obtained.
10. Seed 4's separate-state lag came from gradient spikes on one problem (`omni-2215`: pre-clip norm 26.4 and 28.3,
    ratio up to 457), caused by the absence of a dual clip; 8 of 11 spikes > 5 came from that problem.
11. Held-out (32 items, 64 draws): slowdown +1.30 points, repair +0.72; not distinguishable from zero (detectable
    gap 2.5–3.4 points with seeds as a random factor). MATH-500: 80.3% separate vs 77.6% alone (2 seeds).
12. Rounds 65–128 (2 seeds): the cut persisted (movement per gradient 0.41 and 0.47 of alone), yet the shared state
    caught up (gap +10.8 → −3.8 in seed 2; +14.8 → +9.8 in seed 3); its hard share rose from 0.05–0.07 to ~0.14.
13. 301-item held-out set: no gap detected at rounds 64, 96 or 128 (e.g. round 64 slowdown +1.29, interval −1.29 to
    +3.86); two seeds detect only gaps ≥ ~3.7 points.
14. The rescue (shared → separate at round 64) did not restore the step (0.47, 0.61 < 0.7) because both new states
    copied the shared v; reversibility remains open.
15. Truncation at 8,192 tokens reached 6.4–40.2% of held-out answers at round 128 and depresses long-answer arms.

---

## G. Risks and oddities a new study should not repeat

- **Deletion target.** `/data/user_data/arnav/deep_rl_project/data` does not exist (study 03 DECISIONS, job
  11418627). The real phase-2 tree was at `/data/user_data/vineethb/arnav/deep_rl_project`. It is outside the
  authorised scope; do not delete it, and treat it as the Babel copy of irreplaceable screening records.
- **Reviewed-out items in held-out sets.** Filter any reuse of the 301 set (and new mining) against
  `hard_review_decisions.json`; 44 rejected items, one with a wrong gold answer, are in it now.
- **Unbounded negative-advantage ratios.** Decide in advance whether to add a dual clip or log spikes; with one
  problem able to dominate a seed, two seeds are fragile.
- **Behaviour policy mismatch.** Save vLLM token log-probs and report the vLLM–trainer KL by step position; step 1
  is not "on-policy" with respect to the sampler.
- **Implicit decoding defaults.** Set every sampling parameter explicitly and log `SamplingParams` as vLLM sees it.
- **Thinking mode.** `enable_thinking=False` is hard-coded and `last_boxed` would read boxes inside the reasoning.
- **Batch non-invariance.** "Same seeds" across arms does not give the same draws; state pairing honestly.
- **Version strings.** Record `importlib.metadata` versions; `reasoning_gym.__version__` printed 0.1.19 under a
  0.1.25 pin.
- **Hardware drift.** Record and fix the exact GPU model per comparison (D31).
- **Copied optimizer state.** Never initialise a "fresh" state by copying another (study-02 rescue).
- **Share definitions.** Use one definition of share (cumulative vs memory-weighted) and say which; exclude or
  report Adam's first step consistently.
- **Loss scale.** The new 32-answer per-task sum doubles per-step gradients relative to the paper; recalibrate lr and
  watch clip incidence before comparing with the paper's numbers.
- **Checkpoint cadence.** A preemption before the first checkpoint once made a run unrecoverable (study 01
  IMPLEMENTATION-LOG); time limits should be set from the slowest recent rounds plus 30%, and late large-set
  evaluations took up to 55 minutes per model (study-02 handover).
- **Grader hangs.** SymPy simplify hung a worker for 2 hours; keep the time limit and run graders in spawned
  processes (`grading.py:70-100`, `sampler.py:35-36`).
- **Unsupported numbers in prose.** "1,310 candidates" and "returns every 8 rounds" do not match the data and code;
  check every number in the new reports against a script.
