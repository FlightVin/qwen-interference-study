# Run the Qwen optimizer interference study on CMU Babel

Act as my senior research scientist and autonomous orchestrator. Complete the study, from setup through two reviewed reports. Start now. Continue through final delivery without waiting for routine approval. Resolve routine blockers independently, record consequential decisions and keep working while any genuine access or permission issue is pending.

The question is whether adding hard, unrelated puzzles changes how quickly a model learns hard math under GRPO, and how much of that change comes from gradient direction, clipping, optimizer state or sparse rewards.

## 1\. Reconstruct context before changing anything

Your previous session was compacted. This prompt contains the full assignment. Start with a read-only inspection of [FlightVin/qwen-interference-study](https://github.com/FlightVin/qwen-interference-study). Paths in this section are relative to that repository. Read these sources in order.

1. Read `CLAUDE.md`, applicable local instructions and `research/README.md`. Check branches, uncommitted work, submodules, active jobs and inherited schedules.  
2. Read Vineeth Bhat and Arnav Goyal’s [Tales of Ray and Optimizer Interference in On-Policy LLM Post-Training](https://github.com/FlightVin/qwen-interference-study/blob/main/context/deep-rl-project-not-final.pdf), stored at `context/deep-rl-project-not-final.pdf`. Section 4 derives the square-root prediction. Section 5 describes the original GRPO protocol and centers on **easy puzzles**.  
3. Read [the optimizer study’s final report](https://github.com/FlightVin/qwen-interference-study/blob/main/research/Nov-22-2026-01-vineeth-modal-optimizer-interference/reports/report-final.md). Section 3.1 identifies the **hard puzzle** tasks. Sections 3.2–3.3 describe the controls and measures. Appendix A covers longer runs and held-out results.  
4. Read [the 128-round follow-up handover](https://github.com/FlightVin/qwen-interference-study/blob/main/research/Nov-23-2026-02-vineeth-modal-interference-r128/reports/handover.md). In both linked study directories, open `artifacts/PROJECT.md`, `artifacts/FINDINGS.md`, `artifacts/DECISIONS.md` and the referenced recipes. Trace one actual run through sampling, grading, training, diagnostics and analysis. Record source commits, reusable components and discrepancies between code and prose.

This is a new Babel study. For this assignment, replace the repository’s Modal scheduling and budget defaults with the Slurm workflow below. Spend no Modal credits. Preserve prior studies, user edits and unrelated jobs. Use this prompt for the new protocol wherever historical settings differ.

## 2\. Establish the workspace and reclaim storage

Preserve local changes. Use a clean checkout and a dedicated branch, such as `babel-optimizer-interference`. From the project root, establish these paths.

```sh
export AE_REPO="$(git rev-parse --show-toplevel)"
export STUDY_ID=Dec-06-2026-03-vineeth-babel-optimizer-interference
export STUDY="$AE_REPO/research/$STUDY_ID"
export AE_HOME="$STUDY/artifacts"
export HARNESS="$STUDY/slurm-agentic-engineering"
export PATH="$HARNESS/bin:$PATH"
```

Keep this date across restarts. Change the number only for an actual collision. Keep all study code, harness files, research records and reports under `$STUDY`. The only project edit outside it is the entry in `research/README.md`. Create the study and artifacts directories. Save this entire prompt verbatim in `$AE_HOME/OWNER-INSTRUCTIONS.md`. Preserve it for restarts and hourly reviews. Keep a short context memo beside it. Start the hourly reviews in Section 3 now.

**First Babel storage operation.** I authorize one deletion of `/data/user_data/arnav/deep_rl_project/data` to reclaim space. Do this before staging new data or models. Use a compute allocation if needed. Verify the account, mount, canonical path, ownership or delegated access, contents, active dependencies and quota. Preserve small irreplaceable manifests, generator settings and grading records outside the target. Verify those copies. Defer deletion and resolve the conflict if the path redirects, crosses mounts, contains unrelated unique work or is still needed by active jobs. If already absent on the verified mount, record that and proceed. Once verified safe, remove only the named directory and its contents. Confirm absence and measure space reclaimed. Record completion, including if already absent on the verified mount. Never repeat automatically or expand the deletion scope.

## 3\. Initialize the Slurm harness and start monitoring

Clone [FlightVin/slurm-agentic-engineering](https://github.com/FlightVin/slurm-agentic-engineering) into `$HARNESS`. Follow its `README.md` and `agent.md`. Treat the choices here as my first-run answers. After initialization, use its `templates/project/PROJECT.md` and `examples/project-example.md` to write `$AE_HOME/PROJECT.md`. Include objectives, acceptance criteria, constraints, exact run commands, paths, outputs and dated amendments. Link the saved mandate. Record hypotheses, endpoints and controls before inspecting primary outcomes.

- The nested checkout breaks the harness’s default parent-directory assumption. Persist the exports above in a study-local launcher for every command, watcher and restart. Resolve paths from the launcher. Run `ae paths`, `ae init --no-claude-md` and `ae paths` again. Verify the project, workspace and ledger from a fresh shell.  
- Set `AE_BRANCH`, `AE_REMOTE_REPO` and `AE_REMOTE_ROOT` in `$AE_HOME/config.sh`. Put the Babel clone and runtime in separate directories under `$HOME/research/$STUDY_ID` on Babel. Use `/data/user_data/$USER/research/$STUDY_ID` for heavy compute data. Substitute the actual study ID and verify remote expansion, access and capacity.  
- Check both SSH links, from the orchestrator to Babel and from Babel to GitHub. Push the study branch and clone it at the configured remote path. Run `ae setup` and `ae doctor`. Submit and harvest `ae-smoke`, its dependent `ae-smoke-dep`, and `ae-smoke-gen`. Verify pinning, dependencies, GPU visibility and mounts. Test preemption recovery. If preempt GPUs queue slowly, record that test as pending in `$AE_HOME/state/CHECKLIST.md`, proceed on general GPUs and finish it when capacity arrives.  
- Pin the project and harness revisions for every submitted job. Locally exclude the nested clone, private settings and volatile state. Commit the launcher, portable recipes, tests, sanitized snapshots and reports. Back up mutable records in the dated namespace. Maintain the harness records in `$AE_HOME/state/`. Write restart instructions. Keep the submission checkout clean.  
- You may push the study branch and integrate scoped changes through the repository’s permitted workflow. Register the study early. Verify what is visible on main and identify any pending PR. Do not force-push or expose credentials.

### Compute and autonomy

Use all useful GPU capacity available to my account across `general/normal` and `preempt/preempt_qos`. I impose no additional GPU-hour or concurrency limit. Check live shared quotas, other jobs, queues and wall times. Record them in `$AE_HOME/cluster/CARD.md`. Use CPU allocations for CPU work. Use the harness’s compute-side agents (tinkers) as directed in its manual. Review and test their changes.

Own all submissions. Use commit-pinned recipes, `ae submit`, `ae status`, `ae harvest` and the harness ledger. Slurm determines job status. You may checkpoint, cancel, move and resubmit jobs you launched for this study, including on slow nodes. Prevent duplicate writers. Keep large traces on Babel and harvest compact summaries and checksums within the configured size limit.

Optimize time to both reports. Estimate remaining GPU-hours and completion time. Profile tokens/s, rounds/hour, GPU-hours, utilization, memory, queue delays and time spent on rollout, training, communication, diagnostics and I/O. Benchmark batching, length bucketing, efficient kernels, parallelism and worker reuse. Backfill spare capacity with useful work. Verify numerical parity, masks, RNG pairing and policy versions after speedups. Release idle reservations.

Checkpoint atomically at measured round intervals and on preemption warnings. Save weights, optimizer and scheduler state, RNGs, sampler, diagnostic accumulators and progress. Test interrupted recovery against uninterrupted execution. Replay incomplete rounds without double counting.

### Hourly reviews

Schedule a real orchestrator review every 60 minutes through final delivery. Verify a test wake, next trigger, restart behavior and non-overlap. If scheduling is session-bound, arrange supervised wakeups, document the limitation and log missed reviews. Run `ae-watch` as a supervised background task and rearm after events so failures receive prompt attention.

At each review, reread the mandate and append a timestamped record under `$AE_HOME`.

- Reconcile the run matrix with Slurm and artifacts. For each active job record ID, configuration, pool, progress, rate, checkpoint, retries, queue reason or ETA, anomalies and next action. Check mining deficits, storage, capacity and forecast GPU-hours.  
- Inspect paired metrics at comparable rounds. Distinguish stalled learning from stalled execution. Check policy versions, numerical health, grader failures and missing diagnostics.  
- State what changed, which requirement is at risk, the strongest competing explanation, any threat to fairness and what evidence would change your decision. Act on the findings. Update the checklist and record the next review.

Send concise milestone updates after setup, mining and each report. Escalate only concrete blockers you cannot resolve. Continue independent work.

## 4\. Run the full matrix

| Phase | Original checkpoint | Native thinking mode |
| :---- | :---- | :---- |
| A | Qwen/Qwen3-1.7B | Off |
| B | Qwen/Qwen3-1.7B | On |
| C | Qwen/Qwen3-4B | Off |
| D | Qwen/Qwen3-4B | On |

Pin one revision and tokenizer per size. Start every run from the original weights. In each phase cross four optimizers (momentum SGD, Adam, SOAP, Muon), two conditions (hard math alone, H, and identical math plus hard puzzles, H+R), and seeds 0 and 1\. R denotes the puzzle task in either thinking mode.

Run 64 rounds per trajectory. This gives 16 runs per phase and 64 overall. Keep pilots and controls separate. Never replace a weak seed or stop because reward is low.

Prioritize A. Use spare capacity for later screening and preparation. Deliver the reviewed Phase A report before launching B–D primary training. Then proceed without waiting for approval. Overlap later phases when useful.

## 5\. Mine both datasets afresh in every phase

Start Phase A math mining as soon as Babel is ready. Launch puzzle mining alongside it. Reuse source candidates and validated code. Require a fresh screen under each phase’s initial model, mode and decoding settings, even for previously selected items.

**Decoding.** Use vLLM with temperature=1.0, top\_p=1.0, top\_k=-1, min\_p=0.0, repetition\_penalty=1.0, presence\_penalty=0.0 and frequency\_penalty=0.0. Explicitly override inherited generation defaults and verify the effective runtime configuration. Sample directly from the model’s unmodified softmax distribution. Verify that the chat template correctly switches thinking mode. Allow 8,192 generated tokens with thinking off. With thinking on, pilot longer caps on disjoint development items. Choose each model’s cap based on truncation, valid final answers, success rates, context limits and computational cost. Freeze all decoding settings before screening. If any setting changes, repeat affected screens. Match screening, training and primary evaluation settings within each phase. Record reasoning and final-answer lengths, token masks, stopping rules and parser failures.

**Candidates.** Start with numeric Omni-MATH problems of difficulty 4 or higher and hard Reasoning Gym puzzles, including word sorting, letter jumbles and backward spelling. Actively explore other challenging, verifiable math and non-mathematical reasoning datasets. You may also curate original problems or develop procedural generators to obtain suitable difficulty and diversity. Keep the two domains conceptually distinct and ensure every problem has an unambiguous, programmatically verifiable answer. Document dataset provenance, generation methods, difficulty settings and seeds. Use Math-Verify with the original numeric fallback for math and validated task-specific checkers for reasoning. Grade the final boxed answer only. Audit at least 24 answers per problem family per phase for grading correctness, ambiguity, formatting and truncation.

**Splits.** Before mining, reserve disjoint development items and one common unseen math and puzzle panel for comparing phases. Deduplicate near-equivalent items. Assign near-duplicate clusters to training or held-out pools before screening. Maintain split roles across phases and historical overlaps. Never tune on held-out outcomes.

**Eligibility.** For each task select **64 training and 64 held-out problems**. Apply the same rule to all four splits.

1. Draw 64 independent answers per candidate. Let k count correct answers. Accept on difficulty exactly when **0 ≤ k ≤ 5**. Five qualifies (7.8125%). Stop early only at the sixth success. Every selected item needs 64 scored draws. Record censored rejections. Count invalid and truncated answers as failures. Retry infrastructure errors with stable draw IDs. Never rescreen to obtain a favorable count.  
2. Reserve held-out screening solely for dataset construction. Check zero-success items for grader defects. Retain genuine zeros as eligible. Apply uniform quality rules. Correct systemic errors across affected candidates. Test both screening pipelines at the boundaries.  
3. Aim for 10 or 11 items per k in each split. Match the target histogram across tasks. Predefine seeded selection within bins and preserve topic and puzzle diversity. Expand scarce bins before redistributing slots. Publish eligible and selected counts for every bin. Document imbalance. Keep the cutoff and split sizes fixed.  
4. Save candidate counts, exclusions, provenance, answers, IDs, seeds, settings and hashes. Verify all four manifests before primary training. Freeze membership across optimizers and seeds. Block training only for the affected phase if a split is incomplete.

After selection, obtain 128 fresh independent baseline draws per selected item. Share these estimates across runs within phase. Never use them to change membership. Distinguish per-draw accuracy from pass@128, the probability of at least one success. Report both with uncertainty and the fraction of 16-answer groups containing both successes and failures. Explain how balancing affects generalization.

## 6\. Keep the math comparison controlled

Train all weights. For each seed, save eight independently shuffled passes through each active training set. Each pass lasts eight rounds. Use independent random streams for math and puzzle permutations. Match math IDs, order, step positions and sampling seeds across conditions and optimizers within phase. Isolate random streams by task, item, draw, round and purpose. Policies may diverge naturally.

**One GRPO round**

1. Freeze the round-start behavior policy. Generate 16 answers for each of eight math problems and, in H+R, eight puzzles. Finish all rollouts before updating. Save behavior log probabilities and masks.  
2. Assign binary rewards. Normalize advantages within each problem’s 16 answers. All-right and all-wrong groups have zero advantage. Keep every group in the denominator. Record the standard deviation convention and numerical stabilizer.  
3. Take **four sequential optimizer steps**. For j \= 1 through 4, step j consumes problems 2j−1 and 2j from each active task. Recompute current log probabilities against the fixed behavior policy. Use each answer once. Refresh rollout weights after step four.

For each answer, average the negative PPO clipped surrogate over valid response tokens. Mask prompts and padding. Retain valid response tokens on unsuccessful draws. Record empty masks. Use ratio clipping at 0.2, no KL penalty and no entropy bonus. For each task T, sum its 32 answer losses and divide by 32, including silent groups.

| Per step | H | H+R |
| :---- | :---- | :---- |
| Answers | 32 math | 32 math \+ 32 puzzle |
| Loss | L\_H | L\_H \+ L\_R |

Sum the task means. Never halve the mixed loss. Compute both task gradients at the same pre-step weights. After unscaling and distributed reduction, clip the combined global L2 norm once at 1.0. Use one shared optimizer update. Preserve this reduction under microbatching. Advance the optimizer and scheduler on all four positions, including steps with no fresh signal, using explicit zeros for connected trainable parameters. Retain zero-signal groups even when only one task is informative. Test momentum carry and zero-input stability. Log genuine skips and recover failed updates.

Keep the same step-based learning-rate schedule across each pair. Each run has 256 scheduled steps and 8,192 math answers. Mixed runs add 8,192 puzzle answers. Each active item appears eight times. Across the matrix expect 16,384 steps and 786,432 training answers, excluding retries and auxiliary work.

**Optimizer fairness.** Phase A Adam uses AdamW with zero decay, fixed LR 2e−6, betas (0.9, 0.999), epsilon 1e−8 and FP32 state. Retain that reference where stable. Predefine comparable training-only pilots with independent seeds. Calibrate learning rates by stability, relative parameter movement, policy KL divergence and learning over a small logarithmic range. Freeze one configuration per optimizer and phase across conditions and seeds. Keep weight decay zero. Report selection rules, sensitivity and failures.

**Numerical precision (non-negotiable).** Follow the precision policy of the previous implementation in `src/ri/grpo.py`. Maintain all trainable model weights, accumulated gradients and floating-point optimizer states in FP32 across every optimizer and model configuration. This includes momentum buffers, Adam moments, SOAP preconditioners and eigenbases, and any fallback optimizer states. Use BF16 mixed precision for forward and backward computation, retaining FP32 for numerically sensitive operations, including log-probabilities, importance ratios, loss computation, gradient aggregation, clipping and parameter updates. Use BF16 copies for vLLM rollouts while preserving the authoritative FP32 weights. Save and restore full-precision training checkpoints. Explicitly verify runtime tensor dtypes, optimizer internals and checkpoint fidelity before scaling up. Record these checks in the implementation audit. Never compromise this precision policy for memory savings, throughput or implementation convenience. Resolve resource constraints through sharding, offloading, microbatching or other precision-preserving techniques.

Document SGD momentum and Nesterov settings, SOAP blocking, basis refresh and state transport, Muon momentum, orthogonalization and scaling, and all fallback rules. Verify tied weights and parameter coverage. Report parameter and update energy fractions by rule.

Before scaling, test each optimizer against a reference on small tensors and a real batch. With identical inputs, verify raw math gradient parity across arms and identical updates when puzzle signal is zero and state matches. Test silent groups, asymmetric lengths, clipping, accumulation, diagnostics and resume. Audit an eight-round pass per arm for pairing, coverage and 32 steps.

## 7\. Diagnose the mechanism

Define all metrics, signs, clocks and missing-value rules before training. Log per-group rewards and per-step scalar diagnostics with run, item, task and policy IDs. Compute global quantities over unique synchronized parameters. Keep true zeros and mark undefined ratios or cosines missing. Record denominators. Sample expensive layer, tensor and replay diagnostics on a prespecified schedule across blocks, step positions and state refreshes. Report coverage and overhead.

- **Signal.** Track all-wrong, mixed, all-right and nonzero-gradient rates separately. Compare mixed frequency with 1−p¹⁶−(1−p)¹⁶ for independent draws at item success probability p. Track first success, forgetting, recovery, entropy, lengths, truncation and grader failures.  
- **Policy drift.** By task and step position 1–4, log behavior-to-current KL, importance-ratio tails, fraction outside the clip interval, actual surrogate clipping and update size. Investigate step-one discrepancies.  
- **Gradient geometry.** Measure within-task cancellation between the two problem contributions. For aggregated gradients g\_H and g\_R, log norms, dot product, signed and absolute cosine, negative frequency, cross term and both norm and squared-norm shares. Define math energy share as ‖g\_H‖²/(‖g\_H‖²+‖g\_R‖²). Record signed cross terms, absolute overlap and layer variation. Report step distributions and ratios of summed energies including silent steps. Separate gradient frequency from conditional size.  
- **Clipping.** Record pre/post norms, clipping incidence and multipliers. Compare joint clipping with clipping the identical math gradient alone at the mixed weights. Keep this local comparison separate from the trained H trajectory.  
- **Optimizer correction.** Compare raw cosine, cosine after the same frozen pre-step transform, and cosine of attributable updates including momentum where defined. For Adam divide both gradients by the same bias-corrected pre-step RMS plus epsilon. For SOAP use a common basis and map back. Track basis rotation, spectra and refresh effects. For SGD separate identity scaling from momentum. For Muon examine representative singular values and direction changes. Report matrix and fallback groups separately.  
- **Actual motion.** Define u as weights before minus weights after. Record proposed and realized norms, relative motion, effective movement per active gradient, momentum carry, update shares and signed self/cross projections. Positive g\_H·u predicts local math loss reduction. Check against finite changes on fixed batches. Verify exact task decompositions where available.

### Nonlinear updates

For Muon and other state-dependent interactions, separately transforming each task can misrepresent the joint step. Replay from identical cloned pre-step state without changing live weights, clocks or RNG. Let U(S) denote the update with only tasks S present, using explicit zero gradients for absent tasks. Evaluate neither, H, R and both. Log carry U(∅), the interaction U(HR)−U(H)−U(R)+U(∅), and the symmetric math contribution

φ\_H \= \[U(H)−U(∅)+U(HR)−U(R)\]/2.

Swap H and R for φ\_R. Here HR means both tasks and ∅ means neither. Check carry plus both contributions against the actual move. Compare fixed joint clipping with recomputed subset clipping. Label this split as an attribution convention. It cannot remove historical state contamination. Compare each arm’s math contribution after removing carry. Report carry separately.

### Test the square-root prediction

For Adam track exponential moving averages v\_H and v\_R of squared task gradients and v\_cross of their elementwise product using actual clipped inputs and state clocks. Verify v\_joint \= v\_H \+ v\_R \+ 2v\_cross. Check absolute and signed cross terms across coordinates and layers. Near-zero global cosine alone is insufficient.

Define s \= sum(v\_H)/sum(v\_H+v\_R). Test whether √s predicts the mixed-to-alone math step ratio. Reconstruct Adam’s task momentum contributions through the realized shared denominator. In each eight-round block divide the sum of math update norms over 32 steps by the paired H sum. Include silence. Also report per-active-gradient motion, net displacement, calibration and residuals by seed. Compare with the frequency and magnitude estimate in Section 4 of Bhat and Goyal’s report. Where feasible replay math-only state on the same mixed gradient stream. Treat extensions to other optimizers as exploratory and define any analogous share explicitly.

## 8\. Judge interference and learning stalls

- **Primary outcome.** For round r plot success over all 128 math answers sampled before its updates, after 4(r−1) previous steps. Within each phase, optimizer and seed, average mixed minus alone over rounds 1–64 in percentage points. Negative means slower average math learning. Show raw and smoothed curves, paired effects, both seeds and their mean. Compare effects across optimizers. Also plot against tokens and GPU-hours.  
- **Stalls.** Use nonoverlapping eight-round blocks. Flag two consecutive blocks where mixed math improves by at most two points between blocks and trails H by at least five points in both. Predeclare this rule. Report onset, depth, duration, recovery and threshold sensitivity. Separate decline, saturation and weak baselines. Report first sustained 10% and 20% success over two blocks, censoring unreached thresholds. Show rounds 33–48 and 49–64, puzzle trajectories and outcomes for k \= 0 versus k \= 1–5.  
- **Generalization.** Evaluate both held-out tasks in both arms at baseline and after rounds 16, 32, 48 and 64\. Evaluate the common panel at baseline and step 256\. Match evaluation prompts, draws, seeds and decoding within phase. Include puzzle retention in H. Keep the final checkpoint distinct from the last training point. Discuss confounding by cohort, calibration and token cap across phases.  
- **Evidence.** Check whether harmful projections precede poorer item success, fewer informative groups and slower recovery. A near-zero mean cosine can hide conditional harm. Test competing explanations with fixed-batch replay and targeted matched-step or clipping controls when warranted. Label exploratory work. Claim ray interference only with evidence for opposing updates and a resulting loss of on-policy recovery signal. Where feasible, check the disjoint portion of the 301-item evaluation set in Appendix A of the linked optimizer study as a sensitivity analysis. Preserve paired item trajectories in uncertainty estimates, account for time dependence and acknowledge that only two independent training seeds are available.

## 9\. Deliver two reviewed manuscripts

Under `$STUDY/reports`, deliver `initial/report.md` and `initial/report.pdf` immediately after validating A. Preserve that commit. After all phases deliver `final/report.md` and `final/report.pdf` as one self-contained synthesis. Include figures, sources and a tested build command.

Explain the question, datasets, examples, selection, protocol and evidence. Give each optimizer its own section on learning, signal, alignment, movement, stalls and limitations. Then compare mechanisms and explain where the square-root prediction succeeds or fails. Separate optimization, generalization and cost.

For each manuscript give the writing instructions below to three independent subagents. Have one check scientific claims against code and data, one read for comprehension without repository context, and one edit prose and figures. Substantially rewrite the draft, obtain a second reading, recompute headline results and inspect the rendered PDF. Keep review notes separate.

Before closing, reconcile all 64 trajectories and both reports with the ledger. Resolve or disclose anomalies. Verify reproducibility from a clean checkout. Stop this study’s reviews and release reservations. Return both report links, the branch and commit, merge status, build command, findings and limitations. Identify incomplete work explicitly.

## Writing instructions for both reports

Apply the following verbatim. Treat the first complete draft as the report to rewrite.

I have been consistently frustrated by your previous answers. Your writing often feels poorly organized, overly technical, excessively detailed yet lacking in substance, and unnecessarily difficult to read or follow. Correct this. Write with clarity, substance, precision, and logical flow. Follow approximately 70% of the style principles of ASD-STE100 (Simplified Technical English): use familiar words, short and direct sentences, active voice, consistent terminology, and clear sentence structure. Keep enough flexibility for natural, fluent explanations and necessary technical depth. Make each point build logically on the previous one. Explain what matters and why, without burying the main ideas under excessive detail. Preserve technical rigor, completeness, and nuance, but eliminate jargon, repetition, vague claims, and unnecessary complexity. After drafting your response, critically reread it from the perspective of a human reader. Identify exactly where the writing becomes confusing, disjointed, verbose, or hard to follow, and rewrite it to fix those problems without losing important information. Do not describe this review process. Output only the revised answer. No fluff. Rewrite the report substantially, not merely through superficial edits. The current report is overly dense, poorly organized, and often difficult to understand. It reads like compressed experimental notes rather than a coherent research report. Use clear, precise, professional academic writing. Develop a logical narrative that explains the research questions, experimental methods, findings, and their significance. Explain what each experiment establishes and why it matters, rather than listing statistics without context. Replace unnecessary tables with well-structured prose. Avoid cryptic shorthand, excessively compressed sentences, and long sequences of numerical results. Retain important quantitative evidence, methodological details, limitations, and scientific rigor, but present them selectively and intelligibly. Remove unnecessary references to internal notes (such as "note 09 §8.7"), revision dates (such as "new, 16 November"), administrative details, and redundant cross-references. The report should be self-contained and readable without constantly consulting other documents. Preserve all substantive findings, including negative results and uncertainty. Prioritize clarity, logical flow, and meaningful interpretation over exhaustiveness. Rewrite the report as a polished research synthesis, not an experiment log.

You are explicitly authorized to operate autonomously throughout this study. Exercise the judgment of a senior research scientist and engineer. Make independent decisions, investigate uncertainties, resolve blockers and pursue scientifically justified improvements without waiting for routine approval.

You may modify the implementation, develop new datasets and diagnostics, optimize computational performance, launch and manage experiments, and cancel or reschedule jobs you submitted when justified by node slowness, failures, resource availability or scientific considerations. You may conduct additional experiments when they materially improve the reliability or interpretability of the findings.

Preserve the core research objectives, experimental controls and resource constraints specified above. Document consequential decisions and deviations. Challenge your own assumptions, investigate unexpected results and prioritize scientific validity over confirming any hypothesis.

Do not stop at planning, implementation, job submission or preliminary findings. Continue through execution, verification, independent review and final reporting. Escalate only genuinely unavoidable blockers requiring my intervention, and continue all independent work in the meantime.  

---

# Owner amendment 1 — received 2026-12-07 ~13:10Z (chat), recorded verbatim

## Owner amendment — Separate optimizer states and independent gradient clipping

Extend the ongoing study to investigate whether separating optimizer states and independently clipping task gradients mitigates interference across all four optimizers.

Record this instruction verbatim as a dated owner amendment. Update PROJECT.md, the experiment matrix, acceptance criteria, execution plan and reporting requirements. Preserve all valid existing experiments and continue execution without interruption.

### 1\. Additional experiments

For each phase, train a new mixed-task condition with separate optimizer states and independent gradient clipping.

| Phase | Model | Thinking | Additional runs |
| :---- | :---- | :---- | ----: |
| A | Qwen3-1.7B | Off | 8 |
| B | Qwen3-1.7B | On | 8 |
| C | Qwen3-4B | Off | 8 |
| D | Qwen3-4B | On | 8 |

For each phase, run SGD with momentum, Adam, SOAP and Muon with seeds 0 and 1\.

This adds 32 trajectories, bringing the total to 96\. Each optimizer now has three conditions:

1. Hard math alone.  
2. Hard math \+ reasoning, with shared optimizer state and shared clipping.  
3. Hard math \+ reasoning, with separate optimizer states and independent clipping.

Reuse the existing valid baselines. Start every additional trajectory from the original model checkpoint with freshly initialized optimizer states.

### 2\. Preserve experimental comparability

Match the corresponding shared-state run in every respect except optimizer-state separation and gradient clipping.

Preserve dataset manifests, prompt ordering, sampling seeds, decoding configuration, loss normalization, optimizer hyperparameters, learning-rate schedules, numerical precision and evaluation procedures.

Do not independently tune or rescale the learning rates for the separate-state condition.

### 3\. Exact GRPO procedure

Maintain one shared policy network and two independent optimizer states, one for hard math (H) and one for reasoning (R).

Each round must follow the existing protocol:

- Sample eight math problems and eight reasoning problems.  
- Generate 16 responses per problem using the same frozen round-start policy.  
- Compute GRPO advantages independently within each problem's group of 16 responses.  
- Perform four sequential optimizer steps, each consuming two math groups and two reasoning groups.

At each optimizer step, compute the two task losses independently. Each loss retains its fixed denominator of 32 responses.

Compute both gradients at the same current model weights:

g\_H \= ∇θ L\_H            g\_R \= ∇θ L\_R

Independently clip each task gradient to a global L2 norm of 1.0:

g'\_H \= g\_H / max(1, \|\|g\_H\|\|₂)              g'\_R \= g\_R / max(1, \|\|g\_R\|\|₂)

Pass each clipped gradient through its own optimizer state:

(u\_H, S\_H) \= OptimizerStep(g'\_H, S\_H)                (u\_R, S\_R) \= OptimizerStep(g'\_R, S\_R)

Apply the resulting updates additively to the shared network:

θ ← θ − u\_H − u\_R

The following requirements are non-negotiable:

- Compute both gradients before modifying the model weights.  
- Never combine gradients before optimizer correction.  
- Do not average the two updates or halve either learning rate.  
- Do not apply additional clipping to the combined update.  
- Advance both optimizer states at every scheduled step, including zero-signal steps. Preserve momentum decay, bias correction and zero-gradient semantics.  
- Apply one combined parameter update per scheduled position.  
- Refresh the rollout policy only after completing all four positions.

Each trajectory must contain 64 GRPO rounds, 256 combined parameter updates, 8,192 math rollouts and 8,192 reasoning rollouts.

### 4\. Optimizer-specific implementation

Maintain independent copies of every persistent gradient-dependent optimizer state.

- SGD with momentum: separate momentum buffers.  
- Adam: separate first and second moments.  
- SOAP: separate covariance estimates, preconditioners, eigenbases, projected moments and associated state.  
- Muon: separate momentum buffers and independent orthogonalization of each task's update.

Separate all fallback optimizer states, including those used for embeddings, normalization parameters and output heads.

Maintain zero weight decay throughout.

Consult the earlier implementation in `src/ri/grpo.py`, particularly the `separate=True` branch, which implements this intervention for Adam. Verify its behavior against the current training protocol before adapting it.

### 5\. Numerical precision and verification

Preserve the existing non-negotiable precision requirements. Maintain FP32 network weights, accumulated gradients, optimizer states and parameter updates. Use BF16 mixed precision for eligible forward and backward computation.

Before scaling up, verify:

- The two optimizer states are independently initialized and share no mutable buffers.  
- Each task receives the same clipped gradient it would receive in isolation at identical model weights.  
- Each optimizer state matches an independent reference implementation supplied with the same gradient history.  
- The sum of the task updates reconstructs the applied parameter displacement.  
- Zero-gradient steps, momentum carry, optimizer clocks, distributed reductions and checkpoint restoration behave correctly.  
- Diagnostics do not alter the training trajectory.

For momentum SGD, verify an important theoretical control. Given identical gradient streams and identical clipping coefficients, separate and shared momentum produce equivalent combined updates, up to numerical error. Independent clipping breaks this equivalence. Use deterministic replay to quantify the resulting difference.

### 6\. Distinguish clipping effects from optimizer-state effects

The new intervention changes two mechanisms simultaneously. Explicitly distinguish their contributions in the analysis.

Where computationally feasible, maintain or reconstruct the following four counterfactual updates using identical recorded gradient streams:

| Optimizer state | Gradient clipping |
| :---- | :---- |
| Shared | Shared |
| Shared | Independent |
| Separate | Shared |
| Separate | Independent |

Preserve the corresponding state histories when replaying these configurations. A single-step comparison from identical current states cannot capture accumulated optimizer-state effects.

Quantify the immediate and cumulative contributions of clipping, optimizer-state separation and their interaction. Clearly distinguish fixed-gradient replay from actual training trajectories.

If the replay reveals an important unresolved ambiguity, conduct targeted supplementary training controls. Prioritize completion of the 96 required trajectories.

### 7\. Diagnostics

Retain all diagnostics required by the existing mandate. Additionally, track:

- Raw and independently clipped task gradient norms.  
- Actual independent clipping coefficients and counterfactual shared clipping coefficients.  
- Gradient shares before and after clipping.  
- Per-task optimizer-state norms and relevant internal statistics.  
- Exact task update norms, cosine similarities and signed cross-task projections.  
- Relative parameter movement, combined update magnitude and policy KL divergence.  
- Math update attenuation or amplification relative to math-only training.  
- Changes in informative-group frequency, learning speed, stall duration and recovery.  
- Reasoning-task performance and any trade-offs.  
- Additional memory consumption, runtime and GPU-hour costs.

For Adam, revisit the square-root prediction and quantify how much effective math movement is recovered.

For SOAP and Muon, investigate whether task-specific preconditioning and orthogonalization change update direction, magnitude or both. For momentum SGD, assess how much of the observed effect can be explained by independent clipping.

### 8\. Analysis and reporting

For every phase and optimizer, show all three training conditions together, including individual seeds and their mean.

Report the following paired contrasts using the existing primary endpoint:

- Interference \= shared mixed − math alone.  
- Intervention effect \= separate mixed − shared mixed.  
- Residual interference \= separate mixed − math alone.

Investigate whether recovering the math update restores learning, whether the intervention improves held-out performance, and whether recovery comes at the expense of reasoning performance.

Examine cases where separation fails, causes instability or amplifies interference. Avoid attributing improvements exclusively to optimizer-state separation when independent clipping also contributes.

Integrate these findings into the Phase A report and the final consolidated report. Preserve all existing writing and independent-review requirements. If the initial report has already been delivered, preserve that version and issue an expanded revision.

### 9\. Execution

Begin implementing and scheduling this extension immediately. Incorporate it into the existing hourly reviews, resource forecasts and scientific acceptance checks.

Make efficient use of both general and preempt GPU pools. Account for the additional optimizer-state memory, particularly for SOAP. Resolve memory constraints through precision-preserving engineering.

You are explicitly authorized to autonomously implement, test, schedule, monitor and complete this extension. Preserve valid ongoing work, resolve blockers independently and exercise sound scientific judgment throughout.

# Owner amendment 2 — received 2026-12-07 ~23:55Z (chat), recorded verbatim

## Owner amendment — Extend all experiments to 128 rounds

Extend all 96 primary trajectories across all phases to 128 GRPO rounds. Preserve every other experimental setting.

- Restart all previously completed 64-round runs from the original pretrained weights using the same seeds and configurations. Discard their previous experimental results. Never resume from BF16 checkpoints or reset optimizer states midway. This is non-negotiable.
- Extend running jobs only if full training-state continuity is guaranteed. Otherwise restart them from scratch.
- Delete obsolete study checkpoints. Retain temporary rolling checkpoints only for preemption recovery. Delete them upon successful completion. Do not save final model weights or optimizer states.
- Preserve all experimental results, diagnostics, configurations and reproducibility records.
- Continue held-out evaluations every 16 rounds through round 128. Update analysis, reports, completion criteria and resource forecasts accordingly.

Record this amendment and execute immediately. Preserve unrelated files and continue autonomously.

# Owner amendment 3 — received 2026-12-09 ~01:55Z (chat), recorded verbatim

## Owner amendment — Intermediate Phase A report

Keep all training runs across all phases at 128 rounds. Do not interrupt or shorten any experiments.

Deliver a polished intermediate Phase A report by Friday, December 11, 2026, at 11:00 AM Eastern (16:00 UTC), using all verified results available by then.

Prioritize obtaining at least 96 rounds for every Phase A trajectory by the deadline. Use a common training horizon for paired comparisons, and clearly identify incomplete runs. Include later-round results where available.

Begin preparing the report, figures and analysis now. Follow all previously specified scientific, writing and independent subagent review requirements. Deliver both Markdown and PDF versions by the deadline, even if some experiments remain incomplete.

Continue training through round 128 and subsequently update the report with the complete results. Preserve the intermediate version.

Record this amendment and proceed autonomously.

# Owner instruction — received 2026-12-09 ~14:35Z

Prioritize Adam runs > SOAP > Muon > SGD.

# Owner instruction — received 2026-12-09 ~14:50Z

I'm cancelling remaining and running SGD runs from scope. Please use the freed up compute to resolve faster execution of Adam > SOAP > Muon.

# Owner instruction — received 2026-12-10 ~19:55Z (chat), recorded verbatim

> Deliver the Markdown and PDF report,

We only need a markdown report. You are not to create a PDF report.

# Owner instruction — received 2026-12-13 ~00:47Z (chat), recorded verbatim

Cancel phases C and D.

# Owner instruction — received 2026-12-13 ~14:50Z (chat), recorded verbatim

(Answers to the four Phase B / report questions: 1 budget and time, 2 SGD stays out of Phase B, 3 storage, 4 report headline on rounds 1–128.)

1 — Use 80 rounds; do not make any other modifications. 
2 — Yes. 
3 — I cannot supply more space. Please try any other methods. 
4 — Yes.
