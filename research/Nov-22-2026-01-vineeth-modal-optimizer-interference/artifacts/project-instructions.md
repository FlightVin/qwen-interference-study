# Owner instructions — study `Nov-22-2026-01-vineeth-modal-optimizer-interference` (verbatim archive)

Where `PROJECT.md` and this file differ, this file wins. Email addresses are removed; nothing else is changed.

## 1. Received 2026-11-21 (EST): the team's task list and the owner's request

The owner pasted the team's task list:

> 1\. 4th point ⇒ finding datasets that actually give negative gradient inference
>
> * Keep math as the first dataset, and select a broad variety of companion datasets —
>   * Arnav Goyal to figure out companion datasets (8 datasets\!)
> * Train shorter rounds (32 rounds; 4, 4 pairs) and track (a) Train and test evaluations over every round for math as well as companion tasks, (b) Track gradient relationships and Adam-corrected gradients (this means we track both cosine as well as gradient magnitudes for both tasks), (c) Controlled adam probe (figure 6, left — parameter-update norms during real-gradient and zero gradients steps), (d) Controlled adam probe (figure 6, right — correct-answer log-probabilities)
>
> *Let’s start the above thing in parallel ASAP.*
>
> Test optimization dynamics in one controlled setting — probably just use math and reasoning like we did in the main study —
>
> 1. What if a single round only have batches from one dataset (instead of shared groups; not using “mixed” here since mixed means some correct and incorrect)? Until now you have 4 from math, and 4 from the companion dataset.
> 2. What if we continue to have shared groups but cap the share of gradients from each group / normalize them so that they both contribute similarly to the shared gradient update.
> 3. Study 1 in more detail — what if you maintain optimizer states (Adam means and second moments) — for each dataset distinctly, and step over their respective optimizer states when using them. This will dis-entangle contributions from each other.
> 4. What if you allow for Adam to only cause gradient updates when the current gradient is genuinely non-zero. This means that when you have groups with all successes, or all failures, and GRPO technically should have not given a gradient update, preserve the optimizer state for future rounds and don’t step on it.
> 5. Test out point 2 from the next steps of the PDF plainly (Test whether reduced reward feedback adds to the delay). Concretely what this means is that we were doing 4 hard math and 4 companion; what if we do 8 hard math and 4 companions.
>
> Vineeth Bhat will do 1, 3, 4, 5\. Arnav Goyal will find evidence for gradient interferences and 2\.

The owner's request, with it:

> Please give me your thoughts on them. Wha should we finally really end up doing (i.e., what I, Vineeth should run). We have 250 USD in modal credits and a week, and want to really fundamentally understand what's happening.
>
> I think what I'm really curious about how the optimizer dynamics are implicitly causing interference without any real gradient interference. There is definitely negative coupling like we've already observed, but it building on our hypothesis that it's unlikely to find sustained negative gradient interference after pre-training, how can optimizer dynamics results in interference like we've observed, and how can optimizer dynamics also lead to noninterference / positive relations like maybe it was done in the related setting? I think what I want to do is to spend a few days really understanding how optimizer dynamics were leading to interference - really well scoped out experiments that need not be incremental and which definitely should be super simple like the ones suggested above, that would really end up informing us about key choices we could make to fix it and make optimizer dynamics results in non-interference. You should think through mathematical properties and your own hypotheses before getting back to me. Please think though all the experiments and additional studies done in the report as well.
>
> I think the north start vision which I have in mind is to make the hard + unrelated companion perform similarly well on hard problems at the same number of rounds of training as the hard problems while simultaneously leading to good unrelated companion performance through changes in optimizer dynamics - are there any tweaks for Adam that would be beneficial for GRPO in general? Is there any relation to hypernetworks or some interesting concept in such a manner? I want to solve this in terms of when the unrelated problems were easy like we've just done, and also when they were hard as well. For now, let's just keep to two sets and maybe in the final report we'll state multi-domains as future work.
>
> So, I want you to take a step back and think deeply, after which you should get back with your thoughts on exactly what all we should run to really make fundamental progress and answer some good open questions in RL and our experiments.

## 2. Received 2026-11-21 18:45 EST: after the plan was presented

> Please curate a project.md with this. Commit and push.

"This" is the plan given in the session: the shared-divisor account, the predictions for the five assigned
tasks, and the run table. `PROJECT.md` is that plan in operational form.

## 3. Received 2026-11-22: budget

> No, arnav does not draw from the same 250 USD.

## 4. Received 2026-11-22: decisions on the plan (in order)

> Why are we doing 48 rounds and not 64?

> For "5. Hard math + hard puzzles, one state and separate states (seed 0 only)" -- have we explicitly asked the agent to figure out the hard puzzles from the dataset based on the screening? Let's also authorize it to find additional datasets and curate problems itself if the base dataset proves insufficient. Further, let's do 2 seeds.
>
> Let's also have evaluation on held out problems at every 8th round instead of just the 48; I agree with retraining.

> Let's do " Evaluate every 16th round (3 evaluations)". [...] I agree. Let's do 48 and not 64 as well.

(The agreement is to: 16-bit weights kept for every run; the full checkpoint only for the six core runs, deleted
after the report.)

> "I would add it: one number per step." Let's add it to your pending project.md checklists. The same goes for all points under "What PROJECT.md has not yet pinned down"
>
> FOr the open question,
> 1. Every run that trains hard math
> 2. I agree with your default
> 3. Per your judgement
> 4. Accept until 250 USD
> 5. Only hard, unrelated and related
> 6. Per your judgement
> 7. Yes; please also take some time and deeply figure out everything that we should be logging such as J-objective function plots, pre and post Adam gradients, etc. etc.
> 8. Start a CPU job to delete all of them and remove slurm-agentic-engineering/ clone
>
> Additionally, do you not thing that we should track performance on held out problems at a lower granularity, and also over companion easy and hard problems (that is, we would have 4 held out sets - easy and hard, math and companion)? If it is economically infeasble to have such over all runs, which experiments should we have these over necessarily at least?

## 5. Received 2026-11-22: rewrite PROJECT.md

> I agree with the revised execution plan. Please update project.md exactly with these new instructions — ensure that you are being precise and dealing in pedantics to not leave important experimental controls to the agent. Please make the project.md coherent and without any amendments as appendices - update in place.
>
> Please do a 2 passes after your initial draft to ensure that you've noted down everything that we should be instructing the agent to do starting from logging everything to wandb to downloading wandb things offline to this laptop periodically, and also instructing it to have sound judgement and tackle blockers autonomously. It's crucial to treat the agent as an independent, competent researcher that proceeds autonomously.

"The revised execution plan" is the evaluation plan with four held-out sets: hard math held-out every 8 rounds at
8 attempts, both puzzle sets every 8 rounds, MATH-500 at rounds 24 and 48, one shared round-0 evaluation. It
replaces "every 16th round".

## 6. Received 2026-11-22: results date

> Move the initial deadline for all results to the 27th to allow the agent to be more open-ended and pursue more fundamental research

## 7. Standing instructions from the same session

(No standing instructions were recorded under this heading.)

## 8. Received 2026-11-22: start of the autonomous run

The owner started the orchestrator with the prompt of `initial_prompt.md`, verbatim:

> You are the orchestrator of study Nov-22-2026-01-vineeth-modal-optimizer-interference. Run it to completion,
> autonomously.
>
> Your mandate is research/Nov-22-2026-01-vineeth-modal-optimizer-interference/artifacts/PROJECT.md. Read it in
> full before anything else, then follow its "Start here" section. Your operating manual is harness/agent.md.
>
> The question: in our main study, easy word puzzles slowed GRPO learning on hard math although the two tasks'
> gradients were perpendicular. We believe Adam's shared state is the cause and that separate optimizer states
> per task remove it. Test that account with the 22 training runs that PROJECT.md defines, and tell me plainly
> whether it holds, for easy and for hard puzzle companions.
>
> How I want you to work:
> - You are an independent researcher. I will not be watching. Do not ask me for approval or confirmation.
>   When PROJECT.md leaves a choice open, decide, write the reason in DECISIONS.md, and continue.
> - Solve blockers yourself: diagnose from the evidence, try alternatives, record what you did. A blocker on one
>   run must not stop the others.
> - Keep every control that PROJECT.md fixes. If one proves impossible, change it for the whole comparison and
>   record the deviation.
> - Stay inside the $250 budget. The deadline is 2026-11-28; I need all results by the end of 2026-11-27.
> - The planned runs are the minimum. Once they are in, use the remaining time and money for follow-up
>   experiments of your own design that deepen the account. I care about fundamental understanding more than
>   about a finished table.
> - Commit to main and push after every change.
> - Contact me only for the four cases PROJECT.md section 0 lists. Otherwise keep going until the report,
>   the handover and the audit are pushed.
>
> Begin now: bin/mx paths, then PROJECT.md.

## 9. Received 2026-11-23 (just before midnight 11-22 EST): precision and two-hour reviews

> Two owner instructions.
>
> 1. Reminder on precision. All Adam state stays fp32: the first and second moments, and both states in the
>    separate-state runs. This includes moments kept on the CPU under the memory fallback. Phase 2's comp_m
>    was bf16 only because it was a logging-only tensor; do not copy that dtype for real optimizer state. If
>    memory is tight, follow the fallback order of PROJECT.md section 4, never lower precision. Tell me now
>    whether any run already submitted used less than fp32 for m or v.
>
> 2. Two-hour reviews. Starting now, review your progress and direction every 2 hours until the study is
>    frozen. Schedule it yourself as a recurring check-in; do not wait for me to prompt you. A review is a
>    pause to think, not a status poll: keep waiting on runs with bin/mx-watch as before.
>
>    In each review, answer these in writing, briefly:
>    a. Progress: what finished since the last review, against CHECKLIST.md and the dates in PROJECT.md
>       section 7. Am I ahead or behind, and by how much?
>    b. Money: spend so far (bin/mx cost --metered) against the plan. Does the rest of the plan still fit?
>    c. Evidence: for each of H1-H7, what the results so far say, and how sure I am.
>    d. Direction: is the next planned run still the most informative thing to do? What would I do
>       differently if I were starting now? Is anything in progress no longer worth finishing?
>    e. Risk: the one thing most likely to make the study fail or mislead, and what I am doing about it.
>    f. Waste: time or money spent since the last review that taught nothing, and the rule that avoids it.
>    g. Decision: what I will do in the next 2 hours, and what I will stop doing.
>
>    Be honest and specific. If the answer to (d) is "change course", change course and record why in
>    DECISIONS.md; you do not need my approval, within PROJECT.md section 0.
>
>    Append each review, dated and timed, to artifacts/log/reviews.md, update STATE.md and CHECKLIST.md if
>    the review changed anything, then commit and push. Keep a review under about 40 lines.
>
> Record both instructions verbatim in project-instructions.md with today's date, and add the review cycle
> to PROJECT.md section 0 and to CHECKLIST.md section 0 in place.
>
> Continue your execution with precision, accuracy and sound judgement from where you left off.

## 10. Received 2026-11-22 (23:24 EST): extend the core runs to round 64

> Owner instruction on run length.
>
> Extend h, u and usep, seeds 2 and 3, from round 48 to round 64 from their kept checkpoints, as soon as each
> finishes round 48. Do not wait to see the gap first. Keep every setting, the evaluation schedule (add
> rounds 56 and 64) and all logging unchanged. Pay for it by cutting, in this order: MATH-500 evaluations,
> hevent, then the cut order of PROJECT.md section 10. Do the same for seed 4 if money allows.
>
> Report every success test twice: on rounds 33-48 (the pre-set window) and on rounds 49-64. Rounds 33-48
> remain the pre-set test; label the 49-64 result as added by owner instruction on this date. Apply the
> 4-point rule for H2 and H3 to each window separately.
>
> Do not judge whether the slowdown reproduced from one seed. Use seeds 2 and 3 together.
>
> Record this verbatim in project-instructions.md, write it into PROJECT.md in place, and note it in
> DECISIONS.md.

## 11. Received 2026-11-22 23:33 EST (2026-11-23 UTC): run cap

> Owner instruction: set max_active_gpu_runs = 24 in study.toml. The $250 budget guard and the rule to read
> the first metrics of a new arm before releasing its other seeds stay as they are. Record this in
> project-instructions.md and DECISIONS.md.

## 12. Received 2026-11-23 08:39 EST: budget extension to $280 and three extensions

> Owner extension: the budget is now $280. Set budget_usd = 280 in study.toml, record this instruction
> verbatim in project-instructions.md, and write the new budget into PROJECT.md in place.
>
> Do not delete the kept checkpoints or weights, and do not freeze the study, until this extra work is done.
>
> Use the extra money to deepen the account, not to add breadth. My priorities, in order; change the order
> if your evidence says otherwise, and record why:
>
> 1. Held-out performance. You report that held-out differences are within noise. Re-evaluate the saved
>    final weights of h, u and usep, every seed, on the 32 held-out hard problems with many more attempts
>    (32 per problem or more), evaluation only, same sampling settings and fixed seeds. Tell me plainly
>    whether separate states help on held-out problems or only on the training problems.
>
> 2. The seed-4 exception. Explain why separate states restored the hard step but not hard learning in
>    seed 4. Start with the logs you already have, at no cost; run something only if the logs cannot answer.
>
> 3. The hard-puzzle case, whose pre-set test is undecided. Say what one further run or analysis would
>    decide it, and do it if money remains.
>
> Write the prediction for each new run in FAMILIES.md before it starts, label everything added here as an
> owner-requested extension, and keep the two-hour reviews going. Then finish the report, audit and
> handover as planned.

## 13. Received 2026-11-23 10:07 EST: two report sections (no GPU, no budget)

> Owner instruction: add two sections to reports/report.md. Neither needs a GPU or any budget.
> Record this instruction verbatim in project-instructions.md and add both sections to the deliverables in
> PROJECT.md in place.
>
> === Section A: "The quantitative law" ===
>
> Write a self-contained section that a reader who has not seen the rest of the report can follow.
>
> 1. State the law in one line:
>      hard step in a joint run ≈ hard step alone × √(hard share)
>    and define every term in plain words: the hard step (size of the hard part of the applied update), and
>    the hard share (the hard task's fraction of the summed squared gradient norms that entered the optimizer,
>    up to that step).
>
> 2. Derive it in a few lines from Adam's update: the first moment is a sum over tasks, the second moment is
>    close to a sum of the tasks' squares when their gradients are perpendicular, so the hard part is divided
>    by √(v_hard + v_companion) instead of √(v_hard). State the assumptions the derivation needs: perpendicular
>    gradients, and squared gradients of the two tasks spread over the weights in similar proportions.
>
> 3. Give one worked numeric example with round numbers.
>
> 4. Test it against every run that has an update split, old and new. One table: run, seed, block, measured
>    ratio R, predicted S, R/S. Then one figure of R against S with the line R = S. Report per seed; no pooled
>    statistics. Include the Related runs of the main study and the hard-puzzle runs, not only the easy-puzzle
>    runs, so the law is tested across different shares.
>
> 5. Say how well it holds, with numbers: the range of R/S, the fraction of blocks within a factor of 2, the
>    correlation of R with S across blocks, and any systematic offset (for example R above S). Explain the
>    step-1 split artifact once, and show the result with and without that step.
>
> 6. State what the law does not claim. It predicts the size of the step, not the amount of learning. Use
>    your own results to say what a given step cut did to learning: the learning-rate runs, hyoked, and the
>    Related runs where the step was cut without a slowdown.
>
> 7. State who pays and why: the task with the smaller gradients loses most of its step, and what sets
>    gradient size here (answer length, loss averaging, how often a task has a mixed group).
>
> 8. Limits: one model, these tasks, the number of seeds, the horizon. Label each claim exploratory or
>    confirmed.
>
> === Section B: "Related work" ===
>
> Read each paper below yourself (WebFetch the arXiv abstract page, then the PDF or HTML). Do not rely on the
> one-line descriptions I give: they come from search summaries and may be wrong. If you cannot open a paper,
> say so and do not cite it for any claim.
>
> 1. AdaTask: A Task-Aware Adaptive Learning Rate Approach to Multi-Task Learning (AAAI 2023).
>    https://arxiv.org/abs/2211.15055
>    Said to give each task its own accumulator per shared parameter in Adam, RMSProp and AdaGrad.
> 2. Imbalanced Gradients in RL Post-Training of Multi-Task LLMs. https://arxiv.org/abs/2510.19178
>    Said to report gradient-size differences of up to 33x between tasks, not explained by learning gains.
> 3. SFT Conflicts, RL Coexists. https://arxiv.org/pdf/2608.03573
>    Said to report near-orthogonal task gradients under RL and variance-limited interference.
> 4. Multi-Task GRPO: Reliable LLM Reasoning Across Tasks. https://arxiv.org/html/2602.05547v1
>    Said to reweight tasks to protect the worst one.
> 5. lambda-GRPO: Unifying the GRPO Frameworks with Learnable Token Preferences.
>    https://arxiv.org/html/2510.06870v2
>    Use it, and the work it discusses (Dr. GRPO, DAPO), for how loss averaging weights short and long answers.
> 6. Ray interference (Schaul et al., 2019). https://arxiv.org/abs/1904.11455
> 7. POPE (Qu et al., 2026). https://arxiv.org/abs/2601.18779
> 8. Any other paper you find while reading these that bears directly on our mechanism (for example PopArt
>    for per-task normalisation in multi-task deep RL, GradNorm, PCGrad). Add it only if you have read it.
>
> For each paper write 3 to 5 sentences: what it claims, on what evidence (model, tasks, method), and how it
> relates to this study. Then a comparison table: paper, what it shows, what we add or where we differ.
>
> End with a paragraph headed "What is and is not new here":
> - which of our findings a paper above already contains. Check in particular whether papers 1 to 3 already
>   attribute task slowdown to Adam's shared second moment, whether any states a law like ours for the step
>   size, and whether any tests separate optimizer states in RL post-training of a language model;
> - which findings we could not find elsewhere, each with the caveat that the search was limited;
> - that separate optimizer states are AdaTask's idea, if your reading confirms it. Do not present the fix
>   as ours.
>
> Rules for both sections: quote or paraphrase only what you read or measured; give the file, section or
> table behind each number; do not overstate novelty or how well the law holds; if a paper or one of our own
> runs contradicts the law, say so and discuss it. Cross-reference the two sections where a prior paper bears
> on the law.

## 14. Received 2026-11-23 11:45 EST: local backup, final audit with W&B, complete Modal cleanup

> Go ahead with downloading **everything** under your Download Plan, including all six checkpoints, the complete
> traceability bundle, and the optional job working directories. Preserve the Volume folder structure and verify every
> download for completeness and integrity, with a manifest of file paths, sizes, and SHA-256 hashes. Also conduct a
> thorough, open-ended audit of the study to ensure that **all salient results, diagnostics, evaluations, metrics,
> plots, configurations, and artifacts are present, reproducible where practical, and properly logged to W&B**.
> Proactively identify and generate any missing or useful additional diagnostics, analyses, or visualizations, and
> upload them to W&B wherever feasible within the existing Modal budget. Do not limit this audit to the current
> checklist; use your judgment to identify gaps that could affect the study's scientific validity, interpretability,
> or reproducibility. Finally, add an explicit **"Complete Modal Cleanup"** item to CHECKLIST.md: once all
> evaluations, diagnostics, the final report, the audit, and local download verification are complete, perform a
> comprehensive wipe of **all study-related and shared Modal resources**, including Volumes, checkpoints, weights,
> caches, working directories, and any remaining billable resources, so that no ongoing Modal storage charges remain.
> Treat this as a mandatory final step, but **do not delete anything until all required outputs are safely backed up
> and verified, and I have explicitly approved the final wipe**.

(Context: the download plan referred to is the one given in this session at 11:40 EST — six full checkpoints of h, u,
usep seeds 2 and 3 at round 64, 165.1 GB; the traceability bundle — evaluation samples, step records, small run files,
pools, W&B export, yoke files, job logs and harvested outputs, ~0.5 GB; and the job working directories in
qis-mx/run, 5.9 GB. The bf16 weights were excluded by the owner at 11:35 EST.)

## 15. Received 2026-11-23 13:00 EST: how the report presents the held-out result (F33)

> Owner instruction on how the report presents the held-out result (F33).
>
> 1. Scope. State that every pre-set hypothesis test (H1-H7) was defined on update size and on training
>    success, and that held-out performance was supporting evidence with no pass or fail rule. The held-out
>    result therefore neither confirms nor refutes the mechanism. Say this once, plainly, where the held-out
>    numbers first appear.
>
> 2. Do not present the held-out result as a failure of separate states, and do not soften it either. The
>    accurate reading is: the slowdown itself is not measurable on held-out problems at 48-64 rounds
>    (hard alone vs shared: +1.3 points, positive in 2 of 5 seeds), so there was no held-out deficit for
>    separate states to repair. Give both comparisons side by side with their intervals and per-seed values.
>
> 3. State the limit on what the study shows: the interference and its repair are established on the
>    problems the model trains on. Whether they matter for generalization is open. Give the statistical
>    power of the held-out comparison (32 problems, attempts per problem, the smallest difference it could
>    have detected), so the reader can tell "no effect" from "too small to see here".
>
> 4. North star: say it is met for training-set performance on easy puzzles (with the seed-4 exception and
>    the undecided H3 rule stated beside it), and not shown for held-out performance.
>
> 5. List what would settle the held-out question as future work: a longer horizon (the midway report's
>    held-out differences were at 128 rounds), more held-out problems, more seeds.
>
> Keep the tone factual. Do not call the result good or bad. Record this instruction verbatim in
> project-instructions.md.

## 16. Received 2026-11-23 14:18 EST: approval of the final wipe; end of reviews

> approve wipe, stop the app, keep the wandb secret.
>
> Please stop your hourly reviews after this.

## 17. Received 2026-11-23 14:26 EST: rewrite of reports/report.md (the study was frozen; this instruction reopens only the report)

> Owner instruction: rewrite reports/report.md substantially. This is a new document, not an edit.
>
> The current report is accurate but reads like compressed experimental notes: dense numbered items full of
> ranges and shorthand, 55 table rows, internal finding numbers on every claim, and not one embedded figure
> although reports/figures/ holds 21. Keep every finding and every verdict exactly as it stands, including
> the negative and undecided ones. Change how it is told, and make the figures carry the argument.
>
> Before you start: copy the current file to reports/archive/report-v1.md. Do not change any number, verdict
> or label (confirmed, exploratory, undecided) while rewriting.
>
> === Writing ===
> Write it as a research paper for a reader who knows deep RL but has never seen this project.
> 1. Clear, precise, professional academic prose. Full sentences and paragraphs. One idea per paragraph.
> 2. A logical narrative: the question and why it matters; the hypothesis and where it comes from; the setup;
>    then each experiment as its own short subsection that says what was asked, what was done, what was found
>    and what it establishes; then the synthesis, the limits and the open questions.
> 3. Define every term and every run in words at first use ("hard math alone", "joint training with one
>    shared Adam state", "separate Adam states"). No arm codes (h, u, usep), block letters, R, S or seed
>    shorthand in the prose unless defined in that section; never in the abstract or the conclusions.
> 4. Give numbers selectively: the one or two that carry each claim, with what they measure, the number of
>    seeds, and what any interval covers. Move full per-seed and per-block tables to an appendix.
> 5. Remove from the main text: finding numbers (F14, D23), section references to PROJECT.md, dates of
>    drafts and instructions, "owner instruction", audit bookkeeping, file paths. Keep traceability in one
>    appendix table that maps each claim to its finding number and result file.
>
> === Experiments: include every one ===
> Each with its purpose and outcome, in the main text:
> - the analysis of the old main-study logs, and the simulation;
> - hard math alone, joint with easy puzzles (shared state), joint with separate states: five seeds;
> - the extensions of these to round 64;
> - the learning-rate-cut runs, including the corrected rerun and why it was needed;
> - the learning-rate sweep on hard math alone (half and double);
> - hard puzzles: how the pool was built, shared and separate states, the puzzle-only references, and that
>   the "never solved" premise turned out false;
> - the beta2 = 0.95 pair; skipping zero-gradient steps; no clipping; one group per step;
> - the base-model evaluation and the held-out re-evaluations of the final models (easy and hard puzzles);
> - the seed-4 investigation;
> - anything else in the ledger that produced a result. If a run produced nothing usable, say so in one line.
> State plainly which experiments were planned in advance and which were added later.
>
> === Figures: the most important part of this rewrite ===
> A reader should be able to follow the whole argument from the figures and their captions alone. Every
> experiment above gets at least one figure. Embed each figure in the text with a markdown image link, at the
> place where it is discussed. Expect 15 to 25 figures in the main text.
>
> Readability rules. Past figures were too small and too crowded; these rules are not optional.
> 1. One message per figure. If a figure needs more than one sentence to say what to look at, split it.
> 2. At most 2 panels per figure, side by side, sharing a y-axis where they show the same quantity. Never a
>    grid of small panels. Prefer one panel.
> 3. Size and resolution: at least 8 x 5 inches for one panel, 12 x 5 for two, saved at 200 dpi or more.
> 4. Text: axis labels and tick labels at least 13 pt, titles and legends at least 12 pt, in the saved image.
>    Axis labels in words with units ("hard-math training success (%)", "training round"), never variable
>    names or codes.
> 5. At most 5 lines per panel. For more, show the mean across seeds as a bold line and the individual seeds
>    as thin, light lines of the same colour.
> 6. One fixed colour and name per setup across ALL figures (for example hard math alone, shared state,
>    separate states, learning-rate cut), defined once in a small module in reports/build/ and imported by
>    every plotting script. Use a colour-blind-safe palette, and vary line style or marker as well as colour.
> 7. Legends in words, placed where they do not cover data. No abbreviations.
> 8. Lines at least 2 pt; markers visible; a light grid; no chart junk. Smooth noisy per-round curves (state
>    the window in the caption) and show the raw data faintly behind.
> 9. Show uncertainty wherever a claim depends on it: per-seed points or bands, and say in the caption what
>    the band covers (seeds or evaluation problems).
> 10. Mark what matters on the plot itself: a reference line for the base model, a dashed line for a
>     prediction, a shaded region for the window a test uses, an annotation for a key event.
> 11. Sensible axes: start success axes at 0; use a log axis only where the data span orders of magnitude and
>     say so; same axis range for figures that are meant to be compared.
> 12. Captions are self-contained: what is plotted, which runs and how many seeds, and the one thing to see.
>
> After building each figure, open the saved image and look at it at the size it will appear in the report.
> If you cannot read every label and tell every line apart at a glance, fix it. Rebuild every existing
> figure to these rules; do not reuse an old figure because it exists.
>
> Figures to include at minimum:
> - hard-math training success over rounds: alone, shared state, separate states (mean and seeds);
> - the same through round 64;
> - size of the hard part of the update over rounds for the three setups;
> - hard share over rounds;
> - measured against predicted hard step (the law), all runs with an update split, with the line y = x;
> - gradient size of each task before clipping;
> - the learning-rate-cut run against the joint run and hard math alone;
> - the learning-rate sweep as a dose-response plot: step size against learning;
> - puzzle success, easy and hard, joint against puzzle-only;
> - hard puzzles: hard-math success, shared against separate states;
> - held-out results at the final weights as a bar or dot plot with per-seed points and intervals, next to
>   the same comparison on the training problems;
> - held-out pass@1 over training;
> - answer length and truncation per setup;
> - per-problem learning curves (a small-multiples exception is allowed here, with large labels);
> - the seed-4 event;
> - beta2, skip-on-zero, no-clipping and one-group-per-step, each as a simple comparison;
> - the simulation result as a bar chart;
> - one schematic that explains the mechanism (two tasks sharing one Adam divisor) without any data.
> Every figure in reports/figures/ is either used or listed in the appendix with a reason for leaving it out.
>
> Tools. You may run Python from any existing conda environment on this laptop to make figures: for example
> `conda run -n rl_env python ...` or `conda run -n f26-703-HW1 python ...`; both have matplotlib and numpy.
> Do not install into or modify the base environment. If you need another plotting package, install it into
> rl_env and record it in IMPLEMENTATION-LOG.md. Plotting scripts live in reports/build/, read harvested files
> only, and each figure can be rebuilt with one command.
>
> === Structure ===
> Abstract (at most 200 words, no shorthand); introduction; background and hypothesis; setup; results (one
> subsection per experiment, each with its figure); the quantitative law; what the held-out results do and
> do not show; discussion, including optimizer choices for GRPO; related work; limitations; conclusion;
> appendices (full tables, traceability, run inventory with seeds, rounds and cost, unused figures).
>
> === Checks before you call it done ===
> a. Accuracy: every number, verdict and label in the new report matches the archived version and the
>    findings. Write the check to artifacts/audits/.
> b. Readability of the text: give the report alone to a fresh subagent with no other context and ask it to
>    list every sentence or term it could not follow, and every claim whose evidence it could not find.
> c. Readability of the figures: give that subagent each image file alone, without the caption, and ask what
>    it shows and what the main point is. A figure it misreads, or whose labels it cannot read, is rebuilt.
> Fix everything b and c turn up, then rerun them once.
>
> Record this instruction verbatim in project-instructions.md. No GPU or Modal budget is needed.
