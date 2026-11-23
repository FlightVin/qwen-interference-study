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

## 4. Standing instructions from the same session

- Commit to `main` and push after every change.
- The agent may act without prompts as far as `.claude/settings.json` allows.
