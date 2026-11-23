# Independent review, 2026-11-23

I recomputed these numbers from rounds.jsonl, run.json and eval_r*.json with my own scripts. I did not use reports/build. For h, u and usep I used the -x64 folders, after confirming that rounds 1-48 are byte-identical to the base folders.

## Claims

| Claim | Recomputed | Verdict |
|---|---|---|
| 1. u R per block is 0.13-0.38, except s3 block 1 = 0.79 | s2 0.15-0.33; s3 b1 0.79, then 0.13-0.30; **s4 b1 = 0.44**, then 0.19-0.38 | **Partly disagree**: s4 block 1 is a second exception |
| 1. s3 t=1: hard and comp parts large and opposite | norm_hard 0.436, norm_comp 0.441, cos -0.986. In s4: 0.214, cos -0.945 | Agree. s4 block 1 without t=1 is 0.13 |
| 1. s3 block 1 without t=1 is about 0.19 | 0.194 (h has no update at t=1, so h's block total is unchanged) | Agree |
| 2. Success 33-48 / 49-64 and recovery ratios | All values match to 0.1 (recovery 2.19/1.02/0.33 and 1.32/0.67/-0.16) | Agree |
| 3. usep R is 0.72-1.34 | s2 0.72-1.34, s3 0.74-1.06, s4 0.83-1.22 | Agree |
| 4. Yoked arms match u's success within about 1.2 points in 33-48 | hyoked s2 -0.9, s3 -0.6; hyoked2 -1.2 | Agree. In 49-64, hyoked s3 is 4.0 vs u 7.8 (-3.8) |
| 4. U ratio within 15% except the listed blocks | Listed blocks are 0.72, 1.21, and 0.79/0.82; all others 0.86-1.10 | Agree |
| 5. Dose: hlr05 3.8, h 9.7, hlr2 8.1, hevent 8.5; ΣU 1.81 vs 1.67 | 3.8 / 9.7 / 8.1 / 8.5; 1.812 vs 1.674 | Agree |

## (a) Alternative explanations

- **Different problems sampled:** ruled out. hard_ids are identical in h, u and usep for all 64 rounds in every seed. Note that the rollouts still differ from round 1: on the same problems, h-s3 got 1 correct and u-s3 got 4.
- **Fewer gradient arrivals:** ruled out for the early blocks. Arrivals in blocks 1-3 (h vs u) are 31 vs 37, 38 vs 30 and 39 vs 35 for s2/s3/s4. What differs is the update size per arrival: in rounds 1-16 the mean norm_hard is 0.022 in h vs 0.004 in u-s2. The later gap in arrivals (for example s2 blocks 5-8: 77 vs 47) follows from u's lower success rather than causing it.
- **Truncation and answer length:** these do not explain the gap. In rounds 33-64, u truncates least (0.5-2.5%) and h truncates more (1.2-8.3%). Answers get longer as the arm learns.
- **Global clip:** in u the hard clip coefficient is 0.35-0.66, vs about 1.0 in h and usep. With a shared Adam state the scale should mostly cancel. unoclip-s2 (12 rounds) still gives R = 0.11/0.22 vs u's 0.15/0.24, so clipping is not the cause. However, usep changes both the clipping and the Adam state at once, so the two are confounded there.

## (b) Why usep-s4 does not recover

usep-s4 tracks the other usep seeds through block 3 (5.3%), then stalls: blocks 4-8 are 6.4/6.1/9.2/8.4/8.6, vs 10-20 in s2 and s3. Its R stays at 0.83-1.22, so the hard step is restored, but learning still does not follow.

Differences from the other usep seeds:
- More hard-gradient spikes before clipping: 5 steps above 1.5 (rounds 23: 4.9, 29: 26.4, 47: 28.3), vs 0 in s2 and 1 in s3. h-s2 also has spikes (22.3 at round 52) and still learns, so spikes alone are not sufficient.
- Fewer mixed groups in 33-64: 62, vs 88 and 73.
- Lower truncation (5.8%) and higher entropy (0.26 vs 0.15-0.20).
- Correct answers concentrate on different problems: omni-2543 has 31 correct, while omni-1391 and omni-2215 (solved 47-54 times in other runs) have 19 and under 10.

On held-out problems, usep-s4 is also worst of the usep seeds (mean pass@1 3.3%). This looks like ordinary seed variance with n=3, not a separate mechanism.

## (c) Robustness of "success"

- The hard pool is only **32 problems, the same 32 in every seed and arm**. Each problem is seen 8 times in 64 rounds, and no new problems appear after round 32.
- Problems with at least one correct answer in rounds 33-64: h 26-28, u 25-29, usep 25-27. Problems solved at least once over the whole run: 26-31.
- The top 3 problems account for 32-45% of correct answers. With them removed, success in 33-64 is still h 7.9/12.5/10.7, u 2.6/5.1/5.7, usep 12.9/9.8/5.1, so the ordering holds.
- Per problem (32 problems), h beats u on 22/19/18 problems and loses on 6/9/10. usep beats u on 23/19/14 and loses on 4/11/16.

## (d) Data integrity

- Clean: no missing or duplicate rounds and no NaN or Inf values.
- Every round's U_hard, arrivals, correct counts and share agree with its per-step and per-group fields.
- The optimizer step counter t is continuous.
- Minor: runs were made at different code commits (for example, usep-s2-x64 at 9b0cfae vs h/u-s2-x64 at c4a9680). I did not check that these differences have no effect on behaviour.

## Most important caveat

"Hard success" is training reward on the same 32 problems, revisited every 8 rounds. It measures fitting to the training set, not general ability.

The held-out effect is much weaker. Mean held-out pass@1 over rounds 40-64 (32 problems x 8 attempts) is h 4.8/3.5/7.1, u 2.4/3.2/4.9, usep 5.9/6.2/3.3. The means are h 5.1, u 3.5 and usep 5.1, and the seeds overlap (s3: h 3.5 vs u 3.2).

Report the interference effect as an effect on training fit. Report recovery as about 1 in 2 of 3 seeds, and do not cite an averaged recovery ratio.
