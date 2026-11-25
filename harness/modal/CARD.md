# Modal card — facts the orchestrator must not forget

Purpose: the prices, limits and traps of Modal that decide how an experiment is written and what it
costs. Read it at every session start. Every line has a source and a date. Add a dated line when you
measure something new; correct a line by replacing it and noting the date.

Account: Modal workspace `kushal-for-vineethb`, profile `new`, environment `main` (from study 02, 2026-11-23;
workspace spending limit $251). Earlier: profile `vineeth-bhat` (studies 00–01; wiped 2026-11-23). Client 1.6.4.

## Prices (list price, USD)

Source: `modal billing rates`, 2026-11-21; unchanged on workspace `kushal-for-vineethb`, 2026-11-23. `mx submit` reads the current rates at every submission, so
this table is for planning only.

| Resource | Price | Note |
|---|---|---|
| T4 (16 GB) | 0.59 / h | self-tests only |
| L4 (24 GB) | 0.80 / h | |
| A10 (24 GB) | 1.10 / h | |
| **L40S (48 GB)** | **1.95 / h** | the GPU of the previous phases (Babel); default for GRPO runs |
| A100 40 GB / 80 GB | 2.10 / 2.50 / h | 80 GB: the phase-2 dataset screening ran here |
| H100 (80 GB) | 3.95 / h | |
| H200 (141 GB) | 4.54 / h | |
| RTX PRO 6000 | 3.03 / h | listed 2026-11-23 |
| B300 | 7.10 / h | listed 2026-11-23 |
| B200 | 6.25 / h | |
| CPU | 0.0473 / core / h | |
| Memory | 0.008 / GiB / h | |
| Volume storage | 0.09 / GiB / month | a 21 GB checkpoint kept for a month costs 1.89 |
| Network egress | 0.04 / GiB | listed 2026-11-23; downloads from a Volume to the laptop |

One L40S run with 8 cores and 64 GiB costs 2.84 / h. Reference from the midway report: one 128-round
run took 7–17 h on a Babel L40S, so 20–48 USD per run at that speed. Measure the speed on Modal with a
canary before you forecast a fleet.

## Limits and behaviour

| Fact | Source |
|---|---|
| One execution attempt lasts at most 24 h. A new attempt starts a new timeout. | docs `timeouts`, 2026-11-21 |
| Every Function can be preempted. Modal sends an interrupt, allows about 30 s, then restarts the Function on the same input. GPU Functions cannot be made non-preemptible. | docs `preemption` |
| A container that crashes (for example out of memory) is rescheduled, for a deployed app without limit. The runner therefore refuses attempt `attempts+1`. | docs `retries`; self-test `mx-smoke-resume`, 2026-11-21 |
| Volume changes are committed in the background every few seconds and at container exit. A container sees the Volume as it was when the container started. Two writers of one file: the last one wins. | docs `volumes` |
| The result of a call can be read for 7 days. `mx status` therefore records terminal states in the ledger. Run `mx status` or `mx harvest` at least once in the week after a run ends. | docs `job-queue` |
| A redeploy does not stop running calls (rolling strategy). | docs `managing-deployments`; verified with run `t-sleep`, 2026-11-21 |
| `mx cancel` reaches the job as an interrupt; the job gets 20 s, then SIGTERM. | verified with run `t-sleep`, 2026-11-21 |
| Billing reports carry the app tags `project` and `study`; `mx cost --metered` sums them. They lag by up to about an hour. | `modal billing report --tag-names`, 2026-11-21 |
| Workspace budgets and spend limits are set on the Usage & Billing page by the workspace owner. They are the hard stop behind the harness's own guard. Environment budgets need a Team plan. | docs `budgets` |

## Measured on this account

| Date | What | Value |
|---|---|---|
| 2026-11-21 | CPU container: time from `mx submit` to the first log line | 4–8 s |
| 2026-11-21 | T4 container: time from `mx submit` to completion of `mx-smoke-gpu` | under 60 s |
| 2026-11-21 | First build of the `base` image | 8 s |
| 2026-11-21 | First build of the `grpo` image (CUDA 12.9 devel, vllm 0.31.0) | about 4.5 min, inside `mx submit` |
| 2026-11-21 | Restart after a killed container (`mx-smoke-resume`) | attempt 2 started 32 s after the kill |

| 2026-11-23 | GRPO round, Qwen3-1.7B, 4 hard + 4 easy-puzzle groups × 16, A100-80GB, cpu=8 mem=64G (s01-canary) | 72–80 s without direction recompute; 135–148 s with it (directions 44 s); sampling 26–52 s; 4 steps 20–29 s; probes 23 s |
| 2026-11-23 | Same, cost | $3.39/h list → about $0.08 per round; one 48-round run with evaluations about $6 (forecast, DECISIONS D18) |
| 2026-11-23 | Full checkpoint (fp32 weights + Adam), Modal Volume `qis-data` | shared state 27.5 GB in 33–35 s; two Adam states 34.4 GB in 38–42 s |
| 2026-11-23 | Evaluation, A100-80GB, vLLM at 0.35 of memory | hard held-out 32×8 + MATH-500 100×4 + 64 easy puzzles ×8: 155 s together |
| 2026-11-23 | vLLM model load + CUDA graphs, per process | about 60–80 s |
| 2026-11-23 | **Trap:** `torch.cuda.max_memory_allocated` counts vLLM's sleeping pool (KV cache + weights, about 27 GiB at 0.35) as allocated | it read 83.8 GiB on a 79.3 GiB A100; use `torch.cuda.mem_get_info` for physical memory |
| 2026-11-23 | Physical free memory with vLLM awake, round 3 | shared state 21.8 GiB; two Adam states 15.2 GiB |
| 2026-11-23 | Concurrent A100-80GB containers, old workspace `vineeth-bhat` (study s01, ~01:00 EST) | about 10 ran at once; further runs stayed PENDING (unbilled) until one ended |
| 2026-11-24 | Workspace `kushal-for-vineethb`: concurrent A100-80GB containers (study 02) | at least 6 ran at once (no hard limit seen); at 06:57 EST, 4 of 6 started within 4 min and 2 stayed PENDING for a while |
| 2026-11-24 | GRPO round at rounds 65–128 (study 02), A100-80GB | 140–200 s (answers grow longer); separate Adam states about 194 s; a 64-round continuation with routine evaluations 3.1–4.0 h, $10.5–13.6 |
| 2026-11-24 | Large held-out set, 301 problems × 8 attempts, one model, vLLM 0.85 (study 02) | 23–30 min at round 64; 19–55 min at rounds 96–128 (longer answers, up to 40% truncated); allow 1 h per model |
| 2026-11-24 | **Trap:** a job time limit set from early-round times | late rounds are up to 2× slower; set limits from the slowest recent rounds plus 30% |
| 2026-11-23 | Upload to a Volume from the laptop (`modal volume put`), workspace `kushal-for-vineethb` | 446 MB in 52 s (about 8.6 MB/s) |
| 2026-11-23 | Evaluation throughput, vLLM at 0.85 of memory, 512 sequences, hard math (study 01 `s01-hx-*`) | 3,900–5,800 output tokens/s, about $0.19 per million tokens |

## What the cost estimate leaves out

`mx cost` multiplies the run time of the job script by the list price of the requested resources. It
does not count container start-up, image pulls, the wait for a GPU, or storage. For a short run the
metered cost is several times the estimate; for a run of hours the two agree closely. Use
`mx cost --metered` for the true number, and record it at the end of the study.

## Traps

- **A phase that downloads the model on every attempt wastes GPU time.** Keep `HF_HOME=/hf` (the
  default) so that the download happens once. Check the first canary's log for a second download.
- **Do not write checkpoints to `$MX_RUNDIR` or `$MX_RESULTS`.** The mx Volume is for small files.
  Checkpoints go to `$PROJ_DATA/<study>/runs/<run>/`.
- **Write to a temporary name, then rename.** A preempted container can leave a half-written file, and
  a background commit can capture it.
- **`time=` is a cost limit.** A run that needs 9 h with `time=24:00:00` blocks 15 h of budget in the
  guard until it ends.
- **vLLM and the trainer share one GPU.** The phase-2 code runs both in one process and puts vLLM to
  sleep during the update. It peaked near 39 GiB on a 48 GB L40S. Check the peak in the canary before
  you raise batch sizes.
- **The laptop is on Python 3.14; images are on 3.12.** Arguments that cross the boundary must be plain
  data (dict, list, str, numbers). The harness sends only such data.

## Useful Modal commands (read-only)

```
modal app list                         apps and their state
modal app logs qis-<short> --tail 200  raw app logs (fallback when `mx logs` has nothing yet)
modal volume ls qis-data [path]        what is on a Volume
modal billing report --for today --tag-names project,study --show-resources
modal billing rates
```

Data moves with `modal volume put qis-data <local> <remote>` and `modal volume get`. Uploading is not
pinned by the harness: record the SHA-256 of every dataset you upload in FINDINGS.md.
