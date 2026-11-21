# FINDINGS — study `Nov-21-2026-00-vineeth-modal-example-selftest` — append-only

<!-- `mx harvest` appends one line per harvested run. Add a dated entry F<n> for every durable conclusion:
     the claim, the comparison, the numbers with denominators and uncertainty (and what the interval covers:
     evaluation problems or training seeds), the result paths, and how you verified it. Mark each entry
     exploratory or confirmed. Correct an entry by appending a dated CORRECTION; never edit history. -->
- 2026-11-21 harvested `mx-smoke` job `fc-01M7ZXNAY2HJK2T7ZD2VFJ7YQH` sha `e404213` recipe `f83dea1` state COMPLETED used 0:00:03 (est. $0.000) -> `artifacts/results/mx-smoke/` (3 files, 5.0 KB)
- 2026-11-21 harvested `mx-smoke-dep` job `fc-01M7ZXNRMMBG4A8M7DA4GJ188Q` sha `e404213` recipe `4a3cba8` state COMPLETED used 0:00:00 (est. $0.000) -> `artifacts/results/mx-smoke-dep/` (3 files, 4.5 KB)
- 2026-11-21 harvested `mx-smoke-resume` job `fc-01M7ZXNDK2FTA5ER2PDTQ7PJKH` sha `e404213` recipe `be3e333` state COMPLETED used 0:00:01 (est. $0.000) -> `artifacts/results/mx-smoke-resume/` (3 files, 4.7 KB)
- 2026-11-21 harvested `mx-smoke-gpu` job `fc-01M7ZXNF5N6Q2VS341F6PEK4BZ` sha `e404213` recipe `6bc4f81` state COMPLETED used 0:00:02 (est. $0.000) -> `artifacts/results/mx-smoke-gpu/` (3 files, 4.4 KB)
- 2026-11-21 harvested `mx-smoke` job `fc-01M7ZXRK08FJSA2W8HPCZBTS54` sha `831671d` recipe `f83dea1` state COMPLETED used 0:00:03 (est. $0.000) -> `artifacts/results/mx-smoke/` (3 files, 4.9 KB)
- 2026-11-21 harvested `t-sleep` job `fc-01M7ZXSEPD0P5N2VHGN9BG6M1X` sha `11e07bb` recipe `9115a91` state CANCELLED used - (est. $0.000) -> `artifacts/results/t-sleep/` (2 files, 3.6 KB)
- 2026-11-21 harvested `t-sleep` job `fc-01M7ZXXYJHG10HP967T4SRTV5E` sha `5e97e6f` recipe `9115a91` state CANCELLED used 0:01:00 (est. $0.001) -> `artifacts/results/t-sleep/` (2 files, 3.7 KB)
- 2026-11-21 harvested `env-grpo-import` job `fc-01M7ZY96V9TFYRCNDBGCYH4SEP` sha `5e97e6f` recipe `cd01578` state COMPLETED used 0:00:19 (est. $0.001) -> `artifacts/results/env-grpo-import/` (4 files, 9.3 KB)
- 2026-11-21 harvested `mx-smoke` job `fc-01M7ZYHFXCCJS54J18K2BY4HR8` sha `2a2ddf0` recipe `f83dea1` state COMPLETED used 0:00:01 (est. $0.000) -> `artifacts/results/mx-smoke/` (3 files, 5.0 KB)
- 2026-11-21 harvested `mx-smoke-dep` job `fc-01M7ZYHSRD2NPEE32C0CBV9GWH` sha `2a2ddf0` recipe `4a3cba8` state COMPLETED used 0:00:00 (est. $0.000) -> `artifacts/results/mx-smoke-dep/` (3 files, 4.5 KB)
- 2026-11-21 harvested `mx-smoke-resume` job `fc-01M7ZYHK02VMKT620N54RKCVGF` sha `2a2ddf0` recipe `be3e333` state COMPLETED used 0:00:34 (est. $0.001) -> `artifacts/results/mx-smoke-resume/` (3 files, 4.7 KB)
- 2026-11-21 harvested `mx-smoke-gpu` job `fc-01M7ZYHMJMCVJBTNNEXXJY3MY5` sha `2a2ddf0` recipe `6bc4f81` state COMPLETED used 0:00:00 (est. $0.000) -> `artifacts/results/mx-smoke-gpu/` (3 files, 4.4 KB)

## Findings (written 2026-11-21 after the audit `audits/2026-11-21.md`; all confirmed by two rounds unless stated)

- **F1 — a run executes exactly the submitted commit.** `results/mx-smoke/pin.json`: `pinned` true; the commit in
  the container (`2a2ddf0`) equals the ledger's; the top level holds `bin`, `envs`, `harness`, `mx.toml` and no
  `research`, `previous-phases` or `context`. Same result at `e404213` and `831671d`
  (`results/mx-smoke@*/pin.json`). Verified by audit checks 1 and 2.
- **F2 — `after=` holds a run until its parent has ended.** `results/mx-smoke-dep/chain.json`:
  `ran_after_parent` true, `same_sha` true; the child started 17 s after the parent wrote its marker to
  `/data/selftest/`. The ledger shows the gate call and the run it spawned (`resolved` event, seq 10). Two rounds.
- **F3 — an interrupted run restarts and skips finished work.** `results/mx-smoke-resume/resume.json`:
  `{"attempt": 2, "first_phase_ran_in_attempt": 1, "resumed": true}`. Attempt 1 killed its container in phase
  `crash-once`; `tail.log` shows attempt 2 starting 32 s later and skipping `first` and `crash-once`.
  `mx-run.json` records attempt states CRASHED, COMPLETED and 34.1 s used. Limit: the container killed itself;
  a preemption by Modal was not observed.
- **F4 — a GPU is usable within a minute.** `results/mx-smoke-gpu/gpu.json`: Tesla T4, 4 MiB of 15,360 MiB in
  use, driver 620.70.06. Two rounds.
- **F5 — the budget guard refuses before any Modal call.** `mx submit t-budget` (H100, 10 h) exited with status 2:
  "this run can cost $48.40 (10:00:00 at $4.840/h); $0.00 of $0.25 is already committed". No ledger row (audit
  check 8). One trial.
- **F6 — redeploy and cancel.** Run `t-sleep` (seq 6) was RUNNING 20 s after `mx deploy --force` and kept
  printing. Its cancel used `terminate_containers=True`: Modal killed the container at once; the accounting file
  has no end and the used time is unknown. After D3, run `t-sleep` (seq 7) received the interrupt, the job logged
  its own SIGTERM line and `MX JOB END status=143`, and the ledger shows 60.3 s used. One trial each.
- **F7 — the `grpo` image holds the Babel software versions.** `results/env-grpo-import/versions.json`: vllm
  0.31.0, torch 2.13.0+cu130, transformers 5.10.4, math-verify 0.9.0, reasoning-gym 0.1.25, Python 3.12.15;
  `cuda_available` false (CPU container). 224 packages in `pip-freeze.txt`, copied to `envs/grpo/pip-freeze.txt`.
  This shows that the stack installs and imports. It does not show that vLLM samples or that the trainer runs.
- **F8 — cost.** Estimate from the ledger: 0.0031 USD for 12 submissions (`audits/2026-11-21.md`). Modal metered
  for the app tag of this study: 0.0184 USD (`mx cost --metered`, 2026-11-21 16:15 EST; Modal's report can still
  rise by a small amount for an hour). The difference is start-up time and the image build, which the estimate
  leaves out.
