# Architecture of the Modal harness

This document explains how `mx` is built and why: where each kind of state lives, how a run is pinned,
how it survives an interruption, and how the budget is enforced. It also lists what changed from the
Slurm harness that ran the previous phases.

## Three places, three jobs

```
  LAPTOP                              GIT                    MODAL
  ------                              ---                    -----
  Claude = orchestrator          <->  code + records    ->   execution + data
  research/<ID>/artifacts/            (one repository)       app qis-<short>: run_<env>, gate
    exp/  results/  LEDGER.jsonl                             Volume qis-mx    code/ out/ results/ run/
  research/<ID>/reports/                                     Volume qis-data  $PROJ_DATA
  bin/mx, harness/, envs/, src/                              Volume qis-hf    $HF_HOME
```

- Code reaches Modal only as a `git archive` of a commit.
- Only small distillates come home (`mx harvest`).
- The state of a run is never copied: `mx status` asks Modal each time.

## What happens on `mx submit <expid>`

1. Read `artifacts/exp/<expid>.sh` and its `#EXP` header.
2. Refuse if code outside `research/`, `previous-phases/`, `context/` and `.claude/` is uncommitted.
3. Refuse if the run could pass the budget, or if too many GPU runs are active.
4. Deploy the study's app if the images or the harness changed (fingerprint over `harness/mx/*.py`
   and `envs/`). The app has one Function per image, `run_<env>`, and one small CPU Function, `gate`.
5. Upload `code/<sha>.tar.gz` to the mx Volume unless it is there.
6. Spawn `run_<env>` with the resources of the header (`Function.with_options(gpu=, cpu=, memory=,
   timeout=)`), and pass it the job script: the preamble plus the recipe, as text.
7. Append one line to `LEDGER.jsonl`: expid, call ID, commit, recipe hash, resources, hourly rate.

The local process ends after step 7. Nothing on the laptop has to stay alive.

## What happens in the container

`harness/mx/runner.py` runs. It reads the accounting file `results/.../mx-run.json`, refuses to start
when the attempt cap or the time budget is spent, extracts the pinned code to local disk, writes
`job.sh`, and runs it under bash. Output goes to Modal's log and to `out/<study>/<expid>-<key>.log` on
the mx Volume, which is what `mx logs` reads. A heartbeat updates the accounting file every 10 s.

A recipe that fails **returns** state FAILED. Modal sees a normal return and does not retry. An
interruption (preemption, crash, attempt timeout) is different: Modal restarts the Function on the same
input, the runner counts a new attempt, and the recipe's done-predicates skip finished phases.

## Identity of a run

| Identity | Pinned by |
|---|---|
| project code | commit `sha`; the container runs `git archive <sha>` |
| recipe | `expsha`, the SHA-256 of the recipe text; the generated `job.sh` is harvested |
| image | pinned versions in `envs/`; a canary writes `pip-freeze.txt` |
| run directory | `key = <sha7>-<expsha7>` (`--fresh` appends `-r<n>`) |
| data | not pinned by the harness: record the SHA-256 of datasets in FINDINGS.md |

## What is written and what is derived

Written, because it cannot be derived: recipes, the ledger, findings, decisions, state, harvested
results. Derived, never stored: whether a run is pending or running, its elapsed time, its cost so far.

The ledger is append-only. A submission is one line. Three later events refer to it by `seq`:
`resolved` (the call that a gate spawned), `final` (the terminal state `mx status` saw, with the
seconds used) and `harvested`. Terminal states are recorded because Modal forgets a call after 7 days.

## The budget guard

```
committed = sum over finished runs of  used seconds x hourly rate
          + sum over active runs   of  time=        x hourly rate
mx submit refuses when  committed + time= x rate (new run) > budget_usd
```

The guard is an estimate from list prices; it leaves out start-up time and storage (see the card).
Two things make its worst case exact for run time: the runner stops a run when `time=` is spent across
all attempts, and it refuses to start more than `attempts=` attempts. The hard stop behind the guard is
the workspace budget on Modal's billing page.

## Dependencies

`after=a,b` spawns the `gate` Function (0.125 CPU) instead of the run. The gate waits until every
parent call has ended, in any state, and then spawns the run. `mx status` shows the child as WAITING
and, once the gate returned, follows the spawned call (`resolved` event). A gate can wait at most 24 h.

## What changed from the Slurm harness

| Slurm harness (Babel) | Modal harness |
|---|---|
| queue time is scarce; standbys hold nodes | money is scarce; no queue, no standby |
| `sbatch` job ID | Modal call ID (`fc-...`) |
| preemption → requeue under the same job ID | interruption → Modal restarts the same call; the runner counts attempts |
| detached git worktree on the cluster | `git archive` tarball on the mx Volume |
| workspace outside git, on the laptop only | records tracked in git under `research/<ID>/` |
| tinkers: compute-side agents on standby nodes | none: code changes on the laptop, GPU checks as canaries |
| `afterany` dependencies | `gate` Function |
| pool choice by queue measurement | GPU choice by measured cost per round |
| no cost model | budget guard, `mx cost`, metered cost by app tag |

## Known limits

- The guard and `mx cost` use list prices of requested resources. Metered cost is the truth.
- `mx logs` shows what the background commit of the Volume has persisted: it can lag by a few seconds.
- A gate cannot wait longer than 24 h for its parents.
- Data on the Volumes is not versioned. Datasets need a recorded hash; checkpoints need a naming rule.
- One study uses one Modal app. Two orchestrators on the same study would write one ledger: do not.
