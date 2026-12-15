# Offline copy of the cluster data (15 December 2026)

This file describes the copy of the study's cluster data on the laptop. The cluster went offline on 16 December 2026
at 03:00 UTC. The copy is in `artifacts/babel-export/`. Git does not track it (1.9 GB).

## Contents

| Folder | Source on the cluster | Size | Contents |
|---|---|---|---|
| `babel-export/proj_data/phaseA/runs/<run>/` | `/data/user_data/$USER/research/<study>/phaseA/runs` | ≈170 MB | Full training logs of all 22 Phase A runs (19 primary + 3 SGD): `rounds.jsonl`, `steps.jsonl` with the per-layer sums (30 groups: decoder layers L00–L27, `embed` = tied embedding and LM head, `norm`), `groups.jsonl`, `evals.jsonl`, `schedule.json`, run-start records, checkpoint log |
| `babel-export/proj_data/phaseA/` (other) | same | | Baselines, screening, selected item sets, pilots, archived attempts |
| `babel-export/proj_data/phaseB/screen/` | same | ≈930 MB | Phase B screening: one line per item with every draw (status, tokens, final answer); full answer texts in `texts/*.jsonl.gz`; math main shards 000–023, expansion `math_ext1/`, puzzle waves 1–2 |
| `babel-export/proj_data/candidates/` | same | 11 MB | Candidate pools and role assignment (train / held-out / dev / panel) |
| `babel-export/proj_data/{canary,tests,dev_split,phaseD,tools}` | same | | Canary and test outputs, dev split, Phase D pilot, bundled tools |
| `babel-export/ae/out/` | `~/research/<study>/ae/out` | 12 MB | Slurm log of every job |
| `babel-export/ae/results/` | `~/research/<study>/ae/results` | ≈300 MB | Result folder of every job (summaries, exports) |
| `babel-export/ae/{jobs,run,inv,selftest,work}` | `~/research/<study>/ae/` | | Job scripts, run state, inventory |

## Not copied

| Item | Size | Reason |
|---|---|---|
| `cache/` | 19 GB | Model download cache; the base model can be downloaded again |
| `venv/` | 750 MB | Python environment; its package list is in `proj_data/venv-freeze.txt` |
| `ae/code/` | 27 GB | One worktree per job, identical to git commits |
| Phase A checkpoints | — | Deleted earlier under the 500 GB limit; training cannot be resumed |

## Verification

On 15 December 2026 at 23:40 UTC, the file list and byte size of every file were compared with the cluster. All
files are present with equal sizes, except 476 terminfo files of the bundled Python toolchain. Their names differ
only in case and collide on the laptop's case-insensitive disk. Math slice 10 was still writing; its two files were
copied again just before it was cancelled and match the cluster sizes.

## Use

- Phase A report numbers: `reports/intermediate/build/make_all.py --export artifacts/results/boi-A-export9/export`
  (the compact export; per-layer sums dropped). Per-layer analysis: read `babel-export/proj_data/phaseA/runs/*/steps.jsonl`.
- Phase B screening tallies: read `babel-export/proj_data/phaseB/screen/**/shard*.jsonl`; an item is eligible when
  `n == 64` and `k <= 5`.
