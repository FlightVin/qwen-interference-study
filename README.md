# Qwen interference study

Experiments on interference in on-policy post-training of language models: when training on one kind of problem
slows, harms or helps another, through which mechanism, and whether lower success then weakens the learning signal
(ray interference). The model is Qwen3-1.7B, trained with GRPO.

This repository holds the current phase. Compute is [Modal](https://modal.com), driven by an agent harness in
`harness/` (`bin/mx`). The earlier phases ran on the CMU Babel Slurm cluster and are linked as submodules.

## Start a study

```bash
bin/mx new <label>                     # creates research/<Mon-DD-YYYY>-<NN>-vineeth-modal-<label>/
$EDITOR research/<ID>/artifacts/PROJECT.md          # the mandate: objective, criteria, constraints
$EDITOR research/<ID>/artifacts/study.toml          # budget_usd, max_active_gpu_runs
MX_STUDY=<ID> claude                   # the agent reads harness/agent.md and takes over
```

The agent checks the setup (`bin/mx setup`, four self-tests for about one cent), writes its plan to
`research/<ID>/artifacts/`, and runs experiments inside the budget. To continue a study in a new session, use the
same last line. Several studies can run at once, each with its own agent and its own `MX_STUDY`.

You can also work by hand: `bin/mx help`.

## Layout

| Path | Contents |
|---|---|
| `research/<ID>/artifacts/` | working records of one study: PROJECT, STATE, CHECKLIST, DECISIONS, FINDINGS, FAMILIES, IMPLEMENTATION-LOG, ledger, recipes (`exp/`), harvested results, logs, audits |
| `research/<ID>/reports/` | reports, figures, tables and build scripts of one study |
| `harness/agent.md` | the operating manual every agent follows |
| `harness/modal/CARD.md` | Modal prices, limits, measurements and traps |
| `harness/docs/ARCHITECTURE.md` | how the harness works and why |
| `harness/mx/`, `bin/` | the harness: `mx`, `mx-watch`, `mx-test` |
| `harness/templates/`, `harness/selftest/` | templates of a study, a recipe and a brief; the four self-tests |
| `envs/` | Modal image definitions with pinned versions |
| `mx.toml` | project settings: Volume names, defaults, default budget |
| `src/`, `tests/` | project code and unit tests (added by the first study that needs them) |
| `context/` | the midway report |
| `previous-phases/` | earlier phases (git submodules, read-only) |

Nothing outside `research/` holds research state.

## Studies

Each study has one ID: `<Mon-DD-YYYY>-<NN>-<owner>-modal-<label>`. The table is in
[`research/README.md`](research/README.md). The example study there shows every record filled in.

## What protects the credits

| Guard | Where |
|---|---|
| `mx submit` refuses a run whose worst case would pass `budget_usd` of the study | `research/<ID>/artifacts/study.toml` |
| `time=` in a recipe is the total run time over all restarts; the runner stops the run there | `harness/mx/runner.py` |
| the runner refuses to start more than `attempts=` attempts (crash loops) | `harness/mx/runner.py` |
| at most `max_active_gpu_runs` GPU runs per study | `study.toml` |
| a failed recipe is never retried automatically | `harness/agent.md` |
| **your hard stop:** the workspace budget on Modal's Usage & Billing page | modal.com |

The harness estimates cost from list prices. Set the workspace budget on Modal as the limit that cannot be passed.

## Pre-approved commands

`.claude/settings.json` lets an agent run these without a prompt, so that a study can run unattended (owner
decision, 2026-11-21):

| Allowed | Why |
|---|---|
| `bin/mx ...`, `bin/mx-watch ...`, `bin/mx-test` | the harness. `bin/mx submit` spends credits, inside the guards above |
| file edits (`Edit`, `Write`, `NotebookEdit`) | records, recipes and code change all the time |
| `WebSearch`, `WebFetch` | literature and documentation |
| every `git` command | agents commit to `main` and push after every change; `git pull --rebase` after a rejected push; worktrees for subagents |
| every `modal` command | data upload, app and Volume management, logs, billing |
| `python`, `pytest`, `pip`, `uv`, `bash`, `sh` | unit tests, CPU tests with the fake model, analysis and figure scripts, local packages |
| common shell tools (`ls`, `cat`, `grep`, `find`, `sed`, `awk`, `jq`, `cp`, `mv`, `rm`, `mkdir`, `tar`, `shasum`, ...) | inspecting results, moving files, hashing datasets |
| `latexmk`, `pdflatex`, `bibtex` | building a report |

**Still asks first** (the `ask` list wins over the allow list): `git push --force`, `git reset --hard`,
`git clean`, `git branch -D`, recursive `rm`, `modal volume delete`, `modal token`, `modal profile activate`.
None of these is needed for research, and each can destroy work or data that cannot be rebuilt cheaply.

**Not pre-approved:** `ssh`, `scp`, `rsync` (the one-time copy of the phase-2 datasets from Babel will prompt),
`curl`, `wget`, `sudo`, `brew`, `conda`.

A prompt no longer stands between an agent and almost any action. `python` and `bash` can run anything, so the
`ask` list guards against mistakes, not against a determined agent. What binds an agent is `harness/agent.md`:
paid work only through `bin/mx submit`, no deleted Volumes, no force-push, no edits to a frozen study. The hard
limit on spending is the workspace budget on Modal. Remove a line from the file to get its prompt back.

## Previous phases

| Submodule | What it established | Start with |
|---|---|---|
| `previous-phases/preliminary-BC2RL-experiments` | Qwen2.5-0.5B arithmetic: online training raised average success and lowered retry coverage; more behaviour cloning, more coverage loss | `reports/final_report.md` |
| `previous-phases/minigrid-study` | staged MiniGrid: demonstration-state starts and behaviour preservation were equivalent to plain PPO within ±5 points | `reports/WRITEUP.md` |
| `previous-phases/qwen-interference-study-phase-1` | Qwen3-1.7B GRPO: no interference between math domains; gradients nearly orthogonal; a collapsed skill does not recover without a correct sample; AdamW moves the weights on zero-gradient steps | `reports/*/05-summary.md`, `reports/Nov-15-2026-02-*/report.md` |
| `previous-phases/qwen-interference-study-phase-2` | the main study of the midway report: related companions help held-out hard problems; unrelated companions delay hard learning through gradient size, clipping and Adam | `context/midway-report.pdf`, `ri/`, `scripts/train_grpo.py` |

## Requirements

- The `modal` client (1.6.4 or newer) with a configured profile, on `PATH`. `bin/mx` uses the Python next to it;
  set `MX_PYTHON` to override.
- git, bash, Python 3.11 or newer on the laptop.
- `bin/mx-test` runs the offline tests of the harness.
- `.claude/skills/modal/` holds Modal's own agent skill and the documentation of the installed client
  (`modal skills install --claude`). Update it with `modal skills update --claude` after a client upgrade.
