#!/usr/bin/env bash
# Experiment recipe. This file is the ONLY thing you write per experiment.
# Save it as research/<ID>/artifacts/exp/<expid>.sh, then `bin/mx submit <expid>`.
#
# Header (defaults: mx.toml [defaults], overridden by artifacts/study.toml):
#   gpu=none | T4 | L4 | A10 | L40S | A100-40GB | A100-80GB | H100 | H200 | B200   (":2" for two)
#   cpu=N   mem=<MiB or 16G>   env=<image name in envs/images.py>
#   time=HH:MM:SS   TOTAL compute time over all attempts; it also bounds the cost. Modal runs one
#                   attempt for at most 24 h, then restarts the run; the runner stops it at time=.
#   attempts=N      the runner refuses attempt N+1 (default 4): a guard against crash loops
#   after=a,b       start when experiments a and b have ended (in ANY state; check inputs yourself)
#   secrets=name    Modal Secrets to inject (create with `modal secret create`)
#EXP gpu=none cpu=2 mem=4096 time=00:10:00 env=base

# HYPOTHESIS: <what this run tells you, and what result would change the plan. One or two lines.>

# Available in every phase:
#   $MX_RUNDIR   scratch of THIS run (mx Volume); survives a restart; other runs cannot find it
#   $MX_RESULTS  SMALL distillates; the only directory `mx harvest` copies to the laptop
#   $PROJ_DATA   /data Volume: datasets, checkpoints, anything a LATER experiment reads
#   $HF_HOME     /hf Volume: Hugging Face cache
#   $MX_PREEMPT_FLAG  appears when Modal interrupts the container; you then have about 20 s
#   $MX_ATTEMPT  1, 2, ...      cwd: the project code at the pinned commit ($MX_SHA)
#
# WHERE TO WRITE WHAT
#   read by a later experiment -> $PROJ_DATA/<study>/<name>/...   (never $MX_RESULTS: it is keyed per run)
#   read by you on the laptop  -> $MX_RESULTS (small; summaries, metrics, not raw logs)
#   checkpoints                -> $PROJ_DATA/<study>/runs/<run>/   (write to a temp name, then rename)
#
# phase <name> <done-predicate> <command...>
#   The predicate is eval'd; if it succeeds the phase is SKIPPED. Modal restarts an interrupted run
#   from the top of this file, so every phase needs a cheap, truthful done-predicate.
#   Phases run under `bash -euo pipefail`. EXPORT every variable a phase uses.
#   Inside a DOUBLE-quoted phase string write \$var and \$?; unescaped, they expand when the phase
#   is DEFINED (often to empty), not when it runs.

export OUT="$PROJ_DATA/${MX_STUDY}/example"

phase gpu-check "test -f $MX_RUNDIR/gpu.ok" "
    if command -v nvidia-smi >/dev/null; then nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv; fi
    touch $MX_RUNDIR/gpu.ok
"

phase work "test -f $MX_RESULTS/summary.json" "
    mkdir -p $OUT
    echo 'replace me with real work'
    printf '{\"metric\": 0}\n' > $MX_RESULTS/summary.json
"
