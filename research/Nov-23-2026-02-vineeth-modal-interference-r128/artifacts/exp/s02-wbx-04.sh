#!/usr/bin/env bash
# W&B export, batch 4: s02-rescue-s2 s02-rescue-s3 (owner §1: W&B logging with download to the laptop; as study 01's s01-wbx-*).
#EXP gpu=none cpu=2 mem=4G time=00:30:00 env=grpo_wb secrets=wandb attempts=2

# HYPOTHESIS: the W&B runs of these experiments exist and their histories match rounds.jsonl.

export PYTHONPATH="$PWD/src"
phase export 'test -f $MX_RUNDIR/export.ok' '
    python src/scripts/wandb_export.py s02-rescue-s2 s02-rescue-s3
    touch $MX_RUNDIR/export.ok
'
