#!/usr/bin/env bash
# W&B export, batch 5 (PROJECT.md section 9, "Local copy of W&B"; D16).
#EXP gpu=none cpu=2 mem=4G time=00:30:00 env=grpo_wb secrets=wandb attempts=2

# HYPOTHESIS: the W&B runs of these experiments exist and their histories match rounds.jsonl.

export PYTHONPATH="$PWD/src"
phase export 'test -f $MX_RUNDIR/export.ok' '
    python src/scripts/wandb_export.py s01-ub2-s2 s01-hb2-s2 s01-hevent-s2 s01-unoclip-s2 s01-ualt-s2 s01-hyoked-s2
    touch $MX_RUNDIR/export.ok
'
