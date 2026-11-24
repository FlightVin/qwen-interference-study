#!/usr/bin/env bash
# Step 3 (owner §1): the rescue runs at rounds 96 and 128 on the large held-out set (secondary, DECISIONS D3/D5).
#EXP gpu=A100-80GB cpu=8 mem=64G time=03:00:00 env=grpo_wb attempts=4 after=s02-rescue-s2,s02-rescue-s3

# HYPOTHESIS: see FAMILIES F-RESCUE.

export PYTHONPATH="$PWD/src"
phase eval 'test -f $MX_RUNDIR/eval.ok' '
    python src/scripts/heldout_eval.py --models s01-rescue-s2:96 s01-rescue-s3:96 s01-rescue-s2:128 s01-rescue-s3:128 \
        --sets hard_heldout_large:8 --out-name s02-hx
    touch $MX_RUNDIR/eval.ok
'
