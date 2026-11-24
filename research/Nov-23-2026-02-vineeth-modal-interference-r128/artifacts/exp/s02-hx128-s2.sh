#!/usr/bin/env bash
# Step 2 (owner §1): h, u, usep of seed 2 at rounds 96 and 128 on the large held-out set (DECISIONS D3).
#EXP gpu=A100-80GB cpu=8 mem=64G time=03:00:00 env=grpo_wb attempts=4 after=s02-x128-h-s2,s02-x128-u-s2,s02-x128-usep-s2

# HYPOTHESIS: see FAMILIES F-X128. bf16 weights saved by the training runs at rounds 96 and 128.

export PYTHONPATH="$PWD/src"
phase eval 'test -f $MX_RUNDIR/eval.ok' '
    python src/scripts/heldout_eval.py --models s01-h-s2:96 s01-u-s2:96 s01-usep-s2:96 s01-h-s2:128 s01-u-s2:128 s01-usep-s2:128 \
        --sets hard_heldout_large:8 --out-name s02-hx
    touch $MX_RUNDIR/eval.ok
'
