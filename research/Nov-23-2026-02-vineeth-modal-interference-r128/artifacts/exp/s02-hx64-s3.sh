#!/usr/bin/env bash
# Step 1 (owner §1): the round-64 checkpoints of seed 3 on the large held-out set (DECISIONS D3).
#EXP gpu=A100-80GB cpu=8 mem=64G time=03:00:00 env=grpo_wb attempts=4 after=s02-hx-screen

# HYPOTHESIS: see FAMILIES F-HX. Weights from the uploaded study-01 checkpoints (hash-verified, ckpt64/).

export PYTHONPATH="$PWD/src"
phase check 'test -f $PROJ_DATA/$MX_STUDY/pools/hard_heldout_large.json || { echo "no large held-out set"; exit 1; }'
phase eval 'test -f $MX_RUNDIR/eval.ok' '
    python src/scripts/heldout_eval.py --models s01-h-s3:64 s01-u-s3:64 s01-usep-s3:64 --sets hard_heldout_large:8 \
        --ckpt-dir $PROJ_DATA/$MX_STUDY/ckpt64 --out-name s02-hx
    touch $MX_RUNDIR/eval.ok
'
