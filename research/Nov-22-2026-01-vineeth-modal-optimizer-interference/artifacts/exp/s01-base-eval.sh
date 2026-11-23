#!/usr/bin/env bash
# Round-0 evaluation of the base model on every evaluation set (PROJECT.md section 7, step 5).
#EXP gpu=A100-80GB cpu=8 mem=32G time=01:30:00 env=grpo_wb attempts=4

# HYPOTHESIS: base pass@1 is near the screening values: hard math ~2-3%, easy puzzles ~45%, hard puzzles ~6%.

export PYTHONPATH="$PWD/src"
phase check 'test -f $MX_RUNDIR/inputs.ok' '
    for f in hardpz_heldout easy_heldout; do test -f $PROJ_DATA/$MX_STUDY/pools/$f.json || { echo "missing pool $f"; exit 1; }; done
    touch $MX_RUNDIR/inputs.ok
'
phase eval 'test -f $MX_RESULTS/eval_r000.json' 'python src/scripts/base_eval.py'
