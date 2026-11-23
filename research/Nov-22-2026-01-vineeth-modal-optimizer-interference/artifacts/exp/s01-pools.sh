#!/usr/bin/env bash
# Build the hard-puzzle training and held-out pools, their probes, and the held-out easy puzzles (PROJECT.md section 5).
#EXP gpu=A100-80GB cpu=8 mem=32G time=02:30:00 env=grpo_wb attempts=4

# HYPOTHESIS: harder reasoning-gym levels of the three puzzle types give at least 64 + 64 problems with 2-6 correct
# of 64 base attempts, at least 16 per type; the main-study levels with new seeds give 64 easy held-out puzzles.

export PYTHONPATH="$PWD/src"
export POOLS="$PROJ_DATA/$MX_STUDY/pools"

phase stage1 'test -f $POOLS/screening/hardpz_stage1.json' 'python src/scripts/build_pools.py hardpz-stage1'
phase stage2 'test -f $POOLS/screening/hardpz_stage2.json' 'python src/scripts/build_pools.py hardpz-stage2'
phase select 'test -f $POOLS/hardpz_train.json' 'python src/scripts/build_pools.py hardpz-select'
phase easy-heldout 'test -f $POOLS/easy_heldout.json' 'python src/scripts/build_pools.py easy-heldout'
phase copy 'test -f $MX_RESULTS/pools/stage1_hist.json' '
    mkdir -p $MX_RESULTS/pools
    python -c "import json; d=json.load(open(\"$POOLS/screening/hardpz_stage1.json\")); json.dump(d[\"hist_c16\"], open(\"$MX_RESULTS/pools/stage1_hist.json\",\"w\"), indent=1)"
'
