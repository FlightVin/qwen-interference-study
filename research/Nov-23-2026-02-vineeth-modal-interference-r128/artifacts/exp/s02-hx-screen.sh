#!/usr/bin/env bash
# Step 1 (owner §1): screen Omni-MATH problems into the larger hard held-out set (DECISIONS D2, FAMILIES F-HX).
#EXP gpu=A100-80GB cpu=8 mem=64G time=05:00:00 env=grpo_wb attempts=4

# HYPOTHESIS: P1 (181 unscreened) and P2 (107 stopped at 2 of 32) add about 100 problems in the band 1-8 of 128
# to the 206 that phase 2's screening already places there; total about 300.

export PYTHONPATH="$PWD/src"
export OUT="$PROJ_DATA/$MX_STUDY/pools"

phase screen 'test -f $OUT/heldout_screening/screen.done' 'python src/scripts/build_heldout.py screen'
phase select 'test -f $MX_RESULTS/pools/manifest_hard_heldout_large.json' 'python src/scripts/build_heldout.py select'
