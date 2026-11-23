#!/usr/bin/env bash
# Owner-requested extension (2026-11-23, F-heldout): evaluation only of saved weights on held-out hard (64 attempts)
# and hard training problems (32 attempts), same sampler settings and per-problem seeds as every evaluation.
#EXP gpu=A100-80GB cpu=8 mem=64G time=TIME env=grpo_wb attempts=4

# HYPOTHESIS: see FAMILIES.md F-heldout (and F-hardpz-more for uh/uhsep).

export PYTHONPATH="$PWD/src"
phase eval 'test -f $MX_RUNDIR/eval.ok' '
    python src/scripts/heldout_eval.py --models base s01-h-s2:48 s01-u-s2:48 s01-usep-s2:48 s01-h-s2:64 s01-u-s2:64 s01-usep-s2:64 --sets hard_heldout:64 hard_train:32
    touch $MX_RUNDIR/eval.ok
'
