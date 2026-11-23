#!/usr/bin/env bash
# Owner-requested extension (2026-11-23, F-heldout): models left unfinished when s01-hx-s4 and s01-hx-s5 reached their time limit (a finished model is skipped).
# and hard training problems (32 attempts), same sampler settings and per-problem seeds as every evaluation.
#EXP gpu=A100-80GB cpu=8 mem=64G time=03:00:00 after=s01-hx-s4,s01-hx-s5 env=grpo_wb attempts=4

# HYPOTHESIS: see FAMILIES.md F-heldout (and F-hardpz-more for uh/uhsep).

export PYTHONPATH="$PWD/src"
phase eval 'test -f $MX_RUNDIR/eval.ok' '
    python src/scripts/heldout_eval.py --models s01-usep-s4:64 s01-usep-s5:48 --sets hard_heldout:64 hard_train:32
    touch $MX_RUNDIR/eval.ok
'
