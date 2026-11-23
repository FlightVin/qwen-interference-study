#!/usr/bin/env bash
# Owner-requested extension (2026-11-23, F-heldout): evaluation only of the saved round-48 weights of h, u, usep
# seed 6 on held-out hard (64 attempts) and hard training problems (32 attempts). First job: measures the cost.
#EXP gpu=A100-80GB cpu=8 mem=64G time=02:00:00 env=grpo_wb attempts=4

# HYPOTHESIS: see FAMILIES.md F-heldout. usep and h above u on the training problems; held-out gap smaller.

export PYTHONPATH="$PWD/src"
phase eval 'test -f $MX_RUNDIR/eval.ok' '
    python src/scripts/heldout_eval.py --models s01-h-s6:48 s01-u-s6:48 s01-usep-s6:48 --sets hard_heldout:64 hard_train:32
    touch $MX_RUNDIR/eval.ok
'
