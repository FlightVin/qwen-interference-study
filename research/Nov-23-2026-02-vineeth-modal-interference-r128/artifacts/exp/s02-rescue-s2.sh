#!/usr/bin/env bash
# Step 3 (owner §1): s01-u-s2 at round 64 continued to round 128 with separate Adam states; both states start as
# copies of the shared state (FAMILIES F-RESCUE; rule DECISIONS D5).
#EXP gpu=A100-80GB cpu=8 mem=64G time=04:30:00 env=grpo_wb secrets=wandb attempts=8

# HYPOTHESIS: pure step-size effect (R >= 0.7, G_r >= G_h - 4) against low success as its own obstacle (D5).

export PYTHONPATH="$PWD/src"
export SRC="$PROJ_DATA/$MX_STUDY/ckpt64/s01-u-s2"
export RUN="$PROJ_DATA/$MX_STUDY/runs/s01-rescue-s2"

phase prep 'test -f $RUN/run.json' '
    test -f $SRC/ckpt.pt || { echo "no source checkpoint $SRC"; exit 1; }
    mkdir -p $RUN
    cp $SRC/rounds.jsonl $SRC/eval_r064.json $RUN/
    cp $SRC/run.json $RUN/run.json
'

phase train 'test -f $MX_RUNDIR/train.ok' '
    python src/scripts/train.py --arm rescue --seed 2 --rounds 128 --resume-check --save-weights-at 96 \
        --init-from $SRC/ckpt.pt
    python - <<PY
import json, os
rs = [json.loads(l)["round"] for l in open(os.environ["RUN"] + "/rounds.jsonl") if l.strip()]
assert rs == list(range(1, 129)), "rounds.jsonl does not hold rounds 1-128 exactly once"
print("rounds.jsonl: rounds 1 .. 128 exactly once")
PY
    cp $RUN/eval_r*.json $RUN/ckpt_log.jsonl $RUN/resume_check_r*.json $MX_RESULTS/
    touch $MX_RUNDIR/train.ok
'
