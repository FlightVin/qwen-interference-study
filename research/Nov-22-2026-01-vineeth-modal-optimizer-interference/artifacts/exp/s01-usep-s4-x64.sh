#!/usr/bin/env bash
# Extension of s01-usep-s4 from round 48 to round 64 (owner, 2026-11-22; DECISIONS D19).
#EXP gpu=A100-80GB cpu=8 mem=64G time=01:30:00 env=grpo_wb secrets=wandb attempts=8 after=s01-usep-s4

# HYPOTHESIS: the same run continued unchanged; success in rounds 49-64 is the second window of the success tests.

export PYTHONPATH="$PWD/src"
export RUN="$PROJ_DATA/$MX_STUDY/runs/s01-usep-s4"

phase check 'test -f $MX_RUNDIR/check.ok' '
    test -f $RUN/ckpt.pt || { echo "no kept checkpoint in $RUN"; exit 1; }
    python - <<PY
import os, torch
m = torch.load(os.environ["RUN"] + "/ckpt.pt", map_location="cpu", weights_only=False, mmap=True)["meta"]
print("kept checkpoint:", m)
assert m["round"] >= 48, m
PY
    touch $MX_RUNDIR/check.ok
'

phase train 'test -f $MX_RUNDIR/train.ok' '
    python src/scripts/train.py --arm usep --seed 4 --rounds 64
    python - <<PY
import json, os
rs = [json.loads(l)["round"] for l in open(os.environ["RUN"] + "/rounds.jsonl") if l.strip()]
assert rs == list(range(1, 65)), "rounds.jsonl does not hold rounds 1-64 exactly once"
print("rounds.jsonl: rounds 1 .. 64 exactly once")
PY
    cp $RUN/eval_r*.json $RUN/ckpt_log.jsonl $MX_RESULTS/
    touch $MX_RUNDIR/train.ok
'
