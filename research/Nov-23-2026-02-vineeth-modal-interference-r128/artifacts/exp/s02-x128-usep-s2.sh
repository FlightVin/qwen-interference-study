#!/usr/bin/env bash
# Step 2 (owner §1): study 01's s01-usep-s2 continued from its round-64 checkpoint to round 128 (FAMILIES F-X128).
#EXP gpu=A100-80GB cpu=8 mem=64G time=03:30:00 env=grpo_wb secrets=wandb attempts=8

# HYPOTHESIS: the same run continued unchanged. The first resumed round must pass the exact-resume check
# (schedule = record for rounds 1-64; likelihood probes = the round-64 record). bf16 weights at rounds 96 and 128
# are evaluated on the large held-out set by s02-hx128-*.

export PYTHONPATH="$PWD/src"
export RUN="$PROJ_DATA/$MX_STUDY/runs/s01-usep-s2"

phase check 'test -f $MX_RUNDIR/check.ok' '
    test -f $RUN/ckpt.pt || { echo "no checkpoint in $RUN (copy ckpt64/s01-usep-s2 first)"; exit 1; }
    python - <<PY
import os, torch
m = torch.load(os.environ["RUN"] + "/ckpt.pt", map_location="cpu", weights_only=False, mmap=True)["meta"]
print("checkpoint:", m)
assert m["round"] >= 64 and m["arm"] == "usep" and m["seed"] == 2, m
PY
    touch $MX_RUNDIR/check.ok
'

phase train 'test -f $MX_RUNDIR/train.ok' '
    python src/scripts/train.py --arm usep --seed 2 --rounds 128 --resume-check --save-weights-at 96
    python - <<PY
import json, os
rs = [json.loads(l)["round"] for l in open(os.environ["RUN"] + "/rounds.jsonl") if l.strip()]
assert rs == list(range(1, 129)), "rounds.jsonl does not hold rounds 1-128 exactly once"
print("rounds.jsonl: rounds 1 .. 128 exactly once")
PY
    cp $RUN/eval_r*.json $RUN/ckpt_log.jsonl $RUN/resume_check_r*.json $MX_RESULTS/
    touch $MX_RUNDIR/train.ok
'
