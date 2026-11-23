#!/usr/bin/env bash
# Training run s01-unoclip-s2 (PROJECT.md section 6, arm `unoclip`).
#EXP gpu=A100-80GB cpu=8 mem=64G time=00:45:00 env=grpo_wb secrets=wandb attempts=8

# HYPOTHESIS: see FAMILIES.md (F-mech). The run follows section 4 except what section 6 lists for `unoclip`.

export PYTHONPATH="$PWD/src"
export RUN="$PROJ_DATA/$MX_STUDY/runs/s01-unoclip-s2"

phase train 'test -f $MX_RUNDIR/train.ok' '
    python src/scripts/train.py --arm unoclip --seed 2 
    python - <<PY
import json, os
rs = [json.loads(l)["round"] for l in open(os.environ["RUN"] + "/rounds.jsonl") if l.strip()]
assert rs == list(range(1, max(rs) + 1)), "rounds.jsonl does not hold each round exactly once"
print("rounds.jsonl: rounds 1 ..", max(rs), "exactly once")
PY
    cp $RUN/ckpt_log.jsonl $MX_RESULTS/ 2>/dev/null || true
    touch $MX_RUNDIR/train.ok
'

phase cleanup 'test -f $MX_RUNDIR/clean.ok' '
    rm -f $RUN/ckpt.pt; echo "full checkpoint deleted (non-core arm, PROJECT.md section 9)"; touch $MX_RUNDIR/clean.ok
'
