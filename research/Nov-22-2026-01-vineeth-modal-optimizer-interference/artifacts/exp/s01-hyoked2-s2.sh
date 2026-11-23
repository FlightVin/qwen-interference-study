#!/usr/bin/env bash
# Training run s01-hyoked2-s2 (PROJECT.md section 6, arm `hyoked2`).
#EXP gpu=A100-80GB cpu=8 mem=64G time=03:30:00 env=grpo_wb secrets=wandb attempts=8 after=s01-hyoked-s2

# HYPOTHESIS: see FAMILIES.md (F-yoked). The run follows section 4 except what section 6 lists for `hyoked2`.

export PYTHONPATH="$PWD/src"
export RUN="$PROJ_DATA/$MX_STUDY/runs/s01-hyoked2-s2"

phase yoke 'test -f $PROJ_DATA/$MX_STUDY/yoke/s01-hyoked2-s2.json' '
    mkdir -p $PROJ_DATA/$MX_STUDY/yoke
    python src/scripts/yoke.py --seed 2 --out $PROJ_DATA/$MX_STUDY/yoke/s01-hyoked2-s2.json --correct --rounds 64
    cp $PROJ_DATA/$MX_STUDY/yoke/s01-hyoked2-s2.json $MX_RESULTS/yoke.json
'

phase train 'test -f $MX_RUNDIR/train.ok' '
    python src/scripts/train.py --arm hyoked2 --seed 2 --rounds 64 --lr-mult-file $PROJ_DATA/$MX_STUDY/yoke/s01-hyoked2-s2.json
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
