#!/usr/bin/env bash
# Unit tests and fake-model end-to-end tests of src/ on the study image (CPU; the laptop has no PyTorch).
#EXP gpu=none cpu=8 mem=16G time=00:45:00 env=grpo_wb

# HYPOTHESIS: every unit test passes (including the separate-state equivalence test, PROJECT.md section 6),
# and train.py runs every arm end to end on a tiny model with a fake sampler, and resumes exactly.

export RI_STUDY_DATA="$MX_RUNDIR/fake"
export PYTHONPATH="$PWD/src"

phase freeze 'test -f $MX_RESULTS/pip-freeze.txt' '
    pip freeze > $MX_RESULTS/pip-freeze.txt; python -c "import torch, vllm, wandb; print(torch.__version__, vllm.__version__, wandb.__version__)"
'

phase unit 'test -f $MX_RUNDIR/unit.ok' '
    python -m unittest discover -s tests -v 2>&1 | tee $MX_RESULTS/unittest.txt
    touch $MX_RUNDIR/unit.ok
'

phase e2e 'test -f $MX_RUNDIR/e2e.ok' '
    rm -rf "$RI_STUDY_DATA/runs"   # a restarted attempt starts the fake runs afresh (scratch of this run only)
    python -c "import json; json.dump({\"mu\": [0.5] * 48}, open(\"$MX_RUNDIR/mu.json\", \"w\"))"
    for arm in h u usep hyoked uh uhsep peasy phard ub2 hb2 hevent unoclip ualt; do
        echo "=== arm $arm"
        python src/scripts/train.py --fake --arm $arm --seed 2 --rounds 2 --no-wandb --lr-mult-file $MX_RUNDIR/mu.json \
            --eval-plan "2:hard_heldout,easy_heldout,hardpz_heldout,math500" > $MX_RUNDIR/e2e-$arm.log 2>&1 \
            || { tail -40 $MX_RUNDIR/e2e-$arm.log; exit 1; }
        grep -E "^r00|== eval|DONE" $MX_RUNDIR/e2e-$arm.log || true
    done
    touch $MX_RUNDIR/e2e.ok
'

phase early-preempt 'test -f $MX_RUNDIR/early.ok' '
    rm -rf "$RI_STUDY_DATA/runs/early-test"
    # interrupted before the first checkpoint: the rerun must restart from round 1 and keep the partial record aside
    python src/scripts/train.py --fake --arm h --seed 5 --rounds 3 --ckpt-every 8 --stop-after 1 --no-wandb --run early-test > $MX_RUNDIR/early1.log 2>&1 || { tail -30 $MX_RUNDIR/early1.log; exit 1; }
    rm -f $RI_STUDY_DATA/runs/early-test/ckpt.pt $RI_STUDY_DATA/runs/early-test/ckpt_log.jsonl
    python src/scripts/train.py --fake --arm h --seed 5 --rounds 3 --ckpt-every 8 --no-wandb --run early-test > $MX_RUNDIR/early2.log 2>&1 || { tail -30 $MX_RUNDIR/early2.log; exit 1; }
    grep -E "restarting from round 1|DONE" $MX_RUNDIR/early2.log
    ls $RI_STUDY_DATA/runs/early-test/ | grep before-first-ckpt
    touch $MX_RUNDIR/early.ok
'

phase resume 'test -f $MX_RESULTS/e2e.json' '
    rm -rf "$RI_STUDY_DATA/runs/resume-test"
    python src/scripts/train.py --fake --arm usep --seed 3 --rounds 3 --ckpt-every 2 --stop-after 2 --no-wandb --run resume-test > $MX_RUNDIR/resume1.log 2>&1 || { tail -30 $MX_RUNDIR/resume1.log; exit 1; }
    python src/scripts/train.py --fake --arm usep --seed 3 --rounds 3 --ckpt-every 2 --no-wandb --run resume-test > $MX_RUNDIR/resume2.log 2>&1 || { tail -30 $MX_RUNDIR/resume2.log; exit 1; }
    grep -E "resumed|^r00|DONE" $MX_RUNDIR/resume1.log $MX_RUNDIR/resume2.log
    python - <<PY
import json, os
from pathlib import Path
D = Path(os.environ["RI_STUDY_DATA"]) / "runs"
out = {}
for run in sorted(p.name for p in D.iterdir()):
    rs = [json.loads(l) for l in (D / run / "rounds.jsonl").read_text().splitlines() if l]
    s = rs[-1]["steps"][-1]
    out[run] = {"rounds": [r["round"] for r in rs], "evals": sorted(p.name for p in (D / run).glob("eval_r*.json")),
                "U_hard": [r["U_hard"] for r in rs], "U_comp": [r["U_comp"] for r in rs],
                "skipped": [r["skipped_steps"] for r in rs], "n_steps": len(rs[-1]["steps"]),
                "lr": s["lr"], "share": rs[-1]["share"], "weights": rs[-1]["weights"],
                "ckpt_log": (D / run / "ckpt_log.jsonl").read_text().splitlines() if (D / run / "ckpt_log.jsonl").exists() else None}
json.dump(out, open(os.environ["MX_RESULTS"] + "/e2e.json", "w"), indent=1)
r = out["resume-test"]
assert r["rounds"] == [1, 2, 3], r["rounds"]
print("resume rounds", r["rounds"])
PY
'
