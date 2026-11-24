#!/usr/bin/env bash
# Unit tests and fake-model end-to-end tests of the study-02 code paths (CPU): resume check, bf16 weights at chosen
# rounds, rescue start from a shared-state checkpoint, the large held-out set in an evaluation plan.
#EXP gpu=none cpu=8 mem=16G time=00:45:00 env=grpo_wb

# HYPOTHESIS: every unit test passes; a fake run resumed with --resume-check passes the check (schedule equals the
# record, likelihoods equal the last record); a fake rescue starts at round 3 with both states copied and passes it.

export RI_STUDY_DATA="$MX_RUNDIR/fake"
export PYTHONPATH="$PWD/src"
export F="$RI_STUDY_DATA/runs"

phase unit 'test -f $MX_RUNDIR/unit.ok' '
    python -m unittest discover -s tests -v 2>&1 | tee $MX_RESULTS/unittest.txt | tail -5
    grep -q "^OK" $MX_RESULTS/unittest.txt
    touch $MX_RUNDIR/unit.ok
'

phase e2e 'test -f $MX_RESULTS/e2e.json' '
    rm -rf "$F"
    T="python src/scripts/train.py --fake --no-wandb --seed 2 --ckpt-every 2"
    $T --arm u --run x-u --rounds 3 --stop-after 2 > $MX_RUNDIR/u1.log 2>&1 || { tail -30 $MX_RUNDIR/u1.log; exit 1; }
    mkdir -p $F/src $F/x-rescue
    cp $F/x-u/ckpt.pt $F/src/ckpt.pt
    cp $F/x-u/rounds.jsonl $F/x-u/run.json $F/x-rescue/
    $T --arm u --run x-u --rounds 4 --resume-check --save-weights-at 3 --eval-plan "4:hard_heldout_large" > $MX_RUNDIR/u2.log 2>&1 || { tail -30 $MX_RUNDIR/u2.log; exit 1; }
    $T --arm rescue --run x-rescue --rounds 4 --resume-check --init-from $F/src/ckpt.pt > $MX_RUNDIR/r1.log 2>&1 || { tail -30 $MX_RUNDIR/r1.log; exit 1; }
    # resumed after its last round (a job stopped right after the final checkpoint): check passes, exits cleanly
    rm $F/x-u/eval_r004.json        # as s02-x128-h-s2: stopped after the final checkpoint, before its evaluation
    $T --arm u --run x-u --rounds 4 --resume-check --eval-plan "4:hard_heldout_large" > $MX_RUNDIR/u3.log 2>&1 || { tail -30 $MX_RUNDIR/u3.log; exit 1; }
    test -f $F/x-u/resume_check_r005.json && test -f $F/x-u/eval_r004.json || { echo "no resume check or evaluation after the last round"; tail -20 $MX_RUNDIR/u3.log; exit 1; }
    grep -hE "resume check|initialised|^r00|DONE|== eval" $MX_RUNDIR/u2.log $MX_RUNDIR/r1.log $MX_RUNDIR/u3.log
    python - <<PY
import json, os
from pathlib import Path
F = Path(os.environ["RI_STUDY_DATA"]) / "runs"
out = {}
for run in ("x-u", "x-rescue"):
    rs = [json.loads(l) for l in (F / run / "rounds.jsonl").read_text().splitlines() if l]
    chk = json.loads((F / run / "resume_check_r003.json").read_text())
    out[run] = {"rounds": [r["round"] for r in rs], "check": chk, "files": sorted(p.name for p in (F / run).iterdir()),
                "arm": json.loads((F / run / "run.json").read_text())["arm"],
                "U_hard_r3": rs[2]["U_hard"], "U_comp_r3": rs[2]["U_comp"]}
    assert [r["round"] for r in rs] == [1, 2, 3, 4], run
    assert chk["pass"] and chk["likelihood_max_rel_diff"] == 0.0, chk
assert "weights_r003.safetensors" in out["x-u"]["files"] and "eval_r004.json" in out["x-u"]["files"]
assert out["x-rescue"]["arm"] == "rescue" and out["x-rescue"]["check"]["init_from"]
json.dump(out, open(os.environ["MX_RESULTS"] + "/e2e.json", "w"), indent=1)
print(json.dumps({k: {"rounds": v["rounds"], "pass": v["check"]["pass"], "U_hard_r3": v["U_hard_r3"]} for k, v in out.items()}))
PY
'
