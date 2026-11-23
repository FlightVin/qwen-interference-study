#!/usr/bin/env bash
# ==========================================================================
# JOB PREAMBLE -- `mx submit` puts this text in front of every recipe.
# Generic: it knows nothing about any project.
#
# Contract for recipes:
#   phase <name> <done-predicate> <command...>
#     The predicate is eval'd; if it succeeds the phase is SKIPPED. Modal restarts a
#     preempted, crashed or timed-out run from the top of this script, so a finished
#     phase must cost seconds.
#   $MX_RUNDIR    scratch of THIS run, on the mx Volume, keyed <sha7>-<expsha7>
#   $MX_RESULTS   write SMALL distillates here; only this directory is harvested
#   $PROJ_DATA    the data Volume (/data): everything a LATER experiment reads
#   $HF_HOME      the Hugging Face cache Volume (/hf)
#   $MX_PREEMPT_FLAG  appears when Modal interrupts the container (30 s grace)
#   $MX_ATTEMPT   1 on the first attempt, 2 after the first restart, ...
#   cwd           the project code at the pinned commit ($MX_SHA)
# Variables a phase uses must be EXPORTed: `phase` runs a child shell.
# ==========================================================================
set -uo pipefail          # deliberately NOT -e: the status logic below must always run
export MX_STUDY MX_EXPID MX_SHA MX_RUNDIR MX_RESULTS MX_PREEMPT_FLAG MX_ATTEMPT PROJ_DATA HF_HOME
SECONDS=0
log() { echo "[$(date -u '+%F %T')] [+${SECONDS}s] $*"; }

log "===== MX JOB START ====="
log "study=$MX_STUDY exp=$MX_EXPID sha=$MX_SHA attempt=$MX_ATTEMPT host=$(hostname)"
[ "${MX_ATTEMPT:-1}" -gt 1 ] && log "*** RESTART: attempt $MX_ATTEMPT (finished phases are skipped) ***"
mkdir -p "$MX_RUNDIR" "$MX_RESULTS"

phase() {
    local name="$1" done_pred="$2"; shift 2
    if eval "$done_pred" >/dev/null 2>&1; then
        log "PHASE $name -- already complete, skipping"
        return 0
    fi
    log "PHASE $name -- running"
    # -e: the phase fails at its FIRST failing command.  -u: an unset variable is an error.
    # pipefail: a pipeline reports the failing stage.  Each of the three once turned a failed
    # run into a reported pass on the Slurm harness.  If a command may fail, write `cmd || true`.
    # No profile and no rc file: a run must not depend on anybody's shell configuration.
    env -u BASH_ENV -u ENV bash --noprofile --norc -euo pipefail -c "$*"
    local st=$?
    if [ $st -ne 0 ]; then
        log "PHASE $name -- FAILED (status $st)"
        [ $st -gt 128 ] && log "  (>128 = killed by signal $((st-128)))"
        exit $st
    fi
    log "PHASE $name -- ok"
}

mx_epilogue() {
    local st=$?
    log "===== MX JOB END  status=$st  elapsed=${SECONDS}s ====="
    if [ $st -eq 0 ]; then
        log "all phases complete; distillates in $MX_RESULTS:"
        ls -la "$MX_RESULTS" 2>/dev/null | tail -n +2 | while read -r l; do log "  $l"; done
    fi
    return 0
}
trap mx_epilogue EXIT
# A TERM from the runner (interruption, cancellation, time budget) ends the script with 143.
trap 'log "*** SIGTERM from the runner. Durable state is on the Volumes."; exit 143' TERM

# ===== recipe =====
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

