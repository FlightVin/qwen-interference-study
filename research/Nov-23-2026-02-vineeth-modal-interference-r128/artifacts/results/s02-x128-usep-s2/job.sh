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
# Step 2 (owner §1): study 01's s01-usep-s2 continued from its round-64 checkpoint to round 128 (FAMILIES F-X128).
#EXP gpu=A100-80GB cpu=8 mem=64G time=01:45:00 env=grpo_wb secrets=wandb attempts=8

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

