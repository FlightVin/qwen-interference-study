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
# Upload of the analysis layer to W&B (owner 2026-11-23 §14): analysis run with tables and figures, artifact
# `s01-report`, and summary updates of the training runs (held-out re-evaluation, law per run).
# Input prepared on the laptop by reports/build/wb_prepare.py and put on the Volume at <study>/wbupload.
#EXP gpu=none cpu=2 mem=4G time=00:30:00 env=grpo_wb secrets=wandb attempts=2

# HYPOTHESIS: not an experiment; makes the analysis visible in W&B next to the training runs.

export PYTHONPATH="$PWD/src"
phase check 'test -f $MX_RUNDIR/check.ok' '
    test -f $PROJ_DATA/$MX_STUDY/wbupload/tables.json || { echo "no upload folder"; exit 1; }
    WB_DRY=1 python src/scripts/wb_analysis.py
    touch $MX_RUNDIR/check.ok
'
phase upload 'test -f $MX_RUNDIR/upload.ok' '
    python src/scripts/wb_analysis.py
    touch $MX_RUNDIR/upload.ok
'

