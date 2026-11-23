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
# Full-size canary (PROJECT.md section 7, step 3): easy-puzzle probes, 3 joint rounds with a checkpoint and a
# resume in a second process, weight-sync checks, W&B, one evaluation of each cost class; then the same with
# separate Adam states (no evaluations: their cost does not depend on the optimizer).
#EXP gpu=A100-80GB cpu=8 mem=64G time=02:00:00 env=grpo_wb secrets=wandb attempts=3

# HYPOTHESIS: the full protocol fits on one A100-80GB in both state modes; the measured seconds per round and
# per evaluation give the budget table. Fails if memory, weight sync, resume or W&B break.

export PYTHONPATH="$PWD/src"
export RUNS="$PROJ_DATA/$MX_STUDY/runs"
export EVP="3:hard_heldout,math500,easy_train"

phase gpu 'test -f $MX_RUNDIR/gpu.ok' '
    nvidia-smi --query-gpu=name,memory.total --format=csv | tee $MX_RESULTS/gpu.txt; touch $MX_RUNDIR/gpu.ok
'

phase easy-probes 'test -f $PROJ_DATA/$MX_STUDY/pools/probes_easy.json' '
    python src/scripts/build_pools.py easy-probes
'

phase u-part1 'test -f $RUNS/s01-canary-u-s2/ckpt.pt' '
    python src/scripts/train.py --arm canary-u --seed 2 --canary --hardpz-probes-from-easy --ckpt-every 2 --stop-after 2 --eval-plan "$EVP"
'

phase u-part2 'test -f $RUNS/s01-canary-u-s2/eval_r003.json' '
    python src/scripts/train.py --arm canary-u --seed 2 --canary --hardpz-probes-from-easy --ckpt-every 2 --eval-plan "$EVP"
    cp $RUNS/s01-canary-u-s2/ckpt_log.jsonl $MX_RESULTS/ckpt_log_u.jsonl
    mkdir -p $MX_RESULTS/u && cp $RUNS/s01-canary-u-s2/rounds.jsonl $RUNS/s01-canary-u-s2/run.json $RUNS/s01-canary-u-s2/eval_r003.json $MX_RESULTS/u/
'

phase usep-part1 'test -f $RUNS/s01-canary-usep-s2/ckpt.pt' '
    python src/scripts/train.py --arm canary-usep --seed 2 --canary --hardpz-probes-from-easy --ckpt-every 2 --stop-after 2 --eval-plan ""
'

phase usep-part2 'test -f $MX_RESULTS/usep/rounds.jsonl' '
    python src/scripts/train.py --arm canary-usep --seed 2 --canary --hardpz-probes-from-easy --ckpt-every 2 --eval-plan ""
    mkdir -p $MX_RESULTS/usep && cp $RUNS/s01-canary-usep-s2/rounds.jsonl $RUNS/s01-canary-usep-s2/run.json $RUNS/s01-canary-usep-s2/ckpt_log.jsonl $MX_RESULTS/usep/
'

phase cleanup 'test -f $MX_RUNDIR/clean.ok' '
    rm -f $RUNS/s01-canary-u-s2/ckpt.pt $RUNS/s01-canary-usep-s2/ckpt.pt; touch $MX_RUNDIR/clean.ok
'

