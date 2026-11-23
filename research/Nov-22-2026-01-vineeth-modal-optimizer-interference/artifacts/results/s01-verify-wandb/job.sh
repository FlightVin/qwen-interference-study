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
# Verify the Modal Secret `wandb`: the key is present in the container and W&B accepts it.
#EXP gpu=none cpu=1 mem=1024 time=00:05:00 env=base secrets=wandb

# HYPOTHESIS: WANDB_API_KEY is set and the W&B API returns the account it belongs to. The key is never printed.

phase check "test -f $MX_RESULTS/wandb.json" "
    python3 - <<PY
import base64, json, os, urllib.request
key = os.environ.get('WANDB_API_KEY', '')
out = {'key_present': bool(key), 'key_length': len(key)}
if key:
    req = urllib.request.Request('https://api.wandb.ai/graphql',
        data=json.dumps({'query': '{ viewer { username entity teams { edges { node { name } } } } }'}).encode(),
        headers={'Content-Type': 'application/json',
                 'Authorization': 'Basic ' + base64.b64encode(('api:' + key).encode()).decode()})
    try:
        v = json.load(urllib.request.urlopen(req, timeout=30))['data']['viewer']
        out.update(accepted=v is not None, default_entity=(v or {}).get('entity'),
                   teams=[e['node']['name'] for e in ((v or {}).get('teams') or {}).get('edges', [])])
    except Exception as e:
        out.update(accepted=False, error=type(e).__name__ + ': ' + str(e)[:200])
json.dump(out, open(os.environ['MX_RESULTS'] + '/wandb.json', 'w'), indent=1)
print({k: v for k, v in out.items() if k != 'teams'})
assert out.get('accepted'), out
PY
"

