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
# Verify the phase-2 main-study data that was uploaded to the /data Volume on 2026-11-22.
#EXP gpu=none cpu=2 mem=4096 time=00:15:00 env=base

# HYPOTHESIS: every file under /data/phase2-main-study matches the SHA-256 manifest made on the laptop,
# and the seven dataset files have the structure that scripts/train_grpo.py of phase 2 loads.

phase verify "test -f $MX_RESULTS/verify.json" "
    python3 - <<PY
import hashlib, json, os, gzip
from pathlib import Path
R = Path(os.environ['PROJ_DATA']) / 'phase2-main-study'
bad, n = [], 0
for line in (R / 'MANIFEST.sha256').read_text().splitlines():
    h, p = line.split(None, 1); p = p.strip(); n += 1
    f = R / p
    if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != h: bad.append(p)
out = {'manifest_files': n, 'mismatched_or_missing': bad[:20], 'n_bad': len(bad), 'datasets': {}, 'runs': {}}
F = R / 'data' / 'final'
for k in ('hard_train', 'hard_heldout', 'math500_check', 'companion_related', 'companion_conflicting',
          'companion_guided', 'companion_unrelated'):
    d = json.loads((F / (k + '.json')).read_text()); it = d['items']
    e = {'sha256': hashlib.sha256((F / (k + '.json')).read_bytes()).hexdigest(), 'n_items': len(it),
         'top_keys': sorted(x for x in d if x != 'items'), 'item_keys': sorted(it[0])}
    if k.startswith('hard'):
        ns = [len(x.get('correct_solutions', [])) for x in it]
        e['correct_solutions_per_item'] = [min(ns), max(ns)]
    if k == 'companion_unrelated':
        t = {}
        for x in it: t[x['task']] = t.get(x['task'], 0) + 1
        e['tasks'] = t
    if 'pair_hard_id' in it[0]: e['distinct_pair_hard_ids'] = len({x['pair_hard_id'] for x in it})
    out['datasets'][k] = e
tr = {x['id'] for x in json.loads((F / 'hard_train.json').read_text())['items']}
ho = {x['id'] for x in json.loads((F / 'hard_heldout.json').read_text())['items']}
out['train_heldout_overlap'] = len(tr & ho)
for run in sorted((R / 'data' / 'runs').iterdir()):
    rp = run / 'rounds.jsonl'
    rounds = [json.loads(l) for l in rp.read_text().splitlines() if l] if rp.exists() else []
    out['runs'][run.name] = {'rounds': len(rounds), 'last_round': rounds[-1]['round'] if rounds else None,
        'evals': sorted(p.name for p in run.glob('eval_r*.json')),
        'sample_files': len(list((run / 'samples').glob('*.gz'))) if (run / 'samples').is_dir() else 0,
        'step_keys': sorted(rounds[-1]['steps'][0]) if rounds else None,
        'has_update_split': bool(rounds and (rounds[-1]['steps'][0].get('update') or {}).get('norm_u_hard') is not None)}
json.dump(out, open(os.environ['MX_RESULTS'] + '/verify.json', 'w'), indent=1)
print(json.dumps({k: out[k] for k in ('manifest_files', 'n_bad', 'train_heldout_overlap')}))
assert not bad, bad[:5]
PY
"

