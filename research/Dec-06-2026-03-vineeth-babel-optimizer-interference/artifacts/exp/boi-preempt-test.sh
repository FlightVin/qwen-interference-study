#!/usr/bin/env bash
#EXP gpus=1 cpus=2 time=00:30:00 part=preempt
# HYPOTHESIS: none -- preemption-recovery test. Phase `once` must not rerun after a requeue; phase
# `count` checkpoints a counter every second and must resume from the checkpoint, not from zero.
# The orchestrator requeues the job (ae slurm requeue) while `count` runs.
export PROJ_DATA=/data/user_data/$USER/research/Dec-06-2026-03-vineeth-babel-optimizer-interference
export P=$PROJ_DATA/selftest/preempt-$AE_SHA
phase once "test -f \$P/once.done" "
  mkdir -p \$P; echo \"\$(date -u +%FT%TZ) restart=\${SLURM_RESTART_COUNT:-0}\" >> \$P/once.log; touch \$P/once.done
"
phase count "test -f \$P/count.done" "
  n=0; [ -f \$P/ckpt ] && n=\$(cat \$P/ckpt)
  echo \"resume_from=\$n restart=\${SLURM_RESTART_COUNT:-0} host=\$(hostname)\" >> \$P/count.log
  while [ \$n -lt 240 ]; do n=\$((n+1)); echo \$n > \$P/ckpt.tmp && mv \$P/ckpt.tmp \$P/ckpt; sleep 1; done
  touch \$P/count.done
"
phase report "test -s \$AE_RESULTS/preempt.json" "
  python3 - <<PY
import json,os
P=os.environ['P']
once=open(P+'/once.log').read().strip().splitlines()
cnt=open(P+'/count.log').read().strip().splitlines()
json.dump({'once_runs':len(once),'count_log':cnt,'final':int(open(P+'/ckpt').read()),
 'restart_count':int(os.environ.get('SLURM_RESTART_COUNT','0') or 0)},open(os.environ['AE_RESULTS']+'/preempt.json','w'),indent=1)
PY
"
