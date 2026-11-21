#!/usr/bin/env bash
# Self-test 3 of 4 (one T4 for about one minute, about 1 cent): a GPU is visible and idle.
#EXP gpu=T4 cpu=1 mem=2048 time=00:05:00 env=base

# HYPOTHESIS: nvidia-smi reports one Tesla T4 with (almost) no memory in use.

phase gpu "test -f $MX_RESULTS/gpu.json" "
    nvidia-smi --query-gpu=name,memory.used,memory.total,driver_version --format=csv,noheader | tee $MX_RUNDIR/gpu.csv
    python3 - <<PY
import json, os
name, used, total, drv = [x.strip() for x in open(os.environ['MX_RUNDIR'] + '/gpu.csv').readline().split(',')]
json.dump({'gpu': name, 'memory_used': used, 'memory_total': total, 'driver': drv,
           'idle': int(used.split()[0]) < 500}, open(os.environ['MX_RESULTS'] + '/gpu.json', 'w'), indent=1)
PY
    cat $MX_RESULTS/gpu.json
"
