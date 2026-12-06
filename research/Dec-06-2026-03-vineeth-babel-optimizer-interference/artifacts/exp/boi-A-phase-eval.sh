#!/usr/bin/env bash
#EXP gpus=1 cpus=10 time=04:00:00 part=general mem=96G exclude=babel-m5-32
# HYPOTHESIS: none -- phase A round-0 evaluation of the original weights (held-out sets and panel), shared by all runs
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase main "test -s \$AE_RESULTS/eval_baseline.json" "
  cd \$STUDY_CODE && \$PY -m boi.phase_eval --phase A --out \$PROJ_DATA/phaseA/eval_baseline.json --results \$AE_RESULTS
"
