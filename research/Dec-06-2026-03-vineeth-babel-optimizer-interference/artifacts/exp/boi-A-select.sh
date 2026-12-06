#!/usr/bin/env bash
#EXP gpus=0 cpus=4 time=01:00:00 part=preempt mem=16G exclude=babel-m5-32
# HYPOTHESIS: none -- phase A eligibility and balanced selection (frozen rule)
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase main "test -s \$AE_RESULTS/selection_report.json" "
  cd \$STUDY_CODE && \$PY -m boi.select --phase A --results \$AE_RESULTS
"
