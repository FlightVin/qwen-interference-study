#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=01:00:00 part=preempt mem=16G exclude=babel-m5-32
# HYPOTHESIS: none -- cap choice for phase B from the cap pilots (development items): truncation, success and cost per cap
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase main "test -s \$AE_RESULTS/capcurve.json" "
  cd \$STUDY_CODE && \$PY -m boi.cap_curve --dir \$PROJ_DATA/phaseB/pilot/cappilot-math --dir \$PROJ_DATA/phaseB/pilot/cappilot-puzzle --out \$AE_RESULTS/capcurve.json
"
