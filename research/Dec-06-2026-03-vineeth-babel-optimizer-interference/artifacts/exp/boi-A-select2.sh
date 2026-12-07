#!/usr/bin/env bash
#EXP gpus=0 cpus=4 time=01:00:00 part=preempt mem=16G exclude=babel-m5-32
# HYPOTHESIS: none -- phase A re-selection after the grader audit (audits/phaseA-grader-audit.md): clear the 44 puzzle
# zero-success flags (true failures under Reasoning Gym's checker); exclude omni-1244 (Math-Verify false positive).
# Superseded outputs (selection v1, the partial baseline and pilot directories made from it) are renamed, not deleted.
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
export A=$PWD/research/Dec-06-2026-03-vineeth-babel-optimizer-interference/artifacts/audits
phase archive "test -f \$PROJ_DATA/phaseA/selected.v1-superseded/selection_report.json" "
  cd \$PROJ_DATA/phaseA && mv selected selected.v1-superseded && mkdir -p superseded-v1 \
  && { [ ! -d baseline ] || mv baseline superseded-v1/baseline; } && { [ ! -d pilots ] || mv pilots superseded-v1/pilots; } \
  && ls -la \$PROJ_DATA/phaseA \$PROJ_DATA/phaseA/superseded-v1 > \$AE_RESULTS/archive.txt
"
phase main "test -s \$AE_RESULTS/selection_report.json" "
  cd \$STUDY_CODE && \$PY -m boi.select --phase A --audit-clear \$A/phaseA-grader-clear.json --audit-exclude \$A/phaseA-grader-exclude.json --results \$AE_RESULTS
"
