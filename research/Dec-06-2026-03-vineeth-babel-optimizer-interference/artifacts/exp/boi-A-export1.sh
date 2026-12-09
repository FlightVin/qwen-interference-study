#!/usr/bin/env bash
#EXP gpus=0 cpus=4 time=01:00:00 mem=32G exclude=babel-m5-32
# HYPOTHESIS: none -- READ-ONLY export of compact logs of all Phase A runs (incl. live runs) for the intermediate report (owner amendment 3).
# Output is ~10-15 MB (> harvest cap); it is pulled with rsync from $AE_RESULTS/export. Nothing under phaseA/runs is modified.
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase export "test -s \$AE_RESULTS/export/MANIFEST.json" "
  cd \$STUDY_CODE && \$PY -m boi.export --runs-dir \$PROJ_DATA/phaseA/runs --out \$AE_RESULTS/export
"
