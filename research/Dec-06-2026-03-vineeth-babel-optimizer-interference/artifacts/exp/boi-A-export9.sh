#!/usr/bin/env bash
#EXP gpus=0 cpus=4 time=01:00:00 mem=32G exclude=babel-m5-32
# HYPOTHESIS: none -- READ-ONLY export (12 Dec final export after all 19 runs complete) of compact logs of all Phase A runs (incl. live runs) for the intermediate report (owner amendment 3).
# Output is ~10-15 MB (> harvest cap); it is pulled with rsync from $AE_RESULTS/export. Nothing under phaseA/runs or phaseA/archive is modified.
# Also exports phaseA/archive (A-soap-HRsep-s1-attempt1: crashed first attempt, r1-96; A-soap-HR-s1-attempt-r80: attempt to r80 whose r80 write failed) to $AE_RESULTS/export_archive;
# the build analyses it in place of the restarted run via validity.json 'substitute' (path ../export_archive/...).
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase export "test -s \$AE_RESULTS/export/MANIFEST.json" "
  cd \$STUDY_CODE && \$PY -m boi.export --runs-dir \$PROJ_DATA/phaseA/archive --out \$AE_RESULTS/export_archive && \
  \$PY -m boi.export --runs-dir \$PROJ_DATA/phaseA/runs --out \$AE_RESULTS/export
"
