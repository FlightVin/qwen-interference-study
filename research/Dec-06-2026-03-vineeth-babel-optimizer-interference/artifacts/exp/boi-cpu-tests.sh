#!/usr/bin/env bash
#EXP gpus=0 cpus=16 time=02:00:00 mem=64G
# HYPOTHESIS: none -- optimizer reference tests and trainer invariants (CPU, fp32), then the frozen candidate
# universes and split roles (before any screening).
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase tests "test -s \$AE_RESULTS/pytest.txt" "
  cd \$STUDY_CODE && \$PY -m pytest tests -q -x --no-header -p no:cacheprovider 2>&1 | tail -40 > \$AE_RESULTS/pytest.txt.tmp; rc=\${PIPESTATUS[0]}
  mv \$AE_RESULTS/pytest.txt.tmp \$AE_RESULTS/pytest.txt; exit \$rc
"
phase candidates "test -s \$PROJ_DATA/candidates/roles_manifest.json" "
  cd \$STUDY_CODE && \$PY -m boi.build_candidates --results \$AE_RESULTS
"
