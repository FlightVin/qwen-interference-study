#!/usr/bin/env bash
#EXP gpus=0 cpus=8 time=01:00:00 part=general mem=32G
# HYPOTHESIS: none -- rebuild frozen roles after fixing puzzle duplicate resolution (before any screening read them)
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase main "test -s \$AE_RESULTS/roles_manifest.json" "
  cd \$STUDY_CODE && mv \$PROJ_DATA/candidates \$PROJ_DATA/candidates.v0-superseded && \$PY -m boi.build_candidates --results \$AE_RESULTS && sha256sum \$PROJ_DATA/candidates/math.jsonl \$PROJ_DATA/candidates.v0-superseded/math.jsonl > \$AE_RESULTS/math_hash_compare.txt
"
