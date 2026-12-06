#!/usr/bin/env bash
#EXP gpus=0 cpus=8 time=01:00:00 part=general mem=32G exclude=babel-m5-32
# HYPOTHESIS: none -- build AIME expansion candidates (math), roles 50/50, dedup vs all existing candidates
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase main "test -s \$AE_RESULTS/expansion1_manifest.json" "
  cd \$STUDY_CODE && HF_HUB_OFFLINE=0 \$PY -m boi.build_expansion --results \$AE_RESULTS
"
