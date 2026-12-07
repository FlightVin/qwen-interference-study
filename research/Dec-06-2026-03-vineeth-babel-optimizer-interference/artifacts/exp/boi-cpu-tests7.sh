#!/usr/bin/env bash
#EXP gpus=0 cpus=16 time=02:00:00 part=preempt mem=64G exclude=babel-m5-32
# HYPOTHESIS: none -- full CPU suite after owner amendment 2 (128 rounds: 16-pass schedule, eval every 16 rounds, panel at r64 and r128, no final weights)
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase main "test -s \$AE_RESULTS/pytest.txt" "
  cd \$STUDY_CODE && \$PY -m pytest tests -q -rf --tb=line --no-header -p no:cacheprovider 2>&1 | tail -80 > \$AE_RESULTS/pytest.txt.tmp; rc=\${PIPESTATUS[0]}; mv \$AE_RESULTS/pytest.txt.tmp \$AE_RESULTS/pytest.txt; exit \$rc
"
