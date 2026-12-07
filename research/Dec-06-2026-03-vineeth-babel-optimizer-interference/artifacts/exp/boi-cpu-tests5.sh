#!/usr/bin/env bash
#EXP gpus=0 cpus=16 time=02:00:00 part=preempt mem=64G exclude=babel-m5-32
# HYPOTHESIS: none -- rerun of test_separate.py after fixing the SOAP set-up-step assertion; one-line tracebacks
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase main "test -s \$AE_RESULTS/pytest.txt" "
  cd \$STUDY_CODE && \$PY -m pytest tests/test_separate.py -q -rf --tb=line --no-header -p no:cacheprovider 2>&1 | tail -60 > \$AE_RESULTS/pytest.txt.tmp; rc=\${PIPESTATUS[0]}; mv \$AE_RESULTS/pytest.txt.tmp \$AE_RESULTS/pytest.txt; exit \$rc
"
