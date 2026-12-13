#!/usr/bin/env bash
#EXP gpus=0 cpus=16 time=02:00:00 part=preempt mem=64G exclude=babel-m5-32
# HYPOTHESIS: none -- retry of cpu-tests13 (2 failures: my test expected 7 fused tensors, the right count is 6; code unchanged). cpu-tests12 (green) code plus the Phase B code-freeze items: SOAP eigh fp64 fallback (bit-identical when fp32 succeeds) and the full vLLM sync check at each job start (tests/test_freeze.py, CPU fakes). Full suite checks Phase A behaviour unchanged.
# errors). Phase quick: checkpoint/resume tests only (fast gate before resubmitting jobs on this code). Phase full: whole CPU suite.
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase quick "test -s \$AE_RESULTS/pytest-quick.txt" "
  cd \$STUDY_CODE && \$PY -m pytest tests -q -rf --tb=short --no-header -p no:cacheprovider -k 'ckpt or resume or checkpoint or freeze or eigh or sync' 2>&1 | tail -80 > \$AE_RESULTS/pytest-quick.txt.tmp; rc=\${PIPESTATUS[0]}; mv \$AE_RESULTS/pytest-quick.txt.tmp \$AE_RESULTS/pytest-quick.txt; exit \$rc
"
phase full "test -s \$AE_RESULTS/pytest.txt" "
  cd \$STUDY_CODE && \$PY -m pytest tests -q -rf --tb=line --no-header -p no:cacheprovider 2>&1 | tail -80 > \$AE_RESULTS/pytest.txt.tmp; rc=\${PIPESTATUS[0]}; mv \$AE_RESULTS/pytest.txt.tmp \$AE_RESULTS/pytest.txt; exit \$rc
"
