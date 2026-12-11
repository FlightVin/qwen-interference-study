#!/usr/bin/env bash
#EXP gpus=0 cpus=16 time=02:00:00 part=preempt mem=64G exclude=babel-m5-32
# HYPOTHESIS: none -- (retry of cpu-tests8: the new test used monkeypatch.undo(), which also undid small_clip) tests for try_save_ckpt (a failed checkpoint write no longer kills training; 10 Dec nas5 iostream
# errors). Phase quick: checkpoint/resume tests only (fast gate before resubmitting jobs on this code). Phase full: whole CPU suite.
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase quick "test -s \$AE_RESULTS/pytest-quick.txt" "
  cd \$STUDY_CODE && \$PY -m pytest tests -q -rf --tb=short --no-header -p no:cacheprovider -k 'ckpt or resume or checkpoint' 2>&1 | tail -80 > \$AE_RESULTS/pytest-quick.txt.tmp; rc=\${PIPESTATUS[0]}; mv \$AE_RESULTS/pytest-quick.txt.tmp \$AE_RESULTS/pytest-quick.txt; exit \$rc
"
phase full "test -s \$AE_RESULTS/pytest.txt" "
  cd \$STUDY_CODE && \$PY -m pytest tests -q -rf --tb=line --no-header -p no:cacheprovider 2>&1 | tail -80 > \$AE_RESULTS/pytest.txt.tmp; rc=\${PIPESTATUS[0]}; mv \$AE_RESULTS/pytest.txt.tmp \$AE_RESULTS/pytest.txt; exit \$rc
"
