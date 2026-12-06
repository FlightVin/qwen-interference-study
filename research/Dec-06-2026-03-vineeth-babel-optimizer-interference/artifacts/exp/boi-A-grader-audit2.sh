#!/usr/bin/env bash
#EXP gpus=0 cpus=4 time=01:00:00 part=preempt mem=32G exclude=babel-m5-32
# HYPOTHESIS: none -- grader audit part 2: every success on selected math items; LaTeX-space puzzle answers
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase main "test -s \$AE_RESULTS/grader_audit2.json" "
  cd \$STUDY_CODE && \$PY -m boi.grader_audit --phase A --part2 --results \$AE_RESULTS
"
