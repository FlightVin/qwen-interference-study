#!/usr/bin/env bash
#EXP gpus=0 cpus=4 time=00:30:00 part=preempt mem=16G exclude=babel-m5-32
# HYPOTHESIS: none -- distill the partial record (rounds 1-8) of the cancelled SGD 2.5e-2 pilot (policy collapse) as stability evidence
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase distill "test -s \$AE_RESULTS/rounds.jsonl" "
  cd \$STUDY_CODE && \$PY -m boi.distill --run \$PROJ_DATA/phaseA/pilots/A-sgd-HR-s100-pilot2-lr2.5e-2 --out \$AE_RESULTS
"
