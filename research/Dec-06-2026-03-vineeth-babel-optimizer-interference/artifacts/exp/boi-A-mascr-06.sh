#!/usr/bin/env bash
#EXP gpus=1 cpus=10 time=12:00:00 part=general mem=96G exclude=babel-m5-32
# HYPOTHESIS: none -- phase A math screening shard 6/12 (64 draws, stop at 6th success)
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase screen "test -f \$PROJ_DATA/phaseA/screen/math/shard006.done" "
  mkdir -p \$PROJ_DATA/phaseA/screen/math && cd \$STUDY_CODE && \$PY -m boi.screen --phase A --task math --roles train,heldout --mode screen --shard 6 --nshards 12 --out \$PROJ_DATA/phaseA/screen/math
"
phase summary "test -s \$AE_RESULTS/summary.json" "
  cd \$STUDY_CODE && \$PY -m boi.summarize --dir \$PROJ_DATA/phaseA/screen/math --shard 6 --out \$AE_RESULTS/summary.json
"
