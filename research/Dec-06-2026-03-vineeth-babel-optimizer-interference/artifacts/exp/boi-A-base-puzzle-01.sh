#!/usr/bin/env bash
#EXP gpus=1 cpus=10 time=06:00:00 part=general mem=96G exclude=babel-m5-32
# HYPOTHESIS: none -- phase A baseline: 128 fresh draws (purpose 'baseline') per selected puzzle item, shard 1/2.
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
export OUT=$PROJ_DATA/phaseA/baseline/puzzle
phase base "test -f $OUT/shard001.done" "
  mkdir -p $OUT && cd $STUDY_CODE && $PY -m boi.screen --phase A --task puzzle --roles train,heldout --mode baseline --selected --shard 1 --nshards 2 --out $OUT
"
phase summary "test -s \$AE_RESULTS/summary.json" "
  cd $STUDY_CODE && $PY -m boi.summarize --dir $OUT --shard 1 --out \$AE_RESULTS/summary.json
"
