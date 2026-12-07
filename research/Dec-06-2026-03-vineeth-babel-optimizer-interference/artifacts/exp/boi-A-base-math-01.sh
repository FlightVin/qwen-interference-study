#!/usr/bin/env bash
#EXP gpus=1 cpus=10 time=06:00:00 part=general mem=96G exclude=babel-m5-32
# HYPOTHESIS: none -- phase A baseline: 128 fresh draws (purpose 'baseline') per selected math item, shard 1/2.
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
export OUT=$PROJ_DATA/phaseA/baseline/math
# v2: the v1 shard-1 job was cancelled 10 min into its run while selection v2 archived the baseline directory; move
# any shard-1 file it left in the new directory aside (shard 1 of v2 has not run yet), so no v1 item is reused.
phase prep "test -f $OUT/.v2-prep-shard001" "
  mkdir -p $OUT/texts $PROJ_DATA/phaseA/superseded-v1/stray-math-shard001 && for f in $OUT/shard001.jsonl $OUT/shard001.done $OUT/texts/shard001.jsonl.gz; do if [ -e \$f ]; then ls -la \$f; mv \$f $PROJ_DATA/phaseA/superseded-v1/stray-math-shard001/; fi; done > \$AE_RESULTS/prep.txt; touch $OUT/.v2-prep-shard001
"
phase base "test -f $OUT/shard001.done" "
  mkdir -p $OUT && cd $STUDY_CODE && $PY -m boi.screen --phase A --task math --roles train,heldout --mode baseline --selected --shard 1 --nshards 2 --out $OUT
"
phase summary "test -s \$AE_RESULTS/summary.json" "
  cd $STUDY_CODE && $PY -m boi.summarize --dir $OUT --shard 1 --out \$AE_RESULTS/summary.json
"
