#!/usr/bin/env bash
#EXP gpus=1 cpus=10 time=36:00:00 part=general mem=96G exclude=babel-m5-32
# HYPOTHESIS: none -- (general-partition copy of boi-B-mascr-22; same command, same output dir; submit only after the preempt job is cancelled unstarted) phase B math screening shard 22/24 (Qwen3-1.7B thinking on, cap 30,720; 64 draws, stop at 6th success;
# same rule as phase A). All Omni-MATH candidates (train+heldout). Batches of 8 items so progress survives preemption.
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase screen "test -f \$PROJ_DATA/phaseB/screen/math/shard022.done" "
  mkdir -p \$PROJ_DATA/phaseB/screen/math && cd \$STUDY_CODE && \$PY -m boi.screen --phase B --task math --roles train,heldout --mode screen --shard 22 --nshards 24 --batch-items 8 --out \$PROJ_DATA/phaseB/screen/math
"
phase summary "test -s \$AE_RESULTS/summary.json" "
  cd \$STUDY_CODE && \$PY -m boi.summarize --dir \$PROJ_DATA/phaseB/screen/math --shard 22 --out \$AE_RESULTS/summary.json
"
