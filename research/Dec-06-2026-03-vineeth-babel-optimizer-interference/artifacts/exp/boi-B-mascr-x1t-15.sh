#!/usr/bin/env bash
#EXP gpus=1 cpus=10 time=24:00:00 part=general mem=96G exclude=babel-m5-32
# HYPOTHESIS: none -- phase B math expansion screening, TRAIN role only, shard 15/16 of math_ext1 (≈29 items; Qwen3-1.7B thinking on, cap 30,720; 64 draws, stop at 6th success; same rule as the main screen). Submit only if the bin re-check (DECISIONS 2026-12-15 ≈10:50Z) finds a train bin short.
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase screen "test -f \$PROJ_DATA/phaseB/screen/math/math_ext1/shard015.done" "
  mkdir -p \$PROJ_DATA/phaseB/screen/math/math_ext1 && cd \$STUDY_CODE && \$PY -m boi.screen --phase B --task math --roles train --mode screen --shard 15 --nshards 16 --batch-items 8 --out \$PROJ_DATA/phaseB/screen/math/math_ext1 --cand-file math_ext1
"
phase summary "test -s \$AE_RESULTS/summary.json" "
  cd \$STUDY_CODE && \$PY -m boi.summarize --dir \$PROJ_DATA/phaseB/screen/math/math_ext1 --shard 15 --out \$AE_RESULTS/summary.json
"
