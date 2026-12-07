#!/usr/bin/env bash
#EXP gpus=1 cpus=10 time=12:00:00 part=preempt mem=96G exclude=babel-m5-32
# HYPOTHESIS: none -- resume of the D math cap pilot (dev items, 16 draws, cap 30720) in batches of 8 after the first attempt timed out
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase pilot "test -f \$PROJ_DATA/phaseD/pilot/cappilot-math/shard000.done" "
  mkdir -p \$PROJ_DATA/phaseD/pilot/cappilot-math && cd \$STUDY_CODE && \$PY -m boi.screen --phase D --task math --roles dev --mode pilot --draws 16 --purpose cappilot --out \$PROJ_DATA/phaseD/pilot/cappilot-math --max-tokens 30720 --batch-items 8
"
phase summary "test -s \$AE_RESULTS/summary.json" "
  cd \$STUDY_CODE && \$PY -m boi.summarize --dir \$PROJ_DATA/phaseD/pilot/cappilot-math --shard 0 --out \$AE_RESULTS/summary.json --by-level
"
