#!/usr/bin/env bash
#EXP gpus=1 cpus=10 time=12:00:00 part=preempt mem=96G
# HYPOTHESIS: none -- cappilot pilot on development items (puzzle, 16 draws)
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase pilot "test -f \$PROJ_DATA/phaseD/pilot/cappilot-puzzle/shard000.done" "
  mkdir -p \$PROJ_DATA/phaseD/pilot/cappilot-puzzle && cd \$STUDY_CODE && \$PY -m boi.screen --phase D --task puzzle --roles dev --mode pilot --draws 16 --purpose cappilot --out \$PROJ_DATA/phaseD/pilot/cappilot-puzzle --max-tokens 30720
"
phase summary "test -s \$AE_RESULTS/summary.json" "
  cd \$STUDY_CODE && \$PY -m boi.summarize --dir \$PROJ_DATA/phaseD/pilot/cappilot-puzzle --shard 0 --out \$AE_RESULTS/summary.json --by-level
"
