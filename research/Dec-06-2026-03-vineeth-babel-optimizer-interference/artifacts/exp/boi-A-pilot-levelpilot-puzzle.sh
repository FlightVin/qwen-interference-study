#!/usr/bin/env bash
#EXP gpus=1 cpus=10 time=03:00:00 part=general mem=96G
# HYPOTHESIS: none -- levelpilot pilot on development items (puzzle, 16 draws)
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase pilot "test -f \$PROJ_DATA/phaseA/pilot/levelpilot-puzzle/shard000.done" "
  mkdir -p \$PROJ_DATA/phaseA/pilot/levelpilot-puzzle && cd \$STUDY_CODE && \$PY -m boi.screen --phase A --task puzzle --roles dev --mode pilot --draws 16 --purpose levelpilot --out \$PROJ_DATA/phaseA/pilot/levelpilot-puzzle
"
phase summary "test -s \$AE_RESULTS/summary.json" "
  cd \$STUDY_CODE && \$PY -m boi.summarize --dir \$PROJ_DATA/phaseA/pilot/levelpilot-puzzle --shard 0 --out \$AE_RESULTS/summary.json --by-level
"
