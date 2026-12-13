#!/usr/bin/env bash
#EXP gpus=1 cpus=10 time=40:00:00 part=general mem=96G exclude=babel-m5-32
# HYPOTHESIS: none -- phase B puzzle screening wave 1, shard 7/8 (thinking on, cap 30,720; 64 draws, stop at 6th success).
# Levels from DECISIONS 2026-12-07 16:55Z, plus the historical hard puzzles. Batches of 8 items.
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase screen "test -f \$PROJ_DATA/phaseB/screen/puzzle/wave1/shard007.done" "
  mkdir -p \$PROJ_DATA/phaseB/screen/puzzle/wave1 && cd \$STUDY_CODE && \$PY -m boi.screen --phase B --task puzzle --roles train,heldout --mode screen --shard 7 --nshards 8 --batch-items 8 --out \$PROJ_DATA/phaseB/screen/puzzle/wave1 --levels 'caesar_cipher:0,1,2;letter_jumble:1,2,3;word_sorting:3,4;spell_backward:0,1' --wave 1
"
phase summary "test -s \$AE_RESULTS/summary.json" "
  cd \$STUDY_CODE && \$PY -m boi.summarize --dir \$PROJ_DATA/phaseB/screen/puzzle/wave1 --shard 7 --out \$AE_RESULTS/summary.json
"
