#!/usr/bin/env bash
#EXP gpus=1 cpus=10 time=10:00:00 part=general mem=96G exclude=babel-m5-32
# HYPOTHESIS: none -- phase A puzzle screening shard 1/4 (64 draws, stop at 6th success)
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase screen "test -f \$PROJ_DATA/phaseA/screen/puzzle/wave1/shard001.done" "
  mkdir -p \$PROJ_DATA/phaseA/screen/puzzle/wave1 && cd \$STUDY_CODE && \$PY -m boi.screen --phase A --task puzzle --roles train,heldout --mode screen --shard 1 --nshards 4 --out \$PROJ_DATA/phaseA/screen/puzzle/wave1 --levels 'word_sorting:0,1,2;letter_jumble:0,1,2;spell_backward:0,1;caesar_cipher:0' --wave 1
"
phase summary "test -s \$AE_RESULTS/summary.json" "
  cd \$STUDY_CODE && \$PY -m boi.summarize --dir \$PROJ_DATA/phaseA/screen/puzzle/wave1 --shard 1 --out \$AE_RESULTS/summary.json
"
