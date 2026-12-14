#!/usr/bin/env bash
#EXP gpus=1 cpus=10 time=24:00:00 part=preempt mem=96G exclude=babel-m5-32
# HYPOTHESIS: none -- phase B puzzle screening wave 2, HELD-OUT role only, shard 3/4 (thinking on, cap 30,720; 64 draws, (preempt copy of boi-B-puscr-w2h-03; same command, same output dir; submit only after the general job is cancelled unstarted)
# stop at 6th success). Wave 1 left held-out k=5 at 8/10 (DECISIONS 2026-12-14 ≈11:05Z): expand the pool first, as the rule says.
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase screen "test -f \$PROJ_DATA/phaseB/screen/puzzle/wave2/shard003.done" "
  mkdir -p \$PROJ_DATA/phaseB/screen/puzzle/wave2 && cd \$STUDY_CODE && \$PY -m boi.screen --phase B --task puzzle --roles heldout --mode screen --shard 3 --nshards 4 --batch-items 8 --out \$PROJ_DATA/phaseB/screen/puzzle/wave2 --levels 'caesar_cipher:0,1,2;letter_jumble:1,2,3;word_sorting:3,4;spell_backward:0,1' --wave 2
"
phase summary "test -s \$AE_RESULTS/summary.json" "
  cd \$STUDY_CODE && \$PY -m boi.summarize --dir \$PROJ_DATA/phaseB/screen/puzzle/wave2 --shard 3 --out \$AE_RESULTS/summary.json
"
