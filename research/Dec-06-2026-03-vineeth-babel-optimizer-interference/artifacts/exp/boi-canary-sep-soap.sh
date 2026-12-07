#!/usr/bin/env bash
#EXP gpus=1 cpus=12 time=03:00:00 part=general mem=320G constraint=L40S exclude=babel-m5-32
# HYPOTHESIS: none -- engineering canary (owner amendment 1; training items, seed 900, no held-out evaluation, like the training-only pilots): soap lr=4e-6, cond HRsep (separate
# states, independent clipping, counterfactual shadows), 2 rounds (8 steps) + checkpoint incl. optR/cf, then resume to
# round 3; memory (GPU and host) and time per step. Results are never used scientifically (the probe needs baseline texts, which exist for training items only).
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
export RD=$PROJ_DATA/canary
phase part1 "test -f $RD/canary-sep-soap/ckpt/meta.json -o -f $RD/canary-sep-soap/part2.done" "
  cd $STUDY_CODE && $PY -m boi.run --phase A --rule soap --lr 4e-6 --cond HRsep --seed 900 --run-id canary-sep-soap --runs-dir $RD --rounds 3 --max-steps 8 --ckpt-every 2 --eval 0 2>&1 | tail -60 > $AE_RESULTS/part1.log
  ls -la $RD/canary-sep-soap/ckpt >> $AE_RESULTS/part1.log; du -sh $RD/canary-sep-soap/ckpt/* >> $AE_RESULTS/part1.log
"
phase part2 "test -f $RD/canary-sep-soap/part2.done" "
  cd $STUDY_CODE && $PY -m boi.run --phase A --rule soap --lr 4e-6 --cond HRsep --seed 900 --run-id canary-sep-soap --runs-dir $RD --rounds 3 --max-steps 4 --ckpt-every 99 --eval 0 2>&1 | tail -40 > $AE_RESULTS/part2.log
  touch $RD/canary-sep-soap/part2.done
"
phase distill "test -s $AE_RESULTS/rounds.jsonl" "
  cd $STUDY_CODE && $PY -m boi.distill --run $RD/canary-sep-soap --out $AE_RESULTS
"
