#!/usr/bin/env bash
#EXP gpus=1 cpus=12 time=04:00:00 part=general mem=180G
# HYPOTHESIS: none -- engineering canary on DEVELOPMENT items: adam, H+R, 2 rounds + checkpoint, then resume to
# round 3; eval path at round 2; dtype/memory/timing audit. Results are never used scientifically.
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
export RD=$PROJ_DATA/canary
phase devsplit "test -s $PROJ_DATA/dev_split/math_train.json" "
  cd $STUDY_CODE && $PY -m boi.dev_split
"
phase part1 "test -f $RD/canary-adam-HR/ckpt/meta.json -o -f $RD/canary-adam-HR/part2.done" "
  cd $STUDY_CODE && $PY -m boi.run --phase A --rule adam --lr 2e-6 --cond HR --seed 900 --run-id canary-adam-HR --runs-dir $RD --split-dir $PROJ_DATA/dev_split --rounds 2 --ckpt-every 2 --eval 1 --eval-rounds 2 2>&1 | tail -60 > $AE_RESULTS/part1.log
"
phase part2 "test -f $RD/canary-adam-HR/part2.done" "
  cd $STUDY_CODE && $PY -m boi.run --phase A --rule adam --lr 2e-6 --cond HR --seed 900 --run-id canary-adam-HR --runs-dir $RD --split-dir $PROJ_DATA/dev_split --rounds 3 --ckpt-every 99 --eval 0 2>&1 | tail -40 > $AE_RESULTS/part2.log
  touch $RD/canary-adam-HR/part2.done
"
phase distill "test -s $AE_RESULTS/rounds.jsonl" "
  cd $STUDY_CODE && $PY -m boi.distill --run $RD/canary-adam-HR --out $AE_RESULTS
"
