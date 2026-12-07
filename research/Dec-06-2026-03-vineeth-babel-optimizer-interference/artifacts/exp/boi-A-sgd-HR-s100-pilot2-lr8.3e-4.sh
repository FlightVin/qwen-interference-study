#!/usr/bin/env bash
#EXP gpus=1 cpus=10 time=10:00:00 part=general mem=180G constraint=L40S exclude=babel-m5-32
# HYPOTHESIS: pilot2-lr8.3e-4 (grid extension, factor 3 below 2.5e-3) run A-sgd-HR-s100-pilot2-lr8.3e-4: sgd lr=8.3e-4 cond=HR seed=100
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase train "test -f \$PROJ_DATA/phaseA/pilots/A-sgd-HR-s100-pilot2-lr8.3e-4/DONE.json" "
  cd \$STUDY_CODE && rc=0; \$PY -m boi.run --phase A --rule sgd --lr 8.3e-4 --cond HR --seed 100 --run-id A-sgd-HR-s100-pilot2-lr8.3e-4 --runs-dir \$PROJ_DATA/phaseA/pilots --rounds 16 --ckpt-every 99 --resident 0 --eval 0 || rc=\$?
  if [ \$rc -eq 143 ]; then scontrol requeue \$SLURM_JOB_ID; sleep 900; fi
  exit \$rc
"
phase distill "test -s \$AE_RESULTS/rounds.jsonl" "
  cd \$STUDY_CODE && \$PY -m boi.distill --run \$PROJ_DATA/phaseA/pilots/A-sgd-HR-s100-pilot2-lr8.3e-4 --out \$AE_RESULTS
"
