#!/usr/bin/env bash
#EXP gpus=1 cpus=10 time=01:00:00 part=general mem=180G constraint=L40S exclude=babel-m5-32
# HYPOTHESIS: pilotcanary run A-adam-HR-s100-pilotcanary: adam lr=2e-6 cond=HR seed=100
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase train "test -f \$PROJ_DATA/phaseA/pilots/A-adam-HR-s100-pilotcanary/DONE.json" "
  cd \$STUDY_CODE && rc=0; \$PY -m boi.run --phase A --rule adam --lr 2e-6 --cond HR --seed 100 --run-id A-adam-HR-s100-pilotcanary --runs-dir \$PROJ_DATA/phaseA/pilots --rounds 2 --ckpt-every 99 --resident 0 --eval 0 || rc=\$?
  if [ \$rc -eq 143 ]; then scontrol requeue \$SLURM_JOB_ID; sleep 900; fi
  exit \$rc
"
phase distill "test -s \$AE_RESULTS/rounds.jsonl" "
  cd \$STUDY_CODE && \$PY -m boi.distill --run \$PROJ_DATA/phaseA/pilots/A-adam-HR-s100-pilotcanary --out \$AE_RESULTS
"
