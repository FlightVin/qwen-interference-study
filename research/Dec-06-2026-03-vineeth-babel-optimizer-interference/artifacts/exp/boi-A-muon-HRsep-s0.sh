#!/usr/bin/env bash
#EXP gpus=1 cpus=10 time=46:00:00 part=general mem=180G constraint=L40S exclude=babel-m5-32
# HYPOTHESIS: primary run A-muon-HRsep-s0: muon lr=1.2e-5 cond=HRsep seed=0
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase train "test -f \$PROJ_DATA/phaseA/runs/A-muon-HRsep-s0/DONE.json" "
  cd \$STUDY_CODE && rc=0; \$PY -m boi.run --phase A --rule muon --lr 1.2e-5 --cond HRsep --seed 0 --run-id A-muon-HRsep-s0 --runs-dir \$PROJ_DATA/phaseA/runs --rounds 128 --ckpt-every 16 --resident 0 --eval 1 || rc=\$?
  if [ \$rc -eq 143 ]; then scontrol requeue \$SLURM_JOB_ID; sleep 900; fi
  exit \$rc
"
phase distill "test -s \$AE_RESULTS/rounds.jsonl" "
  cd \$STUDY_CODE && \$PY -m boi.distill --run \$PROJ_DATA/phaseA/runs/A-muon-HRsep-s0 --out \$AE_RESULTS
"
