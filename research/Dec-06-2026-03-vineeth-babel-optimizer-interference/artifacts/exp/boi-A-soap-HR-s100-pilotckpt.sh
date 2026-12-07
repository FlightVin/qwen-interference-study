#!/usr/bin/env bash
#EXP gpus=1 cpus=10 time=02:00:00 part=general mem=180G constraint=L40S exclude=babel-m5-32
# HYPOTHESIS: none -- engineering canary: checkpoint storage guard on GPU (2 rounds, checkpoint every round; SOAP = largest state; ckpt_log.jsonl records the size)
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase train "test -f \$PROJ_DATA/phaseA/pilots/A-soap-HR-s100-pilotckpt/DONE.json" "
  cd \$STUDY_CODE && rc=0; \$PY -m boi.run --phase A --rule soap --lr 2e-6 --cond HR --seed 100 --run-id A-soap-HR-s100-pilotckpt --runs-dir \$PROJ_DATA/phaseA/pilots --rounds 2 --ckpt-every 1 --resident 0 --eval 0 || rc=\$?
  if [ \$rc -eq 143 ]; then scontrol requeue \$SLURM_JOB_ID; sleep 900; fi
  exit \$rc
"
phase distill "test -s \$AE_RESULTS/rounds.jsonl" "
  cd \$STUDY_CODE && \$PY -m boi.distill --run \$PROJ_DATA/phaseA/pilots/A-soap-HR-s100-pilotckpt --out \$AE_RESULTS
"
