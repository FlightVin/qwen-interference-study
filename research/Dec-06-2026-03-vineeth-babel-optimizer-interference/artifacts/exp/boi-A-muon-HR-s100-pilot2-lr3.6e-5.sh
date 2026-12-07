#!/usr/bin/env bash
#EXP gpus=1 cpus=10 time=10:00:00 part=general mem=180G constraint=L40S exclude=babel-m5-32
# HYPOTHESIS: pilot2-lr3.6e-5 (grid extension, factor 3 above 1.2e-5; bracket check) run A-muon-HR-s100-pilot2-lr3.6e-5: muon lr=3.6e-5 cond=HR seed=100
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase train "test -f \$PROJ_DATA/phaseA/pilots/A-muon-HR-s100-pilot2-lr3.6e-5/DONE.json" "
  cd \$STUDY_CODE && rc=0; \$PY -m boi.run --phase A --rule muon --lr 3.6e-5 --cond HR --seed 100 --run-id A-muon-HR-s100-pilot2-lr3.6e-5 --runs-dir \$PROJ_DATA/phaseA/pilots --rounds 16 --ckpt-every 99 --resident 0 --eval 0 || rc=\$?
  if [ \$rc -eq 143 ]; then scontrol requeue \$SLURM_JOB_ID; sleep 900; fi
  exit \$rc
"
phase distill "test -s \$AE_RESULTS/rounds.jsonl" "
  cd \$STUDY_CODE && \$PY -m boi.distill --run \$PROJ_DATA/phaseA/pilots/A-muon-HR-s100-pilot2-lr3.6e-5 --out \$AE_RESULTS
"
