#!/usr/bin/env bash
#EXP gpus=1 cpus=8 time=01:00:00 part=general mem=64G constraint=L40S exclude=babel-m5-32
# HYPOTHESIS: measurement check: is the ~4e-4 per-token k3 KL in the LR pilots a bf16-autocast floor? predicts flat bf16 k3 at small steps vs ~s^2 in fp32
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase main "test -s \$AE_RESULTS/kl_floor.json" "
  cd \$STUDY_CODE && \$PY -m boi.kl_floor --phase A --results \$AE_RESULTS
"
