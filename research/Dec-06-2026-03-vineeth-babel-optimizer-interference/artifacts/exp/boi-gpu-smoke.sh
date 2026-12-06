#!/usr/bin/env bash
#EXP gpus=1 cpus=8 time=01:00:00 part=general mem=96G
# HYPOTHESIS: none -- vLLM 0.31 runs on this node's driver; decoding settings are the frozen ones (no model
# generation defaults); the chat template switches thinking; throughput of Qwen3-1.7B at the phase-A cap.
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase smoke "test -s \$AE_RESULTS/smoke.json" "
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv > \$AE_RESULTS/nvidia.txt
  cd \$STUDY_CODE && \$PY -m boi.smoke --out \$AE_RESULTS/smoke.json
"
