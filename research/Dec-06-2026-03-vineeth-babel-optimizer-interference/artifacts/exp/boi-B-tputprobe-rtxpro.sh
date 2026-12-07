#!/usr/bin/env bash
#EXP gpus=1 cpus=10 time=03:00:00 part=preempt mem=96G constraint=RTX_PRO_6000
# HYPOTHESIS: none -- engineering probe: phase B sampling throughput on RTX PRO 6000 (96 GB) vs L40S (cap pilot: ~800
# tok/s, KV 282k tokens). Development math items, shard 0/4 of the cap pilot (16 items x 16 draws, cap 30,720).
# Also measures time-to-start on preempt for this GPU type. Not used scientifically.
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase probe "test -f \$PROJ_DATA/phaseB/probe/rtxpro/shard000.done" "
  mkdir -p \$PROJ_DATA/phaseB/probe/rtxpro && cd \$STUDY_CODE && nvidia-smi --query-gpu=name,memory.total --format=csv > \$AE_RESULTS/gpu.txt && /usr/bin/time -v \$PY -m boi.screen --phase B --task math --roles dev --mode pilot --draws 16 --purpose cappilot --shard 0 --nshards 4 --out \$PROJ_DATA/phaseB/probe/rtxpro 2>&1 | grep -E 'KV cache|concurrency|Elapsed|Maximum resident|screen\]' | tail -20 > \$AE_RESULTS/probe.log
"
phase summary "test -s \$AE_RESULTS/summary.json" "
  cd \$STUDY_CODE && \$PY -m boi.summarize --dir \$PROJ_DATA/phaseB/probe/rtxpro --shard 0 --out \$AE_RESULTS/summary.json
"
