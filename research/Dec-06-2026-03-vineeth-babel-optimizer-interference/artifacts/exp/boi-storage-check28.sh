#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=00:30:00 exclude=babel-m5-32
# HYPOTHESIS: none -- READ-ONLY. Free space on the 500 GB study volume before Phase B (owner A5: no more space), and
# what uses it: per top-level folder of the study tree (du with a 10-min cap), plus any leftover ckpt* in Phase A runs.
# Writes to a temp file, moved into place only when complete. Modifies nothing in the study.
export U=/data/user_data/$USER
export S=$U/research/Dec-06-2026-03-vineeth-babel-optimizer-interference
phase check "test -s \$AE_RESULTS/check28.txt" '
  set +e; tmp=$AE_RESULTS/.check28.partial
  {
    echo "== host $(hostname) $(date -u +%FT%TZ)"; df -h $U | tail -1
    echo "== top level of $U"; timeout 300 du -sh $U/* 2>/dev/null | sort -h | tail -15
    echo "== study tree"; timeout 300 du -sh $S/* $S/*/* 2>/dev/null | sort -h | tail -25
    echo "== leftover checkpoints"; ls -d $S/phase*/runs/*/ckpt* 2>/dev/null
    echo "== end $(date -u +%FT%TZ)"
  } > "$tmp" 2>&1
  mv "$tmp" $AE_RESULTS/check28.txt
'
