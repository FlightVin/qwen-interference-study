#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=00:30:00
# HYPOTHESIS: none -- READ-ONLY storage forecast during Phase A primaries: free space, quota, checkpoint size per run dir (incl. completed runs). Modifies nothing.
export U=/data/user_data/$USER
export R=$U/research/Dec-06-2026-03-vineeth-babel-optimizer-interference/phaseA/runs
phase check "test -s \$AE_RESULTS/check.txt" '
  out=$AE_RESULTS/check.txt
  {
    echo "== host $(hostname) $(date -u +%FT%TZ)"; df -h $U | tail -1; df -i $U | tail -1
    echo "== quota"; (quota -s 2>&1 || true) | tail -5
    echo "== runs dir"; ls -la $R 2>&1 | head -40
    for d in $R/*; do echo "== $d"; ls -la --time-style=+%FT%T $d 2>&1 | grep -E "ckpt|DONE|final" ; du -sh $d/ckpt* 2>/dev/null; tail -3 $d/ckpt_log.jsonl 2>/dev/null; done
    echo "== totals"; du -sh $R 2>/dev/null; du -sh $U/research/Dec-06-2026-03-vineeth-babel-optimizer-interference/phaseA/pilots 2>/dev/null; true
  } > "$out" 2>&1; true
'
