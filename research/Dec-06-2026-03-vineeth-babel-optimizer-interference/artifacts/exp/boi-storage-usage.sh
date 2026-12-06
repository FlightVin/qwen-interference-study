#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=01:00:00
# HYPOTHESIS: none -- READ-ONLY size breakdown of /data/user_data/$USER (owner asked what fills the 500 GB quota).
# Lists sizes only; deletes and modifies nothing.
export U=/data/user_data/$USER
export S=$U/research/Dec-06-2026-03-vineeth-babel-optimizer-interference
phase usage "test -s \$AE_RESULTS/usage.txt" '
  out=$AE_RESULTS/usage.txt
  {
    echo "== host $(hostname) $(date -u +%FT%TZ)"; df -h $U | tail -1
    echo "== top level of $U"; du -sh $U/* $U/.[!.]* 2>/dev/null | sort -h
    echo "== depth 2 (entries >= 1 GB)"; du -h -d 2 -t 1G $U 2>/dev/null | sort -h | tail -60
    echo "== this study"; du -sh $S/* 2>/dev/null | sort -h
    echo "== this study depth 3 (>= 500 MB)"; du -h -d 3 -t 500M $S 2>/dev/null | sort -h | tail -40
    echo "== HF cache"; du -sh $S/cache/hf/hub/* 2>/dev/null | sort -h
    echo "== largest files (top 30)"; find $U -type f -size +1G -printf "%s %TY-%Tm-%Td %p\n" 2>/dev/null | sort -rn | head -30 | awk "{printf \"%.1f GB %s %s\n\", \$1/1e9, \$2, \$3}"
  } > "$out" 2>&1
'
