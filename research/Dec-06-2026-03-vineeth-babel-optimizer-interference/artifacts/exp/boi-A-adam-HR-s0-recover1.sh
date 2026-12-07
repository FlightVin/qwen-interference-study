#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=00:30:00
# HYPOTHESIS: none -- recovery before the one recorded retry of boi-A-adam-HR-s0 (r32 checkpoint write failed with an NFS iostream error at 227 GB free; r16 checkpoint intact). Copies the attempt-1 logs (rounds 1-32) aside, since a resume truncates them to r16, and removes the failed partial checkpoint ckpt.tmp* of this run only.
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
export D=$PROJ_DATA/phaseA/runs/A-adam-HR-s0
phase recover "test -s \$AE_RESULTS/recover.txt" '
  set -e
  test -f $D/ckpt/meta.json
  mkdir -p $D/attempt1
  cp -p $D/*.jsonl* $D/run_start_*.json $D/attempt1/ 2>/dev/null || true
  {
    echo "== $(date -u +%FT%TZ) $(hostname)"; cat $D/ckpt/meta.json | head -c 300; echo
    ls -la $D $D/attempt1
    du -sh $D/ckpt.tmp* 2>/dev/null
    for t in $D/ckpt.tmp*; do case "$t" in $D/ckpt.tmp[0-9]*) rm -rf "$t"; echo "removed $t";; esac; done
    ls -la $D; df -h /data/user_data/$USER | tail -1
  } > $AE_RESULTS/recover.txt 2>&1
'
