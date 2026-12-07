#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=00:30:00
# HYPOTHESIS: none -- housekeeping: remove the checkpoint directories left by this study's own HRsep GPU canaries
# (runs stopped by --max-steps keep their checkpoint). Exactly $PROJ_DATA/canary/canary-sep-{sgd,adam,muon,soap}/ckpt
# (+ ckpt.old/ckpt.tmp*); logs (*.jsonl, run_start*, probe0.pt) are kept. Lists sizes before and after.
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase clean "test -s \$AE_RESULTS/clean.txt" '
  out=$AE_RESULTS/clean.txt
  {
    echo "== $(date -u +%FT%TZ)"; df -h /data/user_data/$USER | tail -1
    echo "== before"; du -sh $PROJ_DATA/canary/* 2>/dev/null; du -sh $PROJ_DATA/phaseA/pilots $PROJ_DATA/phaseA/runs $PROJ_DATA/phaseB $PROJ_DATA/phaseD 2>/dev/null
    for r in sgd adam muon soap; do
      d=$PROJ_DATA/canary/canary-sep-$r
      [ -d "$d" ] || { echo "absent $d"; continue; }
      for c in "$d"/ckpt "$d"/ckpt.old "$d"/ckpt.tmp*; do
        [ -e "$c" ] || continue
        [ -L "$c" ] && { echo "SKIP symlink $c"; continue; }
        echo "remove $c ($(du -sh "$c" | cut -f1))"; rm -rf --one-file-system -- "$c"
      done
    done
    sync; echo "== after"; du -sh $PROJ_DATA/canary/* 2>/dev/null; df -h /data/user_data/$USER | tail -1
  } > "$out" 2>&1; true
'
