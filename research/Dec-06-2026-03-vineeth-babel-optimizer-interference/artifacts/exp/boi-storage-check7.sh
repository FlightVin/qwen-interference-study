#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=00:30:00 exclude=babel-m5-32
# HYPOTHESIS: none -- READ-ONLY check after the r80 checkpoint I/O failure of adam-HR-s0 (08 Dec 09:03Z): free space,
# per-run checkpoint folders (ckpt, ckpt.old, ckpt.tmp*), their sizes and saved round, and the last ckpt_log entries. Modifies nothing.
export U=/data/user_data/$USER
export R=$U/research/Dec-06-2026-03-vineeth-babel-optimizer-interference/phaseA/runs
phase check "test -s \$AE_RESULTS/check.txt" '
  out=$AE_RESULTS/check.txt
  {
    echo "== host $(hostname) $(date -u +%FT%TZ)"; df -h $U | tail -1; df -i $U | tail -1
    du -sh $U/research/Dec-06-2026-03-vineeth-babel-optimizer-interference/* 2>/dev/null
    for d in $R/*; do
      n=$(basename $d); test -f $d/DONE.json && { echo "$n DONE"; continue; }
      echo "== $n"
      for c in $d/ckpt $d/ckpt.old $d/ckpt.tmp*; do
        [ -e $c ] || continue
        echo "  $(basename $c) $(du -sh $c | cut -f1) $(date -u -r $c +%FT%TZ) files=$(ls $c | wc -l) round=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get(\"round\"))" $c/meta.json 2>/dev/null)"
      done
      tail -2 $d/ckpt_log.jsonl 2>/dev/null | cut -c1-200
      tail -1 $d/rounds.jsonl 2>/dev/null | cut -c1-80
    done
  } > "$out" 2>&1; true
'
