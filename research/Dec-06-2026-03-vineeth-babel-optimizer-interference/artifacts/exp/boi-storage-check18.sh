#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=00:30:00 exclude=babel-m5-32
# HYPOTHESIS: none -- READ-ONLY. Same as check15. Asked at the 16:40Z review: muon-HRsep-s1 r16 write running > 30 min (GPU idle) -- are its ckpt.tmp files still growing? Also shows the cancelled adam-HRsep-s1 tmp.
# This version avoids du (stat per file only) and writes to a temp file, moved into place only when complete.
# Reports per unfinished run: ckpt / ckpt.old / ckpt.tmp* (file sizes, mtimes, saved round), last ckpt_log entries. Modifies nothing in the study.
export U=/data/user_data/$USER
export R=$U/research/Dec-06-2026-03-vineeth-babel-optimizer-interference/phaseA/runs
phase check "test -s \$AE_RESULTS/check18.txt" '
  set +e; tmp=$AE_RESULTS/.check18.partial
  {
    echo "== host $(hostname) $(date -u +%FT%TZ)"; df -h $U | tail -1
    for d in $R/*; do
      n=$(basename $d); test -f $d/DONE.json && { echo "$n DONE"; continue; }
      echo "== $n"
      for c in $d/ckpt $d/ckpt.old $d/ckpt.tmp*; do
        [ -e $c ] || continue
        echo "  $(basename $c): round=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get(\"round\"))" $c/meta.json 2>/dev/null || echo NONE)"
        stat -c "    %n %s %y" $c/* 2>&1 | sed "s#$d/##"
      done
      tail -2 $d/ckpt_log.jsonl 2>/dev/null | cut -c1-200
      tail -1 $d/rounds.jsonl 2>/dev/null | cut -c1-60
    done
    for d in $R/*; do for c in $d/ckpt.tmp* $d/ckpt.old; do [ -e $c ] && echo "ORPHAN $c"; done; done
    sleep 60; echo "== 60 s later: muon-HRsep-s1 tmp files"; stat -c "    %n %s %y" $R/A-muon-HRsep-s1/ckpt.tmp*/* 2>&1 | sed "s#$R/##"
    df -h $U | tail -1
    echo "== end $(date -u +%FT%TZ)"
  } > "$tmp" 2>&1
  mv "$tmp" $AE_RESULTS/check18.txt
'
