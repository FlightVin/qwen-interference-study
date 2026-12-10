#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=00:30:00 exclude=babel-m5-32
# HYPOTHESIS: none -- READ-ONLY. Same as check15, plus: hidden .nfs* files (NFS silly-renamed, still-open deleted files)
# anywhere under the study data dir, and top-level sizes (stat-based) of non-run folders. Asked at the 14:40Z review:
# free space rose only 32 -> 41 GB after deleting a 118 GB partial checkpoint at 13:48Z.
# This version avoids du (stat per file only) and writes to a temp file, moved into place only when complete.
# Reports per unfinished run: ckpt / ckpt.old / ckpt.tmp* (file sizes, mtimes, saved round), last ckpt_log entries. Modifies nothing in the study.
export U=/data/user_data/$USER
export R=$U/research/Dec-06-2026-03-vineeth-babel-optimizer-interference/phaseA/runs
phase check "test -s \$AE_RESULTS/check16.txt" '
  set +e; tmp=$AE_RESULTS/.check16.partial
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
    S=$U/research/Dec-06-2026-03-vineeth-babel-optimizer-interference
    echo "== .nfs* files (deleted but still open)"; find $S -xdev -name ".nfs*" -printf "%s %TY-%Tm-%Td %TH:%TM %p\n" 2>/dev/null | head -50
    echo "== sizes of top-level folders (GB, stat-based)"
    for t in $S/* $S/phaseA/*; do [ -d $t ] && echo "$(find $t -xdev -type f -printf "%s\n" 2>/dev/null | awk "{s+=\$1} END {printf \"%.1f\", s/1e9}") $t"; done
    echo "== per-run folder sizes (GB)"
    for d in $R/*; do echo "$(find $d -xdev -type f -printf "%s\n" 2>/dev/null | awk "{s+=\$1} END {printf \"%.1f\", s/1e9}") $(basename $d)"; done
    sync; df -h $U | tail -1
    echo "== end $(date -u +%FT%TZ)"
  } > "$tmp" 2>&1
  mv "$tmp" $AE_RESULTS/check16.txt
'
