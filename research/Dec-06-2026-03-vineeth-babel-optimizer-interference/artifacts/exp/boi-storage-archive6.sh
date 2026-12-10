#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=00:45:00 part=preempt exclude=babel-m5-32
# HYPOTHESIS: none -- (1) ARCHIVES the logs of A-adam-HRsep-s1 (r1-80 including the r80 eval; committed checkpoint r64)
# to phaseA/archive/A-adam-HRsep-s1-attempt-r80/ before a resume from r64 truncates them (run.py truncates
# rounds/groups/steps/evals to the checkpoint round); (2) deletes ONLY the partial, never-committed checkpoint folder
# ckpt.tmp* left by the r80 write that failed at 23:15Z 10 Dec (iostream error, concurrent with the soap-HRsep-s1 r32 write). Same rules as archive2: abort if a
# same-name job is in the queue (the resume is submitted only after this archive is checked); delete only if no
# meta.json and not a symlink, and only after every archived file is verified byte-identical (cmp). The committed
# ckpt/ (r64) is not touched. Unlike archive2, ckpt_log.jsonl is archived too (only ckpt, ckpt.old, ckpt.tmp* skipped).
export U=/data/user_data/$USER
export R=$U/research/Dec-06-2026-03-vineeth-babel-optimizer-interference/phaseA/runs
export A=$U/research/Dec-06-2026-03-vineeth-babel-optimizer-interference/phaseA/archive
phase archive "test -s \$AE_RESULTS/archive.txt" '
  set +e; tmp=$AE_RESULTS/.archive.partial; n=A-adam-HRsep-s1; src=$R/$n; dst=$A/$n-attempt-r80
  {
    echo "== host $(hostname) $(date -u +%FT%TZ)"; df -h $U | tail -1
    echo "run dir:"; ls -la $src
    # The resume job (same name) is submitted only after this archive is verified; a held same-name job is also accepted.
    q=$(squeue -u $USER -h -n ae-boi-${n} -o "%i %T %r"); echo "same-name jobs: ${q:-none}"
    if echo "$q" | grep -v "^$" | grep -qv "PENDING JobHeldUser"; then echo "ABORT same-name job not held"; mv "$tmp" $AE_RESULTS/archive.txt 2>/dev/null; exit 0; fi
    mkdir -p $dst; ok=1
    for f in $(cd $src && ls -A | grep -vE "^ckpt(\.old|\.tmp.*)?$"); do
      if [ -f $src/$f ]; then cp -p $src/$f $dst/$f && cmp -s $src/$f $dst/$f && echo "ARCHIVED $f $(stat -c %s $dst/$f)" || { echo "ARCHIVE FAILED $f"; ok=0; }
      else echo "NOT A FILE (left in place) $f"; fi
    done
    for f in rounds.jsonl evals.jsonl; do [ -s $dst/$f ] || [ -s $dst/$f.gz ] || { echo "MISSING $f in archive"; ok=0; }; done
    [ -s $dst/rounds.jsonl ] && echo "archived last round: $(tail -1 $dst/rounds.jsonl | python3 -c "import json,sys; print(json.load(sys.stdin)[\"round\"])")"
    if [ $ok = 1 ]; then
      for d in $src/ckpt.tmp*; do
        [ -e "$d" ] || { echo "no ckpt.tmp* present"; continue; }
        p=${d#$R/}
        if [ -L $d ]; then echo "SKIP symlink $p"
        elif [ -e $d/meta.json ]; then echo "KEPT (has meta.json) $p"
        else echo "DELETE $p: $(du -sh $d | cut -f1) $(ls $d | tr "\n" " ")"; rm -rf --one-file-system -- $d; [ -e $d ] && echo "  FAILED" || echo "  removed"; fi
      done
    else echo "ARCHIVE NOT VERIFIED: nothing deleted"; fi
    echo "committed ckpt round: $(python3 -c "import json; print(json.load(open(\"$src/ckpt/meta.json\"))[\"round\"])")"
    sync; sleep 20; df -h $U | tail -1; echo "== end $(date -u +%FT%TZ)"
  } > "$tmp" 2>&1
  mv "$tmp" $AE_RESULTS/archive.txt
'
