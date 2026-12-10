#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=00:45:00 part=preempt exclude=babel-m5-32
# HYPOTHESIS: none -- (1) ARCHIVES the logs of the second attempt of A-soap-HRsep-s1 (r1-32 including the r32 eval;
# no checkpoint ever committed) to phaseA/archive/A-soap-HRsep-s1-attempt2-r32/ before a fresh restart truncates them
# (run.py truncates rounds/groups/steps/evals to the start round, 0 without a checkpoint); (2) deletes ONLY the partial,
# never-committed checkpoint folder ckpt.tmp* left by the r32 write that failed at 23:24Z 10 Dec (iostream error; job
# cancelled 23:40Z after a CUDA-teardown hang). Same rules as archive3: abort if a same-name job is in the queue unless
# user-held; delete only if no meta.json and not a symlink, and only after every archived file is verified
# byte-identical (cmp). attempt1 (r1-96) in phaseA/archive/A-soap-HRsep-s1-attempt1/ is not touched.
export U=/data/user_data/$USER
export R=$U/research/Dec-06-2026-03-vineeth-babel-optimizer-interference/phaseA/runs
export A=$U/research/Dec-06-2026-03-vineeth-babel-optimizer-interference/phaseA/archive
phase archive "test -s \$AE_RESULTS/archive.txt" '
  set +e; tmp=$AE_RESULTS/.archive.partial; n=A-soap-HRsep-s1; src=$R/$n; dst=$A/$n-attempt2-r32
  {
    echo "== host $(hostname) $(date -u +%FT%TZ)"; df -h $U | tail -1
    echo "run dir:"; ls -la $src
    # The resume job (same name) is submitted only after this archive is verified; a held same-name job is also accepted.
    q=$(squeue -u $USER -h -n ae-boi-${n} -o "%i %T %r"); echo "same-name jobs: ${q:-none}"
    if echo "$q" | grep -v "^$" | grep -qv "PENDING JobHeldUser"; then echo "ABORT same-name job not held"; mv "$tmp" $AE_RESULTS/archive.txt 2>/dev/null; exit 0; fi
    [ -e $dst ] && { echo "ABORT $dst exists"; mv "$tmp" $AE_RESULTS/archive.txt 2>/dev/null; exit 0; }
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
    echo "committed ckpt present: $(test -e $src/ckpt/meta.json && echo YES || echo no)"
    sync; sleep 20; df -h $U | tail -1; echo "== end $(date -u +%FT%TZ)"
  } > "$tmp" 2>&1
  mv "$tmp" $AE_RESULTS/archive.txt
'
