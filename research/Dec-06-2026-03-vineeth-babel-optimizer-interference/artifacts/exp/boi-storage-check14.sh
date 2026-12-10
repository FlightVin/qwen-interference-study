#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=00:30:00 exclude=babel-m5-32
# HYPOTHESIS: none -- READ-ONLY. adam-HR-s0 failed at 00:17Z 10 Dec during its r80 checkpoint write ("basic_ios::clear:
# iostream error", plus "invalid path .../certifi/cacert.pem" in another thread). Reads: df, the adam-HR-s0 run folder
# (ckpt / ckpt.tmp* / ckpt.old with sizes and meta round), whether the venv cacert.pem exists, and all ckpt.tmp* orphans.
export U=/data/user_data/$USER
export S=$U/research/Dec-06-2026-03-vineeth-babel-optimizer-interference
export R=$S/phaseA/runs
phase check "test -s \$AE_RESULTS/check14.txt" '
  set +e; tmp=$AE_RESULTS/.check14.partial
  {
    echo "== host $(hostname) $(date -u +%FT%TZ)"; df -h $U | tail -1; df -i $U | tail -1
    echo "== cacert"; ls -la $S/venv/lib/python3.12/site-packages/certifi/ 2>&1
    d=$R/A-adam-HR-s0; echo "== $d"; ls -la $d
    for c in $d/ckpt $d/ckpt.old $d/ckpt.tmp*; do [ -e $c ] || continue; echo "-- $(basename $c) meta_round=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get(\"round\"))" $c/meta.json 2>/dev/null || echo NONE)"; stat -c "   %n %s %y" $c/*; done
    tail -3 $d/ckpt_log.jsonl | cut -c1-200; tail -1 $d/rounds.jsonl | cut -c1-80; tail -1 $d/evals.jsonl 2>/dev/null | cut -c1-80
    echo "== all orphans"; for x in $R/*/ckpt.tmp* $R/*/ckpt.old; do [ -e $x ] && echo "$x $(du -sh $x | cut -f1) meta=$(test -f $x/meta.json && echo yes || echo no)"; done
    echo "== end $(date -u +%FT%TZ)"
  } > "$tmp" 2>&1
  mv "$tmp" $AE_RESULTS/check14.txt
'
