#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=00:30:00 exclude=babel-m5-32
# HYPOTHESIS: none -- owner amendment 2 storage step: archive the run dirs of COMPLETED 64-round Phase A runs (DONE.json present) to phaseA/superseded-64r (results, logs and diagnostics kept), delete their final_bf16.safetensors and any ckpt dirs there (final weights no longer kept); report the rolling checkpoint round of every unfinished run; list any other checkpoint/weights files (read-only listing).
export U=/data/user_data/$USER
export P=$U/research/Dec-06-2026-03-vineeth-babel-optimizer-interference
export R=$P/phaseA/runs A=$P/phaseA/superseded-64r
phase archive "test -s \$AE_RESULTS/amend2.txt" '
  out=$AE_RESULTS/amend2.txt
  {
    echo "== host $(hostname) $(date -u +%FT%TZ)"; df -h $U | tail -1
    mkdir -p $A
    for d in $R/*; do
      n=$(basename $d)
      if [ -f $d/DONE.json ]; then
        if [ -e $A/$n ]; then echo "$n: archive target exists, SKIPPED"; continue; fi
        mv $d $A/$n && echo "$n: archived"
        if [ -f $A/$n/final_bf16.safetensors ]; then rm -f $A/$n/final_bf16.safetensors && echo "$n: final_bf16 deleted"; fi
        for c in $A/$n/ckpt $A/$n/ckpt.old $A/$n/ckpt.tmp*; do [ -e $c ] && rm -rf $c && echo "$n: deleted $(basename $c)"; done
        echo "$n: kept $(ls $A/$n | tr "\n" " ")"
      else
        m=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))[\"round\"])" $d/ckpt/meta.json 2>/dev/null || echo none)
        echo "$n: unfinished; ckpt round=$m size=$(du -sh $d/ckpt 2>/dev/null | cut -f1) other=$(ls -d $d/ckpt.* 2>/dev/null | tr "\n" " ")"
      fi
    done
    echo "== other checkpoint/weights files outside runs/ and models/ (listing only)"
    find $P -path $P/models -prune -o \( -name "ckpt" -o -name "ckpt.old" -o -name "ckpt.tmp*" -o -name "*.safetensors" \) -print 2>/dev/null | grep -v "^$R/" | head -50
    echo "== after"; df -h $U | tail -1
  } > "$out" 2>&1; true
'
