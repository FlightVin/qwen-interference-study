#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=00:30:00
# HYPOTHESIS: none -- READ-ONLY check that every completed Phase A run kept its final bf16 weights (final_bf16.safetensors: size, tensor count, header readable) and current free space. Modifies nothing.
export U=/data/user_data/$USER
export R=$U/research/Dec-06-2026-03-vineeth-babel-optimizer-interference/phaseA/runs
phase check "test -s \$AE_RESULTS/check.txt" '
  out=$AE_RESULTS/check.txt
  {
    echo "== host $(hostname) $(date -u +%FT%TZ)"; df -h $U | tail -1
    for d in $R/*; do
      n=$(basename $d); done_=$(test -f $d/DONE.json && echo DONE || echo running)
      f=$d/final_bf16.safetensors
      if [ -f $f ]; then
        info=$(python3 -c "import json,struct,sys; b=open(sys.argv[1],\"rb\"); n=struct.unpack(\"<Q\",b.read(8))[0]; h=json.loads(b.read(n)); h.pop(\"__metadata__\",None); print(len(h), \"tensors\", sorted({v[\"dtype\"] for v in h.values()}))" $f 2>&1)
        echo "$n $done_ final=$(du -h $f | cut -f1) $(date -u -r $f +%FT%TZ) $info"
      else
        echo "$n $done_ final=MISSING ckpt=$(du -sh $d/ckpt 2>/dev/null | cut -f1)"
      fi
    done
  } > "$out" 2>&1; true
'
