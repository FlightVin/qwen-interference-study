#!/usr/bin/env bash
#EXP gpus=1 cpus=10 time=00:40:00 part=general mem=180G constraint=L40S exclude=babel-m5-32
# HYPOTHESIS: none -- GPU proof of the Phase B code-freeze full vLLM sync check (45091fb): on the real Qwen3-1.7B +
# vLLM engine, every trainer tensor must map to a vLLM tensor and be bit-equal after the sync (fused qkv_proj and
# gate_up_proj; tied lm_head may be unmapped). One round of Adam H (Phase A setup), test folder only. Pass:
# run_start record shows compared > 0, equal == compared, mismatch [], unmapped at most lm_head; run DONE. Not used scientifically.
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
export TR=$PROJ_DATA/tests/runs
export LR=/scratch/$USER/boi-tests; mkdir -p $LR 2>/dev/null || export LR=/tmp/$USER/boi-tests
phase train "test -f $TR/T-adam-H-sync/DONE.json" "
  mkdir -p $TR && cd $STUDY_CODE && $PY -m boi.run --phase A --rule adam --lr 2e-6 --cond H --seed 0 --run-id T-adam-H-sync --runs-dir $TR --rounds 1 --ckpt-every 2 --resident 0 --eval 0 --local-root $LR --nfs-copy every
"
phase check "test -s $AE_RESULTS/synccheck.txt" '
  d=$TR/T-adam-H-sync
  python3 -c "import json,glob; f=sorted(glob.glob(\"$d/run_start_*.json\"))[-1]; s=json.load(open(f)).get(\"vllm_full_sync\"); print(json.dumps(s, indent=1))" > $AE_RESULTS/.sync.partial 2>&1
  echo "DONE: $(cat $d/DONE.json 2>/dev/null | tr -d "\n")" >> $AE_RESULTS/.sync.partial
  mv $AE_RESULTS/.sync.partial $AE_RESULTS/synccheck.txt
'
