#!/usr/bin/env bash
#EXP gpus=1 cpus=10 time=01:40:00 part=general mem=360G constraint=L40S exclude=babel-m5-32
# HYPOTHESIS: none -- third try. handover2 (360G, 2 h) passed but never stopped: rounds 2-6 took about 5 min, so 6 rounds fit in 36 min and the handover path was not exercised. A 100-min limit with the stop rule (about 71 min needed for 1.5 x the 604 s first round, a 126 GB copy at 0.05 GB/s and the 14-min margin) should stop job 1 after round 4 or 5; job 2 finishes. Engineering test of local-first checkpoints (owner A5), policy 'handover', on the Phase A setup
# (soap HRsep seed 0, thinking off; 6 rounds, checkpoint every 2, no evaluation) in a separate test folder
# ($PROJ_DATA/tests/runs; never phaseA/runs). The 100-min limit forces planned stops: each job should stop before
# its end, save locally, copy to NFS (handover), exit 143 and requeue; the next job resumes at the right round (local if
# same node, else NFS). Pass: rounds 1..6 each logged once, DONE.json, resume sources and ckpt_log consistent,
# no checkpoint left (local or NFS) at the end. Not used scientifically.
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
export TR=$PROJ_DATA/tests/runs
export LR=/scratch/$USER/boi-tests; mkdir -p $LR 2>/dev/null || export LR=/tmp/$USER/boi-tests  # /scratch if writable, else /tmp (same NVMe disk)
phase train "test -f $TR/T-soap-HRsep-handover3/DONE.json" "
  mkdir -p $TR && cd $STUDY_CODE && rc=0; $PY -m boi.run --phase A --rule soap --lr 4e-6 --cond HRsep --seed 0 --run-id T-soap-HRsep-handover3 --runs-dir $TR --rounds 6 --ckpt-every 2 --resident 0 --eval 0 --local-root $LR --nfs-copy handover --stop-margin-min 14 --nfs-gbps 0.05 || rc=\$?
  if [ \$rc -eq 143 ]; then scontrol requeue \$SLURM_JOB_ID; sleep 900; fi
  exit \$rc
"
phase check "test -s $AE_RESULTS/ckpttest.txt" '
  set +e; d=$TR/T-soap-HRsep-handover3; tmp=$AE_RESULTS/.ckpttest.partial
  {
    echo "== host $(hostname) $(date -u +%FT%TZ)"
    echo "== rounds logged"; python3 -c "import json,sys; r=[json.loads(l)[\"round\"] for l in open(sys.argv[1])]; print(r, \"each once:\", sorted(r)==list(range(1,7)))" $d/rounds.jsonl
    echo "== run starts (resume source, resumed_from_round, host)"; for f in $d/run_start_*.json; do python3 -c "import json,sys; j=json.load(open(sys.argv[1])); print(j.get(\"resumed_from_round\"), j.get(\"resume_source\"), j.get(\"host\"))" $f; done
    echo "== ckpt_log"; cut -c1-260 $d/ckpt_log.jsonl
    echo "== ckpt_nodes"; cat $d/ckpt_nodes.jsonl
    echo "== leftovers"; ls -d $d/ckpt* $TR/_nfs_reservations/* 2>/dev/null; ls -d $LR/T-soap-HRsep-handover3 2>/dev/null; echo "(end of leftovers)"
    echo "== DONE"; cat $d/DONE.json
    grep -h "planned stop\|NFS copy\|checkpoint r\|start round" $d/../../../*/out/*ckpttest* 2>/dev/null | tail -20
    echo "== end $(date -u +%FT%TZ)"
  } > "$tmp" 2>&1
  mv "$tmp" $AE_RESULTS/ckpttest.txt
'
