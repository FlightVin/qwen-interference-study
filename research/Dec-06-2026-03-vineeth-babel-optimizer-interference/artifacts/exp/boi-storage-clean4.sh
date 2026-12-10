#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=00:30:00 part=preempt exclude=babel-m5-32
# HYPOTHESIS: none -- deletes ONLY the partial, never-committed checkpoint folder A-adam-HRsep-s1/ckpt.tmp2483574 (about 43 GB) left
# by the r80 write that hung from 14:29Z 10 Dec (NFS resend loop; storage-check17 shows no meta.json).
# clean4 (16:50Z): same as clean3, but the queue check names the cancelled job 11452835, because clean3 skipped on the
# resubmitted (pending) job of the same name. The new job writes to a different ckpt.tmp<pid>.
# PREPARED at 15:50Z; submitted only after the job is cancelled (16:40Z review decision). Same rule as
# boi-storage-incident-clean (8 Dec): delete only if no meta.json and the owning job is not in the queue. The committed
# ckpt/ (r64) is not touched.
export U=/data/user_data/$USER
export R=$U/research/Dec-06-2026-03-vineeth-babel-optimizer-interference/phaseA/runs
phase clean "test -s \$AE_RESULTS/clean4.txt" '
  set +e; tmp=$AE_RESULTS/.clean4.partial
  {
    echo "== host $(hostname) $(date -u +%FT%TZ)"; df -h $U | tail -1
    p=A-adam-HRsep-s1/ckpt.tmp2483574; d=$R/$p
    if squeue -h -j 11452835 -o "%i" 2>/dev/null | grep -q 11452835; then echo "SKIP owning job 11452835 in queue"
    elif [ ! -e $d ]; then echo "ABSENT $p"
    elif [ -L $d ]; then echo "SKIP symlink"
    elif [ -e $d/meta.json ]; then echo "KEPT (has meta.json) $p"
    else echo "DELETE $p: $(ls $d | tr "\n" " ")"; rm -rf --one-file-system -- $d; [ -e $d ] && echo "  FAILED" || echo "  removed"; fi
    echo "committed ckpt round: $(python3 -c "import json; print(json.load(open(\"$R/A-adam-HRsep-s1/ckpt/meta.json\"))[\"round\"])")"
    sync; sleep 20; df -h $U | tail -1; echo "== end $(date -u +%FT%TZ)"
  } > "$tmp" 2>&1
  mv "$tmp" $AE_RESULTS/clean4.txt
'
