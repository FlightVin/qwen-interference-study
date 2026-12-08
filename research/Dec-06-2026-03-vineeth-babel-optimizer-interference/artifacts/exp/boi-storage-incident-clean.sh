#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=01:00:00 part=preempt exclude=babel-m5-32
# HYPOTHESIS: none -- deletes ONLY the seven partial, never-committed checkpoint folders left by writes that failed in
# the 8 Dec Babel NFS incident (listed by boi-storage-check9). Obsolete study checkpoints under owner amendment 2.
# Each folder is deleted only if it has no meta.json (i.e. was never committed). Committed ckpt/ folders are untouched.
# The owning jobs are FAILED/CANCELLED/held, so no live process writes to them. Free space is logged before and after.
export U=/data/user_data/$USER
export R=$U/research/Dec-06-2026-03-vineeth-babel-optimizer-interference/phaseA/runs
phase clean "test -s \$AE_RESULTS/clean.txt" '
  set +e; tmp=$AE_RESULTS/.clean.partial
  {
    echo "== host $(hostname) $(date -u +%FT%TZ)"; df -h $U | tail -1
    for p in A-adam-HR-s0/ckpt.tmp2680318 A-adam-HRsep-s0/ckpt.tmp2185870 A-adam-HRsep-s1/ckpt.tmp1897306 \
             A-adam-HRsep-s1/ckpt A-muon-HR-s1/ckpt.tmp409085 A-soap-HR-s1/ckpt.tmp1971835 A-soap-H-s1/ckpt.tmp3853919; do
      d=$R/$p
      if [ ! -e $d ]; then echo "ABSENT $p"; continue; fi
      if [ -e $d/meta.json ]; then echo "KEPT (has meta.json) $p"; continue; fi
      echo "DELETE $p: $(ls $d | tr "\n" " ")"
      rm -rf $d; [ -e $d ] && echo "  FAILED to remove $p" || echo "  removed"
    done
    df -h $U | tail -1; echo "== end $(date -u +%FT%TZ)"
  } > "$tmp" 2>&1
  mv "$tmp" $AE_RESULTS/clean.txt
'
