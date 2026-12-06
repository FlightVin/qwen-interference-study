#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=00:30:00
# HYPOTHESIS: none -- READ-ONLY. Why rm got "Permission denied" under /data/user_data/$USER/pdc-study/ars/runs
# (owners, modes, immutable flags of the remaining tree); what remains of pdc-study; free space.
phase inspect "test -s \$AE_RESULTS/inspect.txt" '
  P=/data/user_data/$USER/pdc-study
  {
    echo "== $(hostname) $(date -u +%FT%TZ)"; df -h /data/user_data/$USER | tail -1
    echo "== remaining"; du -sh $P 2>/dev/null; find $P -maxdepth 3 2>/dev/null | head -40
    echo "== owners/modes of directories"; find $P -type d -printf "%u %g %m\n" 2>/dev/null | sort | uniq -c
    echo "== owners/modes of files"; find $P -type f -printf "%u %g %m\n" 2>/dev/null | sort | uniq -c
    echo "== sample"; ls -ld $P $P/ars $P/ars/runs $P/ars/runs/* 2>&1 | head -20
    echo "== lsattr"; lsattr -d $P/ars/runs $P/ars/runs/* 2>&1 | head -10
    echo "== nfs acl"; nfs4_getfacl $P/ars/runs 2>&1 | head; getfacl $P/ars/runs 2>&1 | head
    echo "== envs"; ls -la /data/user_data/$USER/envs
  } > $AE_RESULTS/inspect.txt 2>&1
'
