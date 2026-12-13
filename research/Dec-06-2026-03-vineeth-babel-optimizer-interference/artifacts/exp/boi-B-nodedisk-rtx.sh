#!/usr/bin/env bash
#EXP gpus=1 cpus=2 time=00:20:00 part=preempt mem=8G constraint=RTX_PRO_6000 exclude=babel-m5-32
# HYPOTHESIS: none -- READ-ONLY storage probe for the Phase B checkpoint method (owner A5: no more NFS space).
# Reports node-local filesystems on a RTX_PRO_6000 node (df -hT, lsblk), whether /tmp is shared across jobs (files from other
# jobs/users and their ages => no per-job tmpfs, survives job end) and free space. Writes only a 2 GB test file in /tmp
# (removed at the end) to test write speed. Modifies nothing in the study.
phase probe "test -s \$AE_RESULTS/nodedisk.txt" '
  set +e; tmp=$AE_RESULTS/.nodedisk.partial
  {
    echo "== host $(hostname) $(date -u +%FT%TZ) job $SLURM_JOB_ID"
    nvidia-smi --query-gpu=name --format=csv,noheader | head -1
    echo "== df -hT (non-NFS)"; df -hT -x nfs -x nfs4 -x tmpfs -x devtmpfs -x overlay -x squashfs 2>/dev/null
    echo "== df /tmp"; df -hT /tmp
    echo "== mounts of /tmp /scratch /local /ssd /mnt /data/local"; for m in /tmp /scratch /local /ssd /mnt /data/local /localscratch; do [ -e $m ] && findmnt -T $m -o TARGET,SOURCE,FSTYPE,SIZE,AVAIL | tail -1; done
    echo "== lsblk"; lsblk -o NAME,SIZE,TYPE,MOUNTPOINT,ROTA 2>/dev/null | head -30
    echo "== /tmp entries not owned by me (count; oldest 5 dates; no names)"
    find /tmp -maxdepth 1 -mindepth 1 ! -user $USER 2>/dev/null | wc -l
    find /tmp -maxdepth 1 -mindepth 1 -printf "%TY-%Tm-%Td\n" 2>/dev/null | sort | head -5
    echo "== write test 2 GB to /tmp"; dd if=/dev/zero of=/tmp/boi-probe-$SLURM_JOB_ID bs=16M count=128 oflag=direct 2>&1 | tail -1; rm -f /tmp/boi-probe-$SLURM_JOB_ID
    echo "== end $(date -u +%FT%TZ)"
  } > "$tmp" 2>&1
  mv "$tmp" $AE_RESULTS/nodedisk.txt
'
