#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=02:00:00
# HYPOTHESIS: none -- owner-authorised deletion (2026-12-06, chat): /data/user_data/$USER/pdc-study in full and
# /data/user_data/$USER/envs/{ogpo-cu12,discrete-critics,wllms}. Exactly these four paths; no globs. Each path must
# be a real directory (not a symlink) whose resolved path equals the expected path and is owned by $USER, else it is
# skipped. Runs once (predicate on the result file); never re-run automatically.
phase delete "test -s \$AE_RESULTS/delete.txt" '
  U=/data/user_data/$USER
  out=$AE_RESULTS/delete.txt
  {
    echo "== host $(hostname) $(date -u +%FT%TZ) user $USER"; df -h $U | tail -1
    for p in "$U/pdc-study" "$U/envs/ogpo-cu12" "$U/envs/discrete-critics" "$U/envs/wllms"; do
      echo "== $p"
      if [ -L "$p" ]; then echo "SKIP symlink -> $(readlink "$p")"; continue; fi
      if [ ! -d "$p" ]; then echo "SKIP absent or not a directory"; continue; fi
      rp=$(realpath "$p"); own=$(stat -c %U "$p")
      if [ "$rp" != "$p" ] || [ "$own" != "$USER" ]; then echo "SKIP realpath=$rp owner=$own"; continue; fi
      echo "size before: $(du -sh "$p" 2>/dev/null | cut -f1)  files: $(find "$p" -type f 2>/dev/null | wc -l)"
      rm -rf --one-file-system -- "$p"
      [ -e "$p" ] && echo "FAILED still present" || echo "DELETED"
    done
    sync; sleep 30
    echo "== after"; df -h $U | tail -1; ls -la $U $U/envs
  } > "$out" 2>&1
'
