#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=01:00:00
# HYPOTHESIS: none -- owner-authorised deletion (2026-12-06, chat), remainder of boi-storage-delete2, which stopped at
# write-protected files in pdc-study/ars/runs: /data/user_data/$USER/envs/{ogpo-cu12,discrete-critics,wllms}. Exactly
# these three paths; same checks (real directory, resolved path equal, owned by $USER). Permissions are not changed.
phase delete "test -s \$AE_RESULTS/delete.txt" '
  U=/data/user_data/$USER
  out=$AE_RESULTS/delete.txt
  {
    echo "== host $(hostname) $(date -u +%FT%TZ)"; df -h $U | tail -1
    for p in "$U/envs/ogpo-cu12" "$U/envs/discrete-critics" "$U/envs/wllms"; do
      echo "== $p"
      if [ -L "$p" ]; then echo "SKIP symlink"; continue; fi
      if [ ! -d "$p" ]; then echo "SKIP absent"; continue; fi
      rp=$(realpath "$p"); own=$(stat -c %U "$p")
      if [ "$rp" != "$p" ] || [ "$own" != "$USER" ]; then echo "SKIP realpath=$rp owner=$own"; continue; fi
      echo "size before: $(du -sh "$p" 2>/dev/null | cut -f1)"
      rm -rf --one-file-system -- "$p" 2>$AE_RESULTS/rm_errors.txt || true
      echo "rm errors: $(wc -l < $AE_RESULTS/rm_errors.txt)"
      [ -e "$p" ] && echo "STILL PRESENT ($(du -sh "$p" | cut -f1))" || echo "DELETED"
    done
    sync; sleep 30; echo "== after"; df -h $U | tail -1; ls -la $U/envs
  } > "$out" 2>&1 || true
'
