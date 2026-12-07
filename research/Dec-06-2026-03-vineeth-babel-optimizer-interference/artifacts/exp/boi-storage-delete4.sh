#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=01:00:00
# HYPOTHESIS: none -- owner-authorised deletion of the read-only remainder of pdc-study (owner: "Please delete
# pdc-study/ in full", 2026-12-06; owner confirmed restoring write permission and deleting the read-only
# pdc-study/ars/runs, 2026-12-07 chat). Exactly /data/user_data/$USER/pdc-study. Same checks as delete3 (real
# directory, resolved path equal, owned by $USER, no crossing filesystems). Adds owner-write permission only inside
# that tree (find -xdev, no symlink following), then removes it.
phase delete "test -s \$AE_RESULTS/delete.txt" '
  U=/data/user_data/$USER
  p=$U/pdc-study
  out=$AE_RESULTS/delete.txt
  {
    echo "== host $(hostname) $(date -u +%FT%TZ)"; df -h $U | tail -1
    echo "== $p"
    if [ -L "$p" ]; then echo "SKIP symlink"; exit 0; fi
    if [ ! -d "$p" ]; then echo "SKIP absent"; exit 0; fi
    rp=$(realpath "$p"); own=$(stat -c %U "$p")
    if [ "$rp" != "$p" ] || [ "$own" != "$USER" ]; then echo "SKIP realpath=$rp owner=$own"; exit 0; fi
    echo "top level:"; ls -la "$p"; ls -la "$p"/* 2>/dev/null | head -20
    echo "size before: $(du -sh "$p" 2>/dev/null | cut -f1); files: $(find -P "$p" -xdev -type f | wc -l)"
    echo "not owned by $USER: $(find -P "$p" -xdev ! -user $USER | wc -l)"
    find -P "$p" -xdev -user $USER \( -type d -o -type f \) ! -perm -u+w -exec chmod u+w {} + 2>$AE_RESULTS/chmod_errors.txt || true
    echo "chmod errors: $(wc -l < $AE_RESULTS/chmod_errors.txt)"
    rm -rf --one-file-system -- "$p" 2>$AE_RESULTS/rm_errors.txt || true
    echo "rm errors: $(wc -l < $AE_RESULTS/rm_errors.txt)"; head -5 $AE_RESULTS/rm_errors.txt
    [ -e "$p" ] && echo "STILL PRESENT ($(du -sh "$p" | cut -f1))" || echo "DELETED"
    sync; sleep 30; echo "== after"; df -h $U | tail -1; ls -la $U
  } > "$out" 2>&1 || true
'
