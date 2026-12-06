#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=01:00:00
# HYPOTHESIS: none -- READ-ONLY inspection of /data/user_data/arnav/deep_rl_project/data before the
# owner-authorised one-time deletion (mandate section 2). Records account, mount, canonical path,
# ownership, write access, contents, size, quota and the owner's active jobs. Deletes nothing.
export T=/data/user_data/arnav/deep_rl_project/data
phase inspect "test -s $AE_RESULTS/inspect.txt" '
  out=$AE_RESULTS/inspect.txt
  {
    echo "== whoami: $(id)"; echo "== host: $(hostname)  date: $(date -u +%FT%TZ)"
    echo "== exists:"; ls -ld /data/user_data/arnav /data/user_data/arnav/deep_rl_project "$T" 2>&1 || true
    echo "== symlink check:"; for p in /data/user_data/arnav /data/user_data/arnav/deep_rl_project "$T"; do [ -L "$p" ] && echo "SYMLINK $p -> $(readlink "$p")" || echo "not-symlink $p"; done
    echo "== realpath: $(realpath "$T" 2>&1)"
    echo "== findmnt target/parent/vineethb:"; findmnt -T "$T" 2>&1 || true; findmnt -T /data/user_data/arnav 2>&1 || true; findmnt -T /data/user_data/$USER 2>&1 || true
    echo "== stat:"; stat "$T" /data/user_data/arnav/deep_rl_project 2>&1 || true
    echo "== access: read=$(test -r "$T" && echo y || echo n) write=$(test -w "$T" && echo y || echo n) parentwrite=$(test -w /data/user_data/arnav/deep_rl_project && echo y || echo n)"
    echo "== getfacl:"; getfacl -p "$T" /data/user_data/arnav/deep_rl_project 2>&1 | head -30 || true
    echo "== owner jobs (uid of target):"; o=$(stat -c %U "$T" 2>/dev/null || echo "?"); echo "owner=$o"; squeue -u "$o" -o "%i %P %j %T %N %S" 2>&1 | head -20 || true
    echo "== top level:"; ls -la "$T" 2>&1 | head -80
    echo "== mounts crossed under T:"; find "$T" -xdev -type d -maxdepth 3 2>/dev/null | wc -l; find "$T" -maxdepth 3 -type d 2>/dev/null | wc -l
    echo "== symlinks inside T pointing outside:"; find "$T" -type l -printf "%p -> %l\n" 2>/dev/null | head -40
    echo "== du top-level:"; du -sh "$T"/* "$T"/.[!.]* 2>/dev/null | sort -h | tail -40
    echo "== du total:"; du -sh "$T" 2>&1; echo "files: $(find "$T" -type f 2>/dev/null | wc -l)"
    echo "== df:"; df -h "$T" /data/user_data/$USER 2>&1
    echo "== recent modifications (newest 25):"; find "$T" -type f -printf "%TY-%Tm-%Td %TH:%TM %s %p\n" 2>/dev/null | sort -r | head -25
    echo "== extensions:"; find "$T" -type f 2>/dev/null | sed -E "s/.*\.([A-Za-z0-9]+)$/\1/;t;s/.*/(none)/" | sort | uniq -c | sort -rn | head -30
  } > "$out" 2>&1
  find "$T" -type f -size -2M \( -name "*.json" -o -name "*.jsonl" -o -name "*.yaml" -o -name "*.yml" -o -name "*.md" -o -name "*.txt" -o -name "*.csv" -o -name "*.py" -o -name "*.toml" -o -name "*.cfg" \) -printf "%s\t%p\n" 2>/dev/null | sort -k2 > $AE_RESULTS/small_files.tsv || true
  find "$T" -maxdepth 4 -printf "%y %s %p\n" 2>/dev/null | head -3000 > $AE_RESULTS/tree_depth4.txt || true
'
