#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=01:00:00
# HYPOTHESIS: none -- READ-ONLY inspection of /data/user_data/vineethb/arnav/deep_rl_project/data, the
# phase-2 data directory that the mandate's (absent) path most likely meant. Copies its small dataset,
# manifest and curation files (<5 MB each) to $PROJ_DATA/historical/phase2-data/ for this study. Deletes nothing.
export T=/data/user_data/$USER/arnav/deep_rl_project/data
export PROJ_DATA=/data/user_data/$USER/research/Dec-06-2026-03-vineeth-babel-optimizer-interference
phase inspect "test -s \$AE_RESULTS/inspect.txt" '
  out=$AE_RESULTS/inspect.txt
  {
    echo "== $(id)"; echo "== host $(hostname) $(date -u +%FT%TZ)"
    ls -ld /data/user_data/$USER /data/user_data/$USER/arnav /data/user_data/$USER/arnav/deep_rl_project "$T" 2>&1 || true
    for p in /data/user_data/$USER/arnav /data/user_data/$USER/arnav/deep_rl_project "$T"; do [ -L "$p" ] && echo "SYMLINK $p -> $(readlink "$p")" || echo "not-symlink $p"; done
    echo "realpath: $(realpath "$T" 2>&1)"
    findmnt -T "$T" 2>&1 || true; findmnt -T /data/user_data/$USER 2>&1 || true
    stat "$T" 2>&1 || true
    echo "== top level"; ls -la "$T" 2>&1 | head -60 || true
    echo "== sibling entries of parent"; ls -la /data/user_data/$USER/arnav/deep_rl_project 2>&1 | head -40 || true
    echo "== du"; du -sh "$T"/* 2>/dev/null | sort -h | tail -40 || true; du -sh "$T" 2>&1 || true
    echo "files: $(find "$T" -type f 2>/dev/null | wc -l)"
    echo "== symlinks inside"; find "$T" -type l -printf "%p -> %l\n" 2>/dev/null | head -20 || true
    echo "== newest files"; find "$T" -type f -printf "%TY-%Tm-%Td %TH:%TM %s %p\n" 2>/dev/null | sort -r | head -15 || true
    echo "== extensions"; find "$T" -type f 2>/dev/null | sed -E "s/.*\.([A-Za-z0-9]+)$/\1/;t;s/.*/(none)/" | sort | uniq -c | sort -rn | head -20 || true
    echo "== df / quota"; df -h /data/user_data/$USER 2>&1 || true; du -sh /data/user_data/$USER 2>/dev/null || true
    echo "== my jobs"; squeue -u $USER -o "%i %j %T %N" 2>&1 || true
  } > "$out" 2>&1
  find "$T" -maxdepth 3 -printf "%y %s %p\n" 2>/dev/null | head -2000 > $AE_RESULTS/tree_depth3.txt || true
'
phase copy_small "test -f \$PROJ_DATA/historical/phase2-data/.done" '
  dst=$PROJ_DATA/historical/phase2-data; mkdir -p $dst
  cd "$T"
  find . -type f -size -5M \( -name "*.json" -o -name "*.jsonl" -o -name "*.md" -o -name "*.txt" -o -name "*.csv" -o -name "*.yaml" -o -name "*.toml" \) -print0 | tar --null -T - -cf - | tar -xf - -C $dst
  (cd $dst && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum) > $dst/SHA256SUMS
  (cd "$T" && find . -type f -size -5M \( -name "*.json" -o -name "*.jsonl" -o -name "*.md" -o -name "*.txt" -o -name "*.csv" -o -name "*.yaml" -o -name "*.toml" \) -print0 | sort -z | xargs -0 sha256sum) > $AE_RESULTS/source_SHA256SUMS
  cp $dst/SHA256SUMS $AE_RESULTS/copy_SHA256SUMS
  diff $AE_RESULTS/source_SHA256SUMS $dst/SHA256SUMS && echo "copy verified" > $AE_RESULTS/copy_verified.txt
  du -sh $dst > $AE_RESULTS/copy_size.txt
  mkdir -p $AE_RESULTS/final && cp $dst/final/*.json $AE_RESULTS/final/ 2>/dev/null || true
  touch $dst/.done
'
