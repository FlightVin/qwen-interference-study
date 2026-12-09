#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=00:30:00 exclude=babel-m5-32
# HYPOTHESIS: none -- owner-authorised deletion (chat, 9 Dec 2026 ≈22:50Z: "Yes, you may") of exactly two rolling
# checkpoints of descoped SGD runs: phaseA/runs/A-sgd-HR-s1/ckpt (r80, 20.6 GB) and phaseA/runs/A-sgd-H-s0/ckpt
# (r96, 13.8 GB). Only the ckpt/ directory is removed; rounds, evals, logs, ckpt_log and diagnostics stay.
# Checks per path: real directory (not a symlink), resolved path equal, owned by $USER, meta.json round as expected,
# no running Slurm job of that run. Nothing else is touched.
export U=/data/user_data/$USER
export R=$U/research/Dec-06-2026-03-vineeth-babel-optimizer-interference/phaseA/runs
phase delete "test -s \$AE_RESULTS/delete5.txt" '
  set +e; out=$AE_RESULTS/delete5.txt; tmp=$AE_RESULTS/.delete5.partial
  {
    echo "== host $(hostname) $(date -u +%FT%TZ)"; df -h $U | tail -1
    for spec in A-sgd-HR-s1:80 A-sgd-H-s0:96; do
      n=${spec%%:*}; want=${spec##*:}; p=$R/$n/ckpt
      echo "== $p (expected round $want)"
      if squeue -u $USER -h -o "%j %T" | grep -q "ae-boi-${n} "; then echo "SKIP job still in queue"; continue; fi
      if [ -L "$p" ]; then echo "SKIP symlink"; continue; fi
      if [ ! -d "$p" ]; then echo "SKIP absent"; continue; fi
      rp=$(realpath "$p"); own=$(stat -c %U "$p")
      if [ "$rp" != "$p" ] || [ "$own" != "$USER" ]; then echo "SKIP realpath=$rp owner=$own"; continue; fi
      got=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get(\"round\"))" $p/meta.json 2>/dev/null)
      if [ "$got" != "$want" ]; then echo "SKIP round=$got"; continue; fi
      ls -la "$p"; echo "size before: $(du -sh "$p" | cut -f1)"
      rm -rf --one-file-system -- "$p"
      [ -e "$p" ] && echo "STILL PRESENT" || echo "DELETED"
      ls "$R/$n" | head -20
    done
    sync; echo "== after $(date -u +%FT%TZ)"; df -h $U | tail -1
  } > "$tmp" 2>&1
  mv "$tmp" $out
'
