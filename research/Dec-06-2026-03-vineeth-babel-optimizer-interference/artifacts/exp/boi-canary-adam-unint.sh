#!/usr/bin/env bash
#EXP gpus=1 cpus=12 time=03:00:00 part=general mem=180G exclude=babel-m5-32
# HYPOTHESIS: none -- resume fidelity on GPU: the Adam canary (dev items, seed 900) run 3 rounds WITHOUT interruption.
# Compare with canary-adam-HR (checkpoint at round 2, resumed for round 3): rounds 1-2 must match exactly
# (same code path), round 3 should match to GPU nondeterminism.
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
export RD=\$PROJ_DATA/canary
phase run "test -f \$RD/canary-adam-HR-unint/rounds.jsonl -a \$(wc -l < \$RD/canary-adam-HR-unint/rounds.jsonl 2>/dev/null || echo 0) -ge 3" "
  cd \$STUDY_CODE && \$PY -m boi.run --phase A --rule adam --lr 2e-6 --cond HR --seed 900 --run-id canary-adam-HR-unint --runs-dir \$RD --split-dir \$PROJ_DATA/dev_split --rounds 3 --ckpt-every 99 --eval 0 2>&1 | tail -30 > \$AE_RESULTS/run.log
"
phase distill "test -s \$AE_RESULTS/rounds.jsonl" "
  cd \$STUDY_CODE && \$PY -m boi.distill --run \$RD/canary-adam-HR-unint --out \$AE_RESULTS
"
