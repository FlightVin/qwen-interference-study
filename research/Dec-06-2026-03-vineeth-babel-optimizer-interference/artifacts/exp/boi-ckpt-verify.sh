#!/usr/bin/env bash
#EXP gpus=0 cpus=4 time=03:00:00 part=preempt mem=64G exclude=babel-m5-32
# HYPOTHESIS: none -- READ-ONLY integrity check of committed rolling checkpoints after the 8 Dec Babel NFS incident
# (files in four ckpt/ folders were modified hours after their meta.json). Gate for any resume under amendment 2:
# CRC-32 of every record in every .pt (zipfile.testzip) and the saved weights reproduce the logged w_norm at step t.
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase verify "test -s \$AE_RESULTS/verify.jsonl" "
  cd \$STUDY_CODE && \$PY -m boi.ckpt_verify --runs-dir \$PROJ_DATA/phaseA/runs --out \$AE_RESULTS/verify.jsonl.tmp \
    --runs A-adam-HR-s0 A-adam-HRsep-s0 A-soap-HR-s1 A-muon-HR-s1 A-muon-H-s1 A-sgd-HR-s1 A-soap-H-s1 \
  && mv \$AE_RESULTS/verify.jsonl.tmp \$AE_RESULTS/verify.jsonl
"
