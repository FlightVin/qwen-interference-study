#!/usr/bin/env bash
# SHA-256 of every file of the local-backup set, computed on the Volumes (owner 2026-11-23 §14; DECISIONS D30).
#EXP gpu=none cpu=8 mem=8G time=01:00:00 env=grpo_wb attempts=2 after=s01-hx-hpz,s01-hx-tail

# HYPOTHESIS: not an experiment; integrity reference for the local copies.

export PYTHONPATH="$PWD/src"
phase hash 'test -f $MX_RESULTS/volume_sha256.jsonl' 'python src/scripts/volume_hashes.py'
