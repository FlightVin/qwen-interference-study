#!/usr/bin/env bash
# Upload of the analysis layer to W&B (owner 2026-11-23 §14): analysis run with tables and figures, artifact
# `s01-report`, and summary updates of the training runs (held-out re-evaluation, law per run).
# Input prepared on the laptop by reports/build/wb_prepare.py and put on the Volume at <study>/wbupload.
#EXP gpu=none cpu=2 mem=4G time=00:30:00 env=grpo_wb secrets=wandb attempts=2

# HYPOTHESIS: not an experiment; makes the analysis visible in W&B next to the training runs.

export PYTHONPATH="$PWD/src"
phase check 'test -f $MX_RUNDIR/check.ok' '
    test -f $PROJ_DATA/$MX_STUDY/wbupload/tables.json || { echo "no upload folder"; exit 1; }
    WB_DRY=1 python src/scripts/wb_analysis.py
    touch $MX_RUNDIR/check.ok
'
phase upload 'test -f $MX_RUNDIR/upload.ok' '
    python src/scripts/wb_analysis.py
    touch $MX_RUNDIR/upload.ok
'
