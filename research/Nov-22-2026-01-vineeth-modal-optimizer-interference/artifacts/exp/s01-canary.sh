#!/usr/bin/env bash
# Full-size canary (PROJECT.md section 7, step 3): easy-puzzle probes, 3 joint rounds with a checkpoint and a
# resume in a second process, weight-sync checks, W&B, one evaluation of each cost class; then the same with
# separate Adam states (no evaluations: their cost does not depend on the optimizer).
#EXP gpu=A100-80GB cpu=8 mem=64G time=02:00:00 env=grpo_wb secrets=wandb attempts=3

# HYPOTHESIS: the full protocol fits on one A100-80GB in both state modes; the measured seconds per round and
# per evaluation give the budget table. Fails if memory, weight sync, resume or W&B break.

export PYTHONPATH="$PWD/src"
export RUNS="$PROJ_DATA/$MX_STUDY/runs"
export EVP="3:hard_heldout,math500,easy_train"

phase gpu 'test -f $MX_RUNDIR/gpu.ok' '
    nvidia-smi --query-gpu=name,memory.total --format=csv | tee $MX_RESULTS/gpu.txt; touch $MX_RUNDIR/gpu.ok
'

phase easy-probes 'test -f $PROJ_DATA/$MX_STUDY/pools/probes_easy.json' '
    python src/scripts/build_pools.py easy-probes
'

phase u-part1 'test -f $RUNS/s01-canary-u-s2/ckpt.pt' '
    python src/scripts/train.py --arm canary-u --seed 2 --canary --hardpz-probes-from-easy --ckpt-every 2 --stop-after 2 --eval-plan "$EVP"
'

phase u-part2 'test -f $RUNS/s01-canary-u-s2/eval_r003.json' '
    python src/scripts/train.py --arm canary-u --seed 2 --canary --hardpz-probes-from-easy --ckpt-every 2 --eval-plan "$EVP"
    cp $RUNS/s01-canary-u-s2/ckpt_log.jsonl $MX_RESULTS/ckpt_log_u.jsonl
    mkdir -p $MX_RESULTS/u && cp $RUNS/s01-canary-u-s2/rounds.jsonl $RUNS/s01-canary-u-s2/run.json $RUNS/s01-canary-u-s2/eval_r003.json $MX_RESULTS/u/
'

phase usep-part1 'test -f $RUNS/s01-canary-usep-s2/ckpt.pt' '
    python src/scripts/train.py --arm canary-usep --seed 2 --canary --hardpz-probes-from-easy --ckpt-every 2 --stop-after 2 --eval-plan ""
'

phase usep-part2 'test -f $MX_RESULTS/usep/rounds.jsonl' '
    python src/scripts/train.py --arm canary-usep --seed 2 --canary --hardpz-probes-from-easy --ckpt-every 2 --eval-plan ""
    mkdir -p $MX_RESULTS/usep && cp $RUNS/s01-canary-usep-s2/rounds.jsonl $RUNS/s01-canary-usep-s2/run.json $RUNS/s01-canary-usep-s2/ckpt_log.jsonl $MX_RESULTS/usep/
'

phase cleanup 'test -f $MX_RUNDIR/clean.ok' '
    rm -f $RUNS/s01-canary-u-s2/ckpt.pt $RUNS/s01-canary-usep-s2/ckpt.pt; touch $MX_RUNDIR/clean.ok
'
