#!/usr/bin/env bash
# Self-test 4 of 4 (CPU): an interrupted run restarts, skips its finished phases, and the runner
# counts the attempts. The first attempt kills its own container, as a crash or preemption would.
#EXP gpu=none cpu=1 mem=1024 time=00:10:00 env=base attempts=3

# HYPOTHESIS: attempt 2 skips `first` and `crash-once`, and resume.json reports attempt 2.

export RUNNER_PID=$PPID

phase first "test -f $MX_RUNDIR/first.done" "echo \$MX_ATTEMPT > $MX_RUNDIR/first.done"

phase crash-once "test -f $MX_RUNDIR/crashed.once" "
    touch $MX_RUNDIR/crashed.once
    echo 'waiting 25 s so that a background commit of the Volume includes the marker'
    sleep 25
    echo 'killing the container process now'
    kill -9 $RUNNER_PID
    sleep 60
"

phase report "test -f $MX_RESULTS/resume.json" "
    printf '{\"attempt\": %s, \"first_phase_ran_in_attempt\": %s, \"resumed\": %s}\n' \
        \$MX_ATTEMPT \$(cat $MX_RUNDIR/first.done) \$([ \$MX_ATTEMPT -gt 1 ] && echo true || echo false) > $MX_RESULTS/resume.json
    cat $MX_RESULTS/resume.json
"
