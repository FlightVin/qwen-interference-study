#EXP gpu=none cpu=1 mem=1024 time=00:08:00 env=base
# HYPOTHESIS: a running job survives a redeploy of the app; a cancel stops it and leaves its log.
phase sleep "false" "for i in \$(seq 1 60); do echo tick \$i; sleep 5; done"
