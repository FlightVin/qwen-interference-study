#!/usr/bin/env bash
# Self-test 2 of 4 (CPU): `after=` starts a run only when its parent has ended, and data that the
# parent wrote to $PROJ_DATA is visible to the child.
#EXP gpu=none cpu=1 mem=1024 time=00:05:00 env=base after=mx-smoke

# HYPOTHESIS: the parent's marker on the /data Volume exists and is older than this run's start.

phase chain "test -f $MX_RESULTS/chain.json" "
    now=\$(date -u +%s)
    parent=\$(cat $PROJ_DATA/selftest/parent-done.txt 2>/dev/null || echo 0)
    psha=\$(cat $PROJ_DATA/selftest/parent-sha.txt 2>/dev/null || echo none)
    ok=false; if [ \$parent -gt 0 ] && [ \$parent -le \$now ]; then ok=true; fi
    printf '{\"ran_after_parent\": %s, \"parent_done\": %s, \"child_start\": %s, \"parent_sha\": \"%s\", \"same_sha\": %s}\n' \
        \$ok \$parent \$now \$psha \$([ \"\$psha\" = \"\$MX_SHA\" ] && echo true || echo false) > $MX_RESULTS/chain.json
    cat $MX_RESULTS/chain.json
    \$ok
"
