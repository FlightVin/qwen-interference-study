#!/usr/bin/env bash
# Self-test 1 of 4 (CPU): a run executes the code of the pinned commit and nothing else.
#EXP gpu=none cpu=1 mem=1024 time=00:05:00 env=base

# HYPOTHESIS: the working directory holds the tree of $MX_SHA without the unpinned folders, the
# three Volumes are mounted, and a distillate written to $MX_RESULTS comes home with `mx harvest`.

phase pin "test -f $MX_RESULTS/pin.json" "
    test -f harness/mx/preamble.sh
    test -f mx.toml
    pinned=true
    for d in research previous-phases context; do if [ -e \$d ]; then pinned=false; fi; done
    mkdir -p $PROJ_DATA/selftest
    echo \"\$MX_SHA\" > $PROJ_DATA/selftest/parent-sha.txt
    date -u +%s > $PROJ_DATA/selftest/parent-done.txt
    python3 - <<PY
import json, os, platform
json.dump({'pinned': '\$pinned' == 'true', 'sha': os.environ['MX_SHA'], 'attempt': int(os.environ['MX_ATTEMPT']),
           'python': platform.python_version(), 'cwd': os.getcwd(),
           'volumes': {k: os.path.isdir(k) for k in ('/mx', '/data', '/hf')},
           'top_level': sorted(os.listdir('.'))}, open(os.environ['MX_RESULTS'] + '/pin.json', 'w'), indent=1)
PY
    cat $MX_RESULTS/pin.json
"
