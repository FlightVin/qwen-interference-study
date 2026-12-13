#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=00:20:00 part=preempt mem=8G exclude=babel-m5-32
# HYPOTHESIS: none -- input to the Phase B screening plan: count the screen candidates (roles train+heldout) per task,
# role, wave and level, with the Phase B puzzle levels (DECISIONS 2026-12-07 16:55Z). Reads candidates only.
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase count "test -s \$AE_RESULTS/counts.json" "
  cd \$STUDY_CODE && \$PY - <<'PY' > \$AE_RESULTS/.counts.partial && mv \$AE_RESULTS/.counts.partial \$AE_RESULTS/counts.json
import json, collections
from boi.screen import load_items
from boi.common import stream_seed
LV = 'caesar_cipher:0,1,2;letter_jumble:1,2,3;word_sorting:3,4;spell_backward:0,1'
out = {}
for name, task, lv, cf in (('math', 'math', None, None), ('math_ext1', 'math', None, 'math_ext1'), ('puzzle_B', 'puzzle', LV, None)):
    items = load_items(task, ['train', 'heldout'], None, lv, cf)
    c = collections.Counter()
    for it in items:
        w = 1 if stream_seed('screen-wave', task, it['id']) % 2 == 0 else 2
        c[f\"{it['role']}|w{w}|{it.get('task')}|{it.get('level')}\"] += 1
    out[name] = {'total': len(items), 'by': dict(sorted(c.items()))}
print(json.dumps(out, indent=1))
PY
"
