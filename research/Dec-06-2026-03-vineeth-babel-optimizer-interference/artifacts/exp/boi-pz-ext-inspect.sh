#!/usr/bin/env bash
#EXP gpus=0 cpus=4 time=00:30:00 part=preempt mem=16G
# HYPOTHESIS: none -- inspect Reasoning Gym 0.1.25 generator limits (spell_backward word lengths, word_sorting/letter_jumble ranges) before defining harder puzzle levels for phases B and D
. research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh
phase main "test -s \$AE_RESULTS/inspect.txt" "
  cd \$STUDY_CODE && \$PY - > \$AE_RESULTS/inspect.txt.tmp 2>&1 <<'PYEOF'
import inspect, collections, reasoning_gym as rg
from reasoning_gym.algorithmic import spell_backward as sb
print('rg', rg.__version__)
print(inspect.getsource(sb)[:6000])
for lo, hi in [(10,10),(11,12),(12,14),(14,20)]:
    try:
        ds = rg.create_dataset('spell_backward', size=50, seed=1, min_word_len=lo, max_word_len=hi)
        L = collections.Counter(len(ds[i]['answer']) for i in range(len(ds)))
        print('spell_backward', lo, hi, 'ok', sorted(L.items()))
    except Exception as e:
        print('spell_backward', lo, hi, 'ERR', repr(e))
for task, kw in [('word_sorting', dict(min_words=16, max_words=20)), ('word_sorting', dict(min_words=20, max_words=25)),
                 ('letter_jumble', dict(min_words=10, max_words=12))]:
    try:
        ds = rg.create_dataset(task, size=5, seed=1, **kw); print(task, kw, 'ok', ds[0]['question'][:400])
    except Exception as e:
        print(task, kw, 'ERR', repr(e))
import reasoning_gym.algorithmic.word_sorting as ws
print(inspect.getsource(ws)[:3000])
PYEOF
  mv \$AE_RESULTS/inspect.txt.tmp \$AE_RESULTS/inspect.txt
"
