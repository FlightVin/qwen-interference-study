"""Owner amendment 2: the 128-round schedule must reproduce the original 64-round schedule exactly for rounds 1-64."""

import random

from boi import schedule as S
from boi.common import stream_seed


def old_passes(phase, task, seed, ids):           # the 64-round code (8 passes), verbatim logic
    ids = sorted(ids)
    out = []
    for p in range(8):
        perm = list(ids)
        random.Random(stream_seed(phase, "perm", task, seed, p)).shuffle(perm)
        out.append(perm)
    return out


def old_round_items(sched, r):
    p, pos = (r - 1) // 8, (r - 1) % 8
    return sched[p][pos * 8:(pos + 1) * 8]


def test_first_64_rounds_unchanged_and_128_covered():
    ids = [f"m{i:03d}" for i in range(64)]
    pz = [f"p{i:03d}" for i in range(64)]
    for phase in "ABCD":
        for seed in (0, 1):
            new = S.build(phase, seed, ids, pz)
            for task, pool in (("math", ids), ("puzzle", pz)):
                old = old_passes(phase, task, seed, pool)
                assert new[task][:8] == old
                assert len(new[task]) == 16
                for r in range(1, 65):
                    assert S.round_items(new[task], r) == old_round_items(old, r)
                for p in range(16):                       # every pass uses each training item exactly once
                    assert sorted(new[task][p]) == sorted(pool)
                    assert sorted(x for r in range(8 * p + 1, 8 * p + 9) for x in S.round_items(new[task], r)) == sorted(pool)
            assert S.ROUNDS == 128 and S.PASSES == 16
