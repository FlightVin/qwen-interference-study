"""Which problems each training round uses (PROJECT.md section 4, "Schedule").

Hard math: the 32 training problems are reshuffled every 8 rounds (phase 2: `hard_order`), so each is trained
exactly once per block. Every arm with the same seed sees the same hard problems in the same rounds.
Puzzles: a seeded shuffle of the pool, cycled, 4 per round. The easy pool uses phase 2's key
("unrelated-order/seed<s>"); the hard-puzzle pool uses "hardpz-order/seed<s>". `peasy` and `phard` get the
same puzzles in the same slots as the joint arm of the same seed.
"""

from __future__ import annotations

import random

PER_ROUND = 4
ORDER_TAG = {"easy": "unrelated", "hardpz": "hardpz"}


def hard_order(train_ids: list[str], seed: int, rounds: int) -> list[list[str]]:
    rng = random.Random(f"hard-order/seed{seed}")
    order: list[str] = []
    while len(order) < rounds * PER_ROUND:
        ids = sorted(train_ids)
        rng.shuffle(ids)
        order += ids
    return [order[r * PER_ROUND:(r + 1) * PER_ROUND] for r in range(rounds)]


def puzzle_order(pool_ids: list[str], pool: str, seed: int, rounds: int) -> list[list[str]]:
    ids = sorted(pool_ids)
    rng = random.Random(f"{ORDER_TAG[pool]}-order/seed{seed}")
    cyc: list[str] = []
    out = []
    for _ in range(rounds):
        while len(cyc) < PER_ROUND:
            nxt = ids[:]
            rng.shuffle(nxt)
            cyc += nxt
        out.append([cyc.pop(0) for _ in range(PER_ROUND)])
    return out


def build(hard: bool, pool: str | None, seed: int, rounds: int, train_ids: list[str],
          pool_ids: list[str] | None) -> list[dict]:
    """One dict per round (1-based): {"round", "hard": [ids], "companions": [ids]}. Slot k of "hard" and of
    "companions" train in step k of the round."""
    hs = hard_order(train_ids, seed, rounds) if hard else [[] for _ in range(rounds)]
    cs = puzzle_order(pool_ids, pool, seed, rounds) if pool else [[] for _ in range(rounds)]
    return [{"round": r + 1, "hard": hs[r], "companions": cs[r]} for r in range(rounds)]
