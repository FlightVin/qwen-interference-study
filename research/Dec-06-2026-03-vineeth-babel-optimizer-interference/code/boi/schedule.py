"""Training schedules (mandate section 6): independently shuffled passes per task and seed, eight rounds each.

Owner amendment 2 (2026-12-07): 128 rounds = 16 passes. Pass p uses stream_seed(phase, "perm", task, seed, p), so passes
0-7 (rounds 1-64) are exactly the original 64-round schedule and passes 8-15 extend it.

Round r (1-based) of a run uses pass (r-1)//8, positions 8*((r-1)%8) .. +7 of that pass's permutation.
Step j (1..4) of the round uses the round's problems 2j-1 and 2j (1-based). Math and puzzle permutations use
independent streams. Nothing here depends on the optimizer or the condition, so math IDs, order, step positions
and sampling seeds match across H, H+R and all optimizers of a phase.
"""

from __future__ import annotations

import random

from boi.common import stream_seed, vllm_seed

ROUNDS = 128           # owner amendment 2 (was 64)
PER_ROUND = 8
PASSES = 16            # eight rounds per pass, unchanged
STEPS_PER_ROUND = 4
GROUP = 16


def passes(phase: str, task: str, seed: int, ids: list[str]) -> list[list[str]]:
    ids = sorted(ids)
    assert len(ids) == PER_ROUND * (ROUNDS // PASSES), f"{task}: {len(ids)} training items, need {PER_ROUND * (ROUNDS // PASSES)}"
    out = []
    for p in range(PASSES):
        perm = list(ids)
        random.Random(stream_seed(phase, "perm", task, seed, p)).shuffle(perm)
        out.append(perm)
    return out


def round_items(sched: list[list[str]], r: int) -> list[str]:
    p, pos = (r - 1) // (ROUNDS // PASSES), (r - 1) % (ROUNDS // PASSES)
    return sched[p][pos * PER_ROUND:(pos + 1) * PER_ROUND]


def step_items(items: list[str], j: int) -> list[str]:
    return items[2 * (j - 1):2 * j]


def train_seed(phase: str, seed: int, task: str, item: str, r: int, d: int) -> int:
    return vllm_seed(phase, "train", seed, task, item, r, d)


def eval_seed(phase: str, set_name: str, item: str, d: int) -> int:
    return vllm_seed(phase, "eval", set_name, item, d)


def build(phase: str, seed: int, math_ids: list[str], puzzle_ids: list[str] | None) -> dict:
    s = {"phase": phase, "seed": seed, "math": passes(phase, "math", seed, math_ids)}
    if puzzle_ids is not None:
        s["puzzle"] = passes(phase, "puzzle", seed, puzzle_ids)
    return s
