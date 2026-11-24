"""The arms of PROJECT.md section 6. Every setting not named here is the section-4 protocol.

Fields: hard (trains hard math), pool (puzzle pool trained: None, "easy", "hardpz"), separate (two Adam
states), beta2, max_norm (None: no clipping), lr, rounds, skip_zero (no optimizer call when no hard group has a
gradient), alternate (one group per step, 8 steps per round: h1, c1, h2, c2, ...), lr_mult (per-round learning-
rate multiplier read from a file), keep_ckpt (keep the full checkpoint after the run: the core arms).
"""

from __future__ import annotations

DEFAULT = dict(hard=True, pool=None, separate=False, beta2=0.999, max_norm=1.0, lr=2e-6, rounds=48,
               skip_zero=False, alternate=False, lr_mult=False, keep_ckpt=False)

ARMS = {
    "h": dict(keep_ckpt=True),
    "u": dict(pool="easy", keep_ckpt=True),
    "usep": dict(pool="easy", separate=True, keep_ckpt=True),
    "hyoked": dict(lr_mult=True),
    "hyoked2": dict(lr_mult=True),
    "uh": dict(pool="hardpz"),
    "uhsep": dict(pool="hardpz", separate=True),
    "peasy": dict(hard=False, pool="easy"),
    "phard": dict(hard=False, pool="hardpz"),
    "ub2": dict(pool="easy", beta2=0.95),
    "hb2": dict(beta2=0.95),
    "hevent": dict(skip_zero=True),
    "unoclip": dict(pool="easy", max_norm=None, rounds=12),
    "ualt": dict(pool="easy", alternate=True, lr=1e-6, rounds=12),
    # follow-up F-dose (DECISIONS D25): hard math alone at a constant learning rate x0.5 and x2
    "hlr05": dict(lr=1e-6),
    "hlr2": dict(lr=4e-6),
    # study 02, step 3: `u` at round 64 continued with separate states (train.py --init-from)
    "rescue": dict(pool="easy", separate=True, keep_ckpt=True),
    # canary: the joint arm at 3 rounds
    "canary-u": dict(pool="easy", rounds=3),
    "canary-usep": dict(pool="easy", separate=True, rounds=3),
}


def arm(name: str) -> dict:
    a = dict(DEFAULT)
    a.update(ARMS[name])
    a["name"] = name
    return a


def eval_plan(a: dict) -> dict:
    """{round: [set names]} (PROJECT.md section 8, "Evaluations"). 12-round runs have none."""
    if a["rounds"] < 48:
        return {}
    plan = {}
    for r in range(8, a["rounds"] + 1, 8):
        sets = ["easy_heldout", "hardpz_heldout"]
        if a["hard"] or r == a["rounds"]:
            sets.insert(0, "hard_heldout")
        if r in (24, 48):
            sets.append("math500")
        plan[r] = sets
    return plan


EVAL_N = {"hard_heldout": 8, "easy_heldout": 8, "hardpz_heldout": 8, "math500": 4, "hard_train": 16,
          "easy_train": 8, "hard_heldout_large": 8}   # the last: study 02, DECISIONS D3
