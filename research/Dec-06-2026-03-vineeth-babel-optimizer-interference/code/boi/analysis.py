"""Pre-registered analyses (PROJECT.md "Endpoints"), on harvested run distillates. Laptop-side, standard library
plus numpy. Every function takes plain lists/dicts so it can be tested on synthetic data.

Definitions
  success[r]   fraction correct over the 128 math answers of round r (before its updates)
  effect       mean_r (success_HR[r] - success_H[r]) over r = 1..R, in percentage points
  blocks       non-overlapping 8-round blocks; block mean of success
  stall        blocks b, b+1 with (HR[b+1] - HR[b]) <= rise_pts and (H[b] - HR[b]) >= gap_pts and (H[b+1] - HR[b+1]) >= gap_pts
  reach(x)     first block b such that blocks b and b+1 both have success >= x (None = censored)
  sqrt test    per block: ratio = sum_steps ||u_H||(HR) / sum_steps ||u||(H) over the block's 32 steps (silence
               included), against sqrt(s) with s = mean over the block's steps of s_coord (Adam) or ema_share_H
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

BLOCK = 8


def read_jsonl(p: Path):
    p = Path(p)
    if not p.exists():
        gz = p.with_suffix(p.suffix + ".gz")
        if not gz.exists():
            return []
        return [json.loads(l) for l in gzip.open(gz, "rt") if l.strip()]
    op = gzip.open if p.suffix == ".gz" else open
    return [json.loads(l) for l in op(p, "rt") if l.strip()]


def load_run(d: Path) -> dict:
    d = Path(d)
    return {"rounds": read_jsonl(d / "rounds.jsonl"), "steps": read_jsonl(d / "steps.jsonl"),
            "groups": read_jsonl(d / "groups.jsonl"), "evals": read_jsonl(d / "evals.jsonl")}


def success(run, task="math"):
    return [r[task]["success"] for r in sorted(run["rounds"], key=lambda r: r["round"]) if r.get(task)]


def paired_effect(h, hr):
    n = min(len(h), len(hr))
    if n == 0:
        return None
    return 100 * sum(hr[i] - h[i] for i in range(n)) / n


def blocks(x, size=BLOCK):
    return [sum(x[i:i + size]) / len(x[i:i + size]) for i in range(0, len(x) - size + 1, size)]


def stalls(h, hr, rise_pts=2.0, gap_pts=5.0):
    bh, bm = [100 * v for v in blocks(h)], [100 * v for v in blocks(hr)]
    out = []
    for b in range(min(len(bh), len(bm)) - 1):
        if bm[b + 1] - bm[b] <= rise_pts and bh[b] - bm[b] >= gap_pts and bh[b + 1] - bm[b + 1] >= gap_pts:
            out.append(b + 1)          # 1-based block index of the first block of the pair
    return out


def reach(x, thr):
    bx = blocks(x)
    for b in range(len(bx) - 1):
        if bx[b] >= thr and bx[b + 1] >= thr:
            return b + 1
    return None


def smooth(x, w=8):
    return [sum(x[max(0, i - w + 1):i + 1]) / len(x[max(0, i - w + 1):i + 1]) for i in range(len(x))]


def mixed_expected(p, G=16):
    return 1 - p ** G - (1 - p) ** G


def sqrt_test(steps_h, steps_hr, size_steps=32, share_key="s_coord"):
    """Per block of 32 steps: (ratio, sqrt(mean s), mean s)."""
    def by_t(steps):
        return {s["t"]: s for s in steps}
    H, M = by_t(steps_h), by_t(steps_hr)
    T = sorted(set(H) & set(M))
    out = []
    for b in range(0, len(T) - size_steps + 1, size_steps):
        ts = T[b:b + size_steps]
        num = sum((M[t].get("uH_norm_attr") or 0.0) for t in ts)
        den = sum((H[t].get("u_norm") or 0.0) for t in ts)
        ss = [M[t].get(share_key) for t in ts if M[t].get(share_key) is not None]
        s = sum(ss) / len(ss) if ss else None
        out.append({"block": b // size_steps + 1, "ratio": num / den if den > 0 else None,
                    "sqrt_s": math.sqrt(s) if s is not None else None, "s": s})
    return out
