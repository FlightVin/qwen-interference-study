"""Training gap by block (HG) and the rescue rule (DECISIONS D5), study 02. Usage: hg_d5.py

Reads artifacts/results/s02-rounds/s01-<arm>-s<seed>.summary.jsonl (per-round fields from the Volume rounds.jsonl;
full files on the laptop, ~/qis-checkpoints/s02/rounds, SHA-256 in SHA256SUMS.full-rounds) and writes reports/tables/hg.{json,md} and reports/tables/d5.{json,md}.
Block success = 8-round mean of hard-math training success, in points. Per-gradient hard step over a window =
sum of U_hard / number of steps that carried a hard gradient (arrivals["hard"]).
"""
import json
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[2]
SRC = STUDY / "artifacts" / "results" / "s02-rounds"
OUT = STUDY / "reports" / "tables"
SEEDS = (2, 3)
ARMS = ("h", "u", "usep", "rescue")


def load(arm, s):
    rs = [json.loads(l) for l in open(SRC / f"s01-{arm}-s{s}.summary.jsonl") if l.strip()]
    assert [r["round"] for r in rs] == list(range(1, 129)), (arm, s)
    return rs


def blocks(rs):
    return np.array([100 * np.mean([r["hard_success"] for r in rs[8 * b:8 * b + 8]]) for b in range(16)])


def step(rs, lo, hi):
    w = rs[lo - 1:hi]
    n = sum(r["arrivals"]["hard"] for r in w)
    return sum(r["U_hard"] for r in w) / n, n


MID = np.array([4.5 + 8 * b for b in range(16)])


def interp(b, t):
    return float(np.interp(t, MID, b)) if MID[0] <= t <= MID[-1] else None


def first_reach(b, s0):
    ts = np.arange(MID[0], MID[-1] + 1e-9, 0.01)
    v = np.interp(ts, MID, b)
    i = np.nonzero(v >= s0)[0]
    return float(ts[i[0]]) if len(i) else None


def main():
    R = {(a, s): load(a, s) for a in ARMS for s in SEEDS}
    B = {k: blocks(v) for k, v in R.items()}

    # HG: block success and gaps, blocks 1-16 (rounds 1-128); rounds 65-128 are new in study 02
    hg = {"block_success": {f"{a}-s{s}": [round(x, 2) for x in B[(a, s)]] for a, s in B}, "gaps": {}}
    L = ["# HG: hard-math training success by 8-round block (points)", "",
         "Blocks 9–16 (rounds 65–128) are new in study 02. Gap = difference of block success, same seed.", "",
         "| block | rounds | " + " | ".join(f"{a}-s{s}" for a in ARMS for s in SEEDS)
         + " | h−u s2 | h−u s3 | usep−u s2 | usep−u s3 |", "|" + "---|" * (2 + 2 * len(ARMS) + 4)]
    for b in range(16):
        g = [B[("h", s)][b] - B[("u", s)][b] for s in SEEDS] + [B[("usep", s)][b] - B[("u", s)][b] for s in SEEDS]
        L.append(f"| {b + 1} | {8 * b + 1}–{8 * b + 8} | " + " | ".join(f"{B[(a, s)][b]:.1f}" for a in ARMS for s in SEEDS)
                 + " | " + " | ".join(f"{x:+.1f}" for x in g) + " |")
    for name, a in (("h-u", "h"), ("usep-u", "usep"), ("rescue-u", "rescue")):
        for s in SEEDS:
            d = B[(a, s)] - B[("u", s)]
            hg["gaps"][f"{name} s{s}"] = {"blocks_1_8": round(d[:8].mean(), 2), "blocks_9_16": round(d[8:].mean(), 2),
                                          "block_8": round(d[7], 2), "block_16": round(d[15], 2),
                                          "rounds_49_64": round(d[6:8].mean(), 2), "rounds_113_128": round(d[14:16].mean(), 2),
                                          "change": round(d[14:16].mean() - d[6:8].mean(), 2)}
    L += ["", "HG as defined in PROJECT.md: does the gap grow from rounds 49–64 to rounds 113–128? (descriptive; no numeric rule)",
          "", "| gap | seed | mean blocks 1–8 | mean blocks 9–16 | block 8 | block 16 | rounds 49–64 | rounds 113–128 | change |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, v in hg["gaps"].items():
        n, s = k.split()
        L.append(f"| {n} | {s} | {v['blocks_1_8']:+.2f} | {v['blocks_9_16']:+.2f} | {v['block_8']:+.2f} | {v['block_16']:+.2f} | "
                 f"{v['rounds_49_64']:+.2f} | {v['rounds_113_128']:+.2f} | {v['change']:+.2f} |")
    # step-size ratio against h per block (context for D5)
    L += ["", "Per-gradient hard step against `h`, same seed and block (ratio):", "",
          "| block | " + " | ".join(f"{a}-s{s}" for a in ("u", "usep", "rescue") for s in SEEDS) + " |", "|---|" + "---|" * 6]
    hg["step_ratio"] = {}
    for b in range(16):
        row = []
        for a in ("u", "usep", "rescue"):
            for s in SEEDS:
                x = step(R[(a, s)], 8 * b + 1, 8 * b + 8)[0] / step(R[("h", s)], 8 * b + 1, 8 * b + 8)[0]
                hg["step_ratio"].setdefault(f"{a}-s{s}", []).append(round(x, 3))
                row.append(f"{x:.2f}")
        L.append(f"| {b + 1} | " + " | ".join(row) + " |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hg.json").write_text(json.dumps(hg, indent=1))
    (OUT / "hg.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # D5 per seed
    d5 = {}
    M = ["# D5: rescue rule (written 2026-11-24 00:30 EST, before the rescue runs)", ""]
    for s in SEEDS:
        bh, bu, br = B[("h", s)], B[("u", s)], B[("rescue", s)]
        s0 = bu[7]
        assert abs(br[7] - s0) < 1e-9, "rescue rounds 1-64 must be u's"
        t = first_reach(bh, s0)
        gr, gu = br[15] - s0, bu[15] - s0
        gh = interp(bh, t + 64) if t is not None else None
        step_r, nr = step(R[("rescue", s)], 73, 128)
        if t is not None:
            lo, hi = int(round(t + 12.5)), int(round(t + 67.5))
            step_h, nh = step(R[("h", s)], lo, hi)
            ratio = step_r / step_h
        else:
            lo = hi = step_h = nh = ratio = None
        if ratio is None or gh is None:
            v = "not computable (h never reaches s0, or t* + 64 beyond round 124.5)"
        elif ratio < 0.7:
            v = "step not full-size (rule not applicable)"
        elif gr >= gh - 4:
            v = "pure step-size effect"
        elif gr <= gu + 4:
            v = "low success is its own obstacle"
        else:
            v = "partial recovery"
        # rounds 65-72 on their own (transient check)
        e65 = {a: round(100 * float(np.mean([r["hard_success"] for r in R[(a, s)][64:72]])), 2) for a in ("u", "usep", "rescue")}
        st65 = {a: round(step(R[(a, s)], 65, 72)[0] / step(R[("h", s)], 65, 72)[0], 3) for a in ("u", "usep", "rescue")}
        comp65 = {a: round(100 * float(np.mean([r["comp_success"] for r in R[(a, s)][64:72]])), 2) for a in ("u", "usep", "rescue")}
        comp57 = round(100 * float(np.mean([r["comp_success"] for r in R[("u", s)][56:64]])), 2)
        d5[f"s{s}"] = {"s0": round(s0, 2), "t_star": t, "G_r": round(gr, 2), "G_h": None if gh is None else round(gh - s0, 2),
                       "G_u": round(gu, 2), "R": None if ratio is None else round(ratio, 3),
                       "step_rescue_73_128": step_r, "hard_steps_rescue": nr, "h_window": [lo, hi],
                       "step_h_window": step_h, "hard_steps_h": nh, "verdict": v,
                       "rounds_65_72": {"hard_success": e65, "step_ratio_vs_h": st65, "companion_success": comp65,
                                        "u_companion_success_57_64": comp57}}
        if gh is not None:
            d5[f"s{s}"]["G_h"] = round(gh - s0, 2)
        x = d5[f"s{s}"]
        M.append(f"- **seed {s}:** s0 = {x['s0']:.2f}; t* = {t if t is None else round(t, 2)}; "
                 f"G_r = {x['G_r']:+.2f}, G_h = {x['G_h'] if x['G_h'] is None else format(x['G_h'], '+.2f')}, "
                 f"G_u = {x['G_u']:+.2f}; R = {x['R']} (rescue rounds 73–128, {nr} hard steps; h rounds {lo}–{hi}, "
                 f"{nh} hard steps) → **{v}**.")
        M.append(f"  - rounds 65–72 alone: hard success {e65}; step ratio against h {st65}; companion success "
                 f"{comp65} (u rounds 57–64: {comp57}).")
    (OUT / "d5.json").write_text(json.dumps(d5, indent=1))
    (OUT / "d5.md").write_text("\n".join(M) + "\n")
    print("\n".join(M))


if __name__ == "__main__":
    main()
