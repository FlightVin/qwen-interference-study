"""Exploratory table for Appendix F (added 2026-11-26 on the owner's request): why the shared state catches up after
round 64. Reads the follow-up study's per-round summaries read-only
(`Nov-23-2026-02-vineeth-modal-interference-r128/artifacts/results/s02-rounds/*.summary.jsonl`) and writes
reports/tables/appx_f_recovery.{json,md} here. Usage: python appx_f_recovery.py

All values are means over an 8-round block. Blocks: 8 = rounds 57-64, 16 = rounds 121-128.
- comp_success, hard_success: training success (%).
- U_comp: puzzle update norm per round (summed over the round's 4 optimizer steps).
- U_hard: hard-math update norm per round, summed the same way.
- share_b2: hard math's share of Adam's second moment (the divisor).
- arrivals_hard: optimizer steps per round that carry a hard-math gradient (of 4).
- step_ratio: per-gradient hard step (sum U_hard / sum arrivals.hard) of u, divided by that of h.
- total_ratio: sum U_hard of u divided by sum U_hard of h (hard update per round, all steps).
- share_b2: hard-gradient part of the second moment, sum over weights, as a fraction of the whole.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "Nov-23-2026-02-vineeth-modal-interference-r128" / "artifacts" / "results" / "s02-rounds"
OUT = HERE.parent / "tables"
BLOCKS = {8: (57, 64), 16: (121, 128)}


def rows(run):
    return [json.loads(l) for l in (SRC / f"s01-{run}.summary.jsonl").read_text().splitlines() if l.strip()]


def block(rs, lo, hi):
    b = [r for r in rs if lo <= r["round"] <= hi]
    assert len(b) == 8, (lo, hi, len(b))
    n = len(b)

    def m(f):
        v = [f(r) for r in b]
        return None if any(x is None for x in v) else sum(v) / n

    return {
        "comp_success": None if m(lambda r: r["comp_success"]) is None else 100 * m(lambda r: r["comp_success"]),
        "hard_success": 100 * sum(r["hard_success"] for r in b) / n,
        "U_comp": m(lambda r: r["U_comp"]),
        "share_b2": m(lambda r: (r.get("share") or {}).get("b2")),
        "arrivals_hard": sum(r["arrivals"]["hard"] for r in b) / n,
        "sum_U_hard": sum(r["U_hard"] for r in b),
        "sum_arr_hard": sum(r["arrivals"]["hard"] for r in b),
    }


def main():
    out = {}
    for s in (2, 3):
        u, h = rows(f"u-s{s}"), rows(f"h-s{s}")
        for k, (lo, hi) in BLOCKS.items():
            bu, bh = block(u, lo, hi), block(h, lo, hi)
            out[f"s{s}-b{k}"] = {
                "rounds": f"{lo}-{hi}",
                "u": bu, "h": bh,
                "step_ratio": (bu["sum_U_hard"] / bu["sum_arr_hard"]) / (bh["sum_U_hard"] / bh["sum_arr_hard"]),
                "total_ratio": bu["sum_U_hard"] / bh["sum_U_hard"],
                "sqrt_share": bu["share_b2"] ** 0.5,
            }
    OUT.mkdir(exist_ok=True)
    (OUT / "appx_f_recovery.json").write_text(json.dumps(out, indent=1))
    cols = [(f"s{s}-b{k}", f"Seed {s}, rounds {BLOCKS[k][0]}–{BLOCKS[k][1]}") for s in (2, 3) for k in BLOCKS]
    lines = [
        ("Easy-puzzle success, shared state (%)", lambda d: f"{d['u']['comp_success']:.1f}"),
        ("Puzzle update per round, shared state (norm)", lambda d: f"{d['u']['U_comp']:.3f}"),
        ("Hard math's share of Adam's divisor, shared state (fraction)", lambda d: f"{d['u']['share_b2']:.3f}"),
        ("Hard-math step, shared state ÷ hard math alone (fraction)", lambda d: f"{d['step_ratio']:.2f}"),
        ("Steps per round with a hard-math gradient, shared state (of 4)", lambda d: f"{d['u']['arrivals_hard']:.2f}"),
        ("Steps per round with a hard-math gradient, hard math alone (of 4)", lambda d: f"{d['h']['arrivals_hard']:.2f}"),
        ("Hard-math update per round, shared state (norm)", lambda d: f"{d['u']['sum_U_hard'] / 8:.3f}"),
        ("Hard-math update per round, hard math alone (norm)", lambda d: f"{d['h']['sum_U_hard'] / 8:.3f}"),
        ("Hard-math update per round, shared state ÷ hard math alone (fraction)", lambda d: f"{d['total_ratio']:.2f}"),
        ("Hard-math training success, shared state (%)", lambda d: f"{d['u']['hard_success']:.1f}"),
        ("Hard-math training success, hard math alone (%)", lambda d: f"{d['h']['hard_success']:.1f}"),
    ]
    md = ["| Quantity | " + " | ".join(c for _, c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, f in lines:
        md.append(f"| {name} | " + " | ".join(f(out[k]) for k, _ in cols) + " |")
    (OUT / "appx_f_recovery.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
