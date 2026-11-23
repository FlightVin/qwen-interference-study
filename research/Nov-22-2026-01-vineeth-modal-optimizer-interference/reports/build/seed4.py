"""F-seed4 (owner-requested extension, 2026-11-23): why usep seed 4 restored the hard step but not hard learning.
Logs only. Per run and 16-round window: hard success, informative hard groups, hard update, hard-step direction
quality, puzzle effect on hard math, clipping, length, and per-problem paired comparisons with h of the same seed.
Run: ~/.venvs/qis-analysis/bin/python reports/build/seed4.py  -> reports/tables/seed4.md"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import load_runs  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
W = ((1, 16), (17, 32), (33, 48))


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def f(x, n=2, pct=False):
    if x is None:
        return "-"
    return f"{100 * x:.{n}f}" if pct else f"{x:.{n}f}"


def window_stats(run, a, b):
    rs = [run["rounds"][k] for k in sorted(run["rounds"]) if a <= k <= b]
    steps = [s for r in rs for s in r["steps"]]
    hs = [s for s in steps if s["hard"].get("arrived")]
    return {
        "succ": mean([r["hard"]["success"] for r in rs]),
        "mixed": mean([r["hard"]["mixed_groups"] for r in rs]),
        "one_corr": mean([r["hard"]["one_correct_groups"] for r in rs]),
        "solved_any": len({g["id"] for r in rs for g in r["groups"] if g["kind"] == "hard" and g["correct"] > 0}),
        "U_hard": sum(r["U_hard"] for r in rs),
        "U_per_arr": sum(r["U_hard"] for r in rs) / max(1, sum(r["arrivals"]["hard"] for r in rs)),
        "dH_hard": sum(s["update"]["dH_hard"] for s in steps if s["update"].get("has_dH")),
        "dH_comp": sum(s["update"]["dH_comp"] for s in steps if s["update"].get("has_dH")),
        "dH_per_U": (sum(s["update"]["dH_hard"] for s in steps if s["update"].get("has_dH"))
                     / max(1e-12, sum(s["update"]["norm_hard"] for s in steps if s["update"].get("has_dH")))),
        "clip_h": mean([1.0 if s["hard"]["norm_pre"] > 1.0 else 0.0 for s in hs]) if hs else None,
        "pre_h": mean([s["hard"]["norm_pre"] for s in hs]),
        "pre_h_max": max([s["hard"]["norm_pre"] for s in hs], default=None),
        "tok": mean([r["hard"]["tok_mean"] for r in rs]),
        "trunc": sum(r["hard"]["truncated"] for r in rs) / max(1, sum(r["hard"]["attempts"] for r in rs)),
        "comp": mean([r["comp"]["success"] for r in rs if r.get("comp")]) if any(r.get("comp") for r in rs) else None,
        "lik_hard": rs[-1]["likelihood_mean"].get("hard_train") if rs else None,
        "dist": rs[-1]["weights"]["dist_base"] if rs else None,
    }


def paired(run_x, run_h, a, b):
    """Per problem visit in rounds a..b (same schedule in both runs): correct counts of x minus h, by problem."""
    diff = {}
    for k in range(a, b + 1):
        if k not in run_x["rounds"] or k not in run_h["rounds"]:
            continue
        gx = {g["id"]: g["correct"] for g in run_x["rounds"][k]["groups"] if g["kind"] == "hard"}
        gh = {g["id"]: g["correct"] for g in run_h["rounds"][k]["groups"] if g["kind"] == "hard"}
        assert gx.keys() == gh.keys(), (k, gx.keys(), gh.keys())
        for i in gx:
            diff.setdefault(i, [0, 0])
            diff[i][0] += gx[i]
            diff[i][1] += gh[i]
    return diff


def main():
    runs = load_runs()
    seeds = sorted({s for (a, s) in runs if a in ("h", "u", "usep")})
    out = ["# F-seed4 — per run and 16-round window (logs only; owner-requested extension 2026-11-23)", "",
           "succ: hard training success (%); mixed: hard groups with mixed results per round (of 4); one: groups with"
           " exactly one correct; solved: distinct hard problems with ≥ 1 correct; U: sum of hard update norms;"
           " U/arr: per arrival; dH/U: first-order change of hard-solution likelihood per unit hard update (direction"
           " quality, ×1e3); dH_c: same from the puzzle part (×1e3); clip: share of hard arrivals with pre-clip norm"
           " > 1; pre: mean (max) pre-clip hard norm; tok, trunc: hard answers; pz: puzzle success (%).", ""]
    hdr = "| run | rounds | succ | mixed | one | solved | U | U/arr | dH/U | dH_c | clip | pre (max) | tok | trunc | pz |"
    out += [hdr, "|" + "---|" * 15]
    for s in seeds:
        for a in ("h", "u", "usep"):
            if (a, s) not in runs:
                continue
            for (lo, hi) in W:
                x = window_stats(runs[(a, s)], lo, hi)
                out.append(f"| {a}-s{s} | {lo}–{hi} | {f(x['succ'], 1, True)} | {f(x['mixed'])} | {f(x['one_corr'])} | "
                           f"{x['solved_any']} | {f(x['U_hard'])} | {f(x['U_per_arr'], 4)} | {f(1e3 * x['dH_per_U'], 3)} | "
                           f"{f(1e3 * x['dH_comp'], 3)} | {f(x['clip_h'])} | {f(x['pre_h'])} ({f(x['pre_h_max'])}) | "
                           f"{f(x['tok'], 0)} | {f(x['trunc'], 1, True)} | {f(x['comp'], 1, True)} |")
    out += ["", "## Paired per-problem comparison with h of the same seed, rounds 33–48 (correct answers, x vs h)", ""]
    for s in seeds:
        if ("h", s) not in runs:
            continue
        for a in ("u", "usep"):
            if (a, s) not in runs:
                continue
            d = paired(runs[(a, s)], runs[("h", s)], 33, 48)
            tot_x = sum(v[0] for v in d.values())
            tot_h = sum(v[1] for v in d.values())
            top = sorted(d.items(), key=lambda kv: -kv[1][1])[:5]
            lost = sum(1 for v in d.values() if v[1] > 0 and v[0] == 0)
            gained = sum(1 for v in d.values() if v[0] > 0 and v[1] == 0)
            share_top3_h = sum(v[1] for _, v in sorted(d.items(), key=lambda kv: -kv[1][1])[:3]) / max(1, tot_h)
            out.append(f"- **{a}-s{s}**: total {tot_x} vs h {tot_h}; problems solved by h only {lost}, by {a} only "
                       f"{gained}; h's top 3 problems carry {100 * share_top3_h:.0f}% of h's correct answers; top 5 "
                       f"(x/h): " + ", ".join(f"{i} {v[0]}/{v[1]}" for i, v in top))
    p = ROOT / "reports" / "tables" / "seed4.md"
    p.write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
