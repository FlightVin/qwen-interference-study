"""Competing explanations (PROJECT.md section 2), from harvested records only. Writes reports/tables/competing.md.
1. Direct effect of puzzle updates on hard math: hard-training probe change in peasy/phard vs h; cumulative
   first-order projections of the puzzle part and the hard part of the update on the hard direction (dH_*).
2. Total step size: sum of total update norms per window, usep vs u vs h.
3. Behaviour: hard answer length, truncation and unboxed rate per window."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import load_runs  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "tables" / "competing.md"


def win(run, lo, hi):
    rs = [run["rounds"][k] for k in range(lo, hi + 1) if k in run["rounds"]]
    if len(rs) < hi - lo + 1:
        return None
    hg = [g for r in rs for g in r["groups"] if g["kind"] == "hard"]
    n = sum(g["n"] for g in hg)
    return {"U_total": sum(r["U_total"] for r in rs), "U_hard": sum(r["U_hard"] for r in rs),
            "U_comp": sum(r["U_comp"] for r in rs),
            "dH_hard": sum(r["pred_vs_real"]["hard_pred_hardpart"] for r in rs),
            "dH_comp": sum(r["pred_vs_real"]["hard_pred_comppart"] for r in rs),
            "tok": sum(g["tokens"] for g in hg) / n if n else None,
            "trunc": sum(g["truncated"] for g in hg) / n if n else None,
            "unboxed": sum(g["unboxed"] for g in hg) / n if n else None}


def main():
    runs = load_runs()
    L = ["# Competing explanations (built by reports/build/competing.py)\n"]
    L.append("## Per run and window: update sums, first-order projections on the hard direction, hard-answer behaviour\n")
    L.append("| run | window | U_total | U_hard | U_puzzle | dH·u_hard | dH·u_puzzle | hard tokens | truncated | unboxed |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    f = lambda x, p=3: "-" if x is None else f"{x:.{p}f}"
    for (a, s), r in sorted(runs.items()):
        for lo, hi in ((1, 48), (33, 48), (49, 64)):
            w = win(r, lo, hi)
            if not w:
                continue
            L.append(f"| {a}-s{s} | {lo}-{hi} | {f(w['U_total'],2)} | {f(w['U_hard'],2)} | {f(w['U_comp'],2)} | "
                     f"{w['dH_hard']:.2e} | {w['dH_comp']:.2e} | {f(w['tok'],0)} | {f(w['trunc'])} | {f(w['unboxed'])} |")
    L.append("\n## Hard-training probe log-likelihood, change from round 0 to 48 (all stored solutions, problem-weighted)\n")
    L.append("| run | change |\n|---|---|")
    for (a, s), r in sorted(runs.items()):
        r0 = r["info"].get("likelihood_r0", {}).get("hard_train_all")
        if r0 and 48 in r["rounds"]:
            L.append(f"| {a}-s{s} | {r['rounds'][48]['likelihood_mean']['hard_train_all'] - sum(r0.values()) / len(r0):+.4f} |")
    OUT.write_text("\n".join(L) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
