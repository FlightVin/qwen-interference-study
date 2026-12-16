"""Post hoc, exploratory: why do Muon runs lose math learning? (owner request, 11 Dec 2026).

Two questions, from existing logs only (no new compute):
  Q1. Is the math update as large on steps with no math gradient as on steps with one?
      Math-only runs: u_norm (the whole update is math). Separate-state runs: uH_norm_attr (exact math part).
      Shared-state runs: no exact math split for Muon, so they are not used for Q1.
  Q2. Does growth in answer length follow the share of steps with no math gradient?
      Per run, over 8-round blocks: correlation of the zero-gradient share in block b with the change of the math
      truncation share from block b to b+1 ("zero -> later truncation"), and the reverse direction
      ("truncation -> later zero share"). Truncated answers score zero, so the two feed each other; the lead/lag
      comparison is descriptive, not causal.
Adam and SOAP math-only runs are included as references.

Usage (from the study folder):
  PYTHONPATH=code ~/.venvs/qis-analysis/bin/python reports/intermediate/build/muon_collapse.py \
      --export artifacts/results/boi-A-export7/export
Writes build/out/muon_collapse.md and .json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

BUILD = Path(__file__).resolve().parents[2] / "intermediate" / "build"   # reuse the Phase A loaders
sys.path.insert(0, str(BUILD))
import data  # noqa: E402
import analysis  # noqa: E402

RUNS = ["A-muon-H-s0", "A-muon-H-s1", "A-muon-HRsep-s0", "A-muon-HRsep-s1", "A-muon-HR-s0", "A-muon-HR-s1",
        "A-adam-H-s0", "A-adam-H-s1", "A-soap-H-s0", "A-soap-H-s1"]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 4 or np.std(a) == 0 or np.std(b) == 0:
        return None
    ra, rb = _avg_rank(a), _avg_rank(b)      # ties get their average rank (standard Spearman)
    return float(np.corrcoef(ra, rb)[0, 1])


def _avg_rank(x):
    order = x.argsort(kind="stable")
    r = np.empty(len(x), float)
    r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def math_update(run, s):
    if run["cond"] == "H":
        return s.get("u_norm")
    if run["cond"] == "HRsep":
        return s.get("uH_norm_attr")
    return None


def blocks(run, size):
    R = analysis.n_valid(run)
    out = []
    for b0 in range(0, R, size):
        lo, hi = b0 + 1, min(b0 + size, R)
        rs = [r for r in run["rounds"] if lo <= r["round"] <= hi]
        st = [s for s in run["steps"] if lo <= s["round"] <= hi]
        if not st:
            continue
        zero = [s for s in st if (s.get("math") or {}).get("nonzero") == 0]
        sig = [s for s in st if (s.get("math") or {}).get("nonzero") not in (0, None)]
        uz = mean([math_update(run, s) for s in zero])
        us = mean([math_update(run, s) for s in sig])
        out.append({"rounds": [lo, hi], "n_rounds": len(rs), "zero_frac": len(zero) / len(st),
                    "u_zero": uz, "u_signal": us, "u_ratio": (uz / us) if (uz is not None and us) else None,
                    "trunc": mean([r["math"]["truncation"] for r in rs]),
                    "tokens": mean([r["math"]["mean_tokens"] for r in rs]),
                    "success": mean([r["math"]["success"] for r in rs])})
    return out


def leadlag(bl):
    z = [b["zero_frac"] for b in bl]
    t = [b["trunc"] for b in bl]
    dz = [z[i + 1] - z[i] for i in range(len(z) - 1)]
    dt = [t[i + 1] - t[i] for i in range(len(t) - 1)]
    return {"zero_to_later_trunc": spearman(z[:-1], dt), "trunc_to_later_zero": spearman(t[:-1], dz),
            "level_corr": spearman(z, t), "n_blocks": len(bl)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    a = ap.parse_args()
    validity = data.load_validity()
    exp = data.load_export(Path(a.export), validity, data.load_substitutes())
    runs = exp["runs"] if "runs" in exp else exp
    res = {}
    for rid in RUNS:
        run = runs.get(rid)
        if run is None:
            continue
        b16, b8 = blocks(run, 16), blocks(run, 8)
        res[rid] = {"blocks16": b16, "leadlag8": leadlag(b8)}
    # all steps pooled: u on zero vs signal steps
    for rid, r in res.items():
        run = runs[rid]
        st = run["steps"]
        z = [math_update(run, s) for s in st if (s.get("math") or {}).get("nonzero") == 0]
        g = [math_update(run, s) for s in st if (s.get("math") or {}).get("nonzero") not in (0, None)]
        r["pooled"] = {"u_zero": mean(z), "u_signal": mean(g), "n_zero": len(z), "n_signal": len(g),
                       "u_ratio": (mean(z) / mean(g)) if (mean(z) is not None and mean(g)) else None}

    f = lambda x, d=3: "n/a" if x is None else f"{x:.{d}f}"
    pc = lambda x: "n/a" if x is None else f"{100 * x:.0f}"
    md = ["# Muon collapse check (post hoc, exploratory)", "",
          "Math update = u_norm (math-only runs) or the exact math part uH_norm_attr (separate-state runs); not "
          "available for Muon shared-state runs. Zero step = no math answer with a nonzero advantage. Lead/lag = "
          "Spearman correlation over 8-round blocks (descriptive).", "",
          "## Pooled over all valid steps", "",
          "| run | steps without / with math gradient | math update, without | with | ratio |", "|---|---|---|---|---|"]
    for rid, r in res.items():
        p = r["pooled"]
        md.append(f"| {rid} | {p['n_zero']} / {p['n_signal']} | {f(p['u_zero'], 4)} | {f(p['u_signal'], 4)} | {f(p['u_ratio'], 2)} |")
    md += ["", "## Per 16-round block", "",
           "| run | rounds | zero-gradient steps % | update ratio (without/with) | math truncated % | math tokens | math success % |",
           "|---|---|---|---|---|---|---|"]
    for rid, r in res.items():
        for b in r["blocks16"]:
            md.append(f"| {rid} | {b['rounds'][0]}-{b['rounds'][1]} | {pc(b['zero_frac'])} | {f(b['u_ratio'], 2)} | "
                      f"{pc(b['trunc'])} | {f(b['tokens'], 0)} | {f(100 * b['success'] if b['success'] is not None else None, 1)} |")
    md += ["", "## Lead/lag over 8-round blocks (Spearman)", "",
           "| run | blocks | zero share vs truncation (level) | zero share -> later truncation change | truncation -> later zero-share change |",
           "|---|---|---|---|---|"]
    for rid, r in res.items():
        l = r["leadlag8"]
        md.append(f"| {rid} | {l['n_blocks']} | {f(l['level_corr'], 2)} | {f(l['zero_to_later_trunc'], 2)} | {f(l['trunc_to_later_zero'], 2)} |")
    out = Path(__file__).resolve().parent / "out"   # final-report build: corrected tie handling
    (out / "muon_collapse.md").write_text("\n".join(md) + "\n")
    (out / "muon_collapse.json").write_text(json.dumps(res, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
