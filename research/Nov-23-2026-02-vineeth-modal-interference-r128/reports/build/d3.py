"""D3 held-out rule on the large set (study 02, DECISIONS D3). Usage: d3.py <round> [<round> ...]

Reads artifacts/results/<run>/<tag>/eval_r<NNN>.json (tag s01-<arm>-s<seed>_r<NNN>, or base_r000) and writes
reports/tables/d3_r<NNN>.json and .md. Pass@1 in points (percent of attempts correct, mean over problems).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[2]
RES = STUDY / "artifacts" / "results"
OUT = STUDY / "reports" / "tables"
SET = "hard_heldout_large"
SEEDS = (2, 3)
SIGMA_SEED = 1.75          # D3, fixed from study 01
SIGMA_SENS = 3.0           # D3 sensitivity line
B = 10_000
COMPARISONS = [("slowdown", "h", "u"), ("repair", "usep", "u"), ("secondary", "usep", "h"),
               ("rescue vs shared (secondary, D12)", "rescue", "u"), ("rescue vs hard alone (secondary, D12)", "rescue", "h"),
               ("rescue vs separate (secondary, D12)", "rescue", "usep")]


def load(r):
    out = {}
    for p in sorted(RES.glob(f"*/*/eval_r{r:03d}.json")) + sorted(RES.glob("*/base_r000/eval_r000.json")):
        m = re.match(r"(?:s01-(\w+)-s(\d+)|base)_r(\d+)$", p.parent.name)
        if not m:
            continue
        e = json.loads(p.read_text())["sets"].get(SET)
        if e is None:
            continue
        key = (m.group(1), int(m.group(2))) if m.group(1) else ("base", 0)
        out[key] = {pid: c / e["attempts"] for pid, c in e["per_problem_correct"].items()} | {
            "_n": e["attempts"], "_trunc": e["truncation_rate"], "_src": str(p.relative_to(STUDY))}
    return out


def groups():
    items = json.loads(next(RES.glob("s02-hx-screen/pools/hard_heldout_large.json")).read_text())["items"]
    return {i["id"]: i["group"] for i in items}


def verdict(delta, lo, hi, per_seed):
    if delta >= 1.5 and lo > 0 and all(d > 0 for d in per_seed):
        return "present"
    if hi < 0:
        return "against"
    if lo <= 0 <= hi:
        return "not detected"
    return "unresolved"


def main(r):
    E = load(r)
    G = groups()
    pids = sorted(G)
    rng = np.random.default_rng(20261124 + r)
    idx = rng.integers(0, len(pids), size=(B, len(pids)))
    res = {"round": r, "set": SET, "n_problems": len(pids), "sigma_seed": SIGMA_SEED, "bootstrap": B,
           "models": {f"{a}-s{s}": E[(a, s)]["_src"] for a, s in E}, "pass1": {}, "comparisons": {}}

    def vec(key):
        assert set(E[key]) - {"_n", "_trunc", "_src"} == set(pids), f"{key}: problem set differs"
        return 100 * np.array([E[key][p] for p in pids])

    for (a, s) in sorted(E):
        v = vec((a, s))
        res["pass1"][f"{a}-s{s}"] = {"all": round(v.mean(), 3), "truncation": E[(a, s)]["_trunc"],
                                     **{g: round(v[[G[p] == g for p in pids]].mean(), 3)
                                        for g in sorted(set(G.values()))}}
    lines = [f"# D3 on `{SET}`, round {r} ({len(pids)} problems, 8 attempts)", ""]
    for name, a, b in COMPARISONS:
        if not all((x, s) in E for x in (a, b) for s in SEEDS):
            continue
        diffs = np.stack([vec((a, s)) - vec((b, s)) for s in SEEDS])         # seeds x problems
        per_seed = diffs.mean(axis=1)
        delta = per_seed.mean()
        boot = diffs[:, idx].mean(axis=2).mean(axis=0)                       # same problem resample for both seeds
        se_prob = boot.std(ddof=1)
        row = {"per_seed": {f"s{s}": round(x, 3) for s, x in zip(SEEDS, per_seed)}, "delta": round(delta, 3),
               "se_prob": round(se_prob, 3),
               "problems_only_95": [round(float(x), 3) for x in np.percentile(boot, [2.5, 97.5])]}
        for tag, sig in (("rule", SIGMA_SEED), ("sensitivity", SIGMA_SENS)):
            se = (sig ** 2 / len(SEEDS) + se_prob ** 2) ** 0.5
            lo, hi = delta - 1.96 * se, delta + 1.96 * se
            row[tag] = {"sigma_seed": sig, "se": round(se, 3), "ci95": [round(float(lo), 3), round(float(hi), 3)],
                        "verdict": verdict(delta, lo, hi, per_seed)}
        res["comparisons"][f"{name} ({a} - {b})"] = row
        lines.append(f"- **{name}** `{a} − {b}`: Δ {delta:+.2f} points (s2 {per_seed[0]:+.2f}, s3 {per_seed[1]:+.2f});"
                     f" SE_prob {se_prob:.2f}; SE {row['rule']['se']:.2f}; 95% {row['rule']['ci95']} → "
                     f"**{row['rule']['verdict']}**. Sensitivity (σ_seed 3): {row['sensitivity']['ci95']} → "
                     f"{row['sensitivity']['verdict']}. Problems only (these two runs): {row['problems_only_95']}.")
    if ("base", 0) in E:
        v = vec(("base", 0))
        old = np.array([G[p] == "P0-old-heldout" for p in pids])
        bo = np.array([v[~old][rng.integers(0, (~old).sum(), (~old).sum())].mean()
                       - v[old][rng.integers(0, old.sum(), old.sum())].mean() for _ in range(B)])
        res["base_old32_vs_new"] = {"old32": round(v[old].mean(), 3), "new": round(v[~old].mean(), 3),
                                    "new_minus_old_95": [round(float(x), 3) for x in np.percentile(bo, [2.5, 97.5])]}
        lines.append(f"- **base model**: old 32 {v[old].mean():.2f}, other {(~old).sum()} {v[~old].mean():.2f} points; "
                     f"difference 95% {res['base_old32_vs_new']['new_minus_old_95']}.")
    lines += ["", "| model | all | " + " | ".join(sorted(set(G.values()))) + " | truncation |",
              "|---|---|" + "---|" * len(set(G.values())) + "---|"]
    for k, v in res["pass1"].items():
        lines.append(f"| {k} | {v['all']:.2f} | " + " | ".join(f"{v[g]:.2f}" for g in sorted(set(G.values())))
                     + f" | {100 * v['truncation']:.2f}% |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"d3_r{r:03d}.json").write_text(json.dumps(res, indent=1))
    (OUT / f"d3_r{r:03d}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    for r in map(int, sys.argv[1:] or ["64"]):
        main(r)
