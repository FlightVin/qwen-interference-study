"""F-heldout (owner-requested extension, 2026-11-23): analysis rule pre-set in FAMILIES.md.
Reads artifacts/results/s01-hx-*/<run>_r<NNN>/eval_r<NNN>.json. Writes reports/tables/heldout.md and .json.
Run: ~/.venvs/qis-analysis/bin/python reports/build/heldout.py"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "artifacts" / "results"
B = 10_000
FINAL = {2: 64, 3: 64, 4: 64, 5: 48, 6: 48}  # final weights per seed (D28)


def load():
    out = {}
    for p in sorted(RES.glob("s01-hx-*/*/eval_r*.json")):
        m = re.match(r"(s01-(\w+)-s(\d+)|base)_r(\d+)$", p.parent.name)
        if not m:
            continue
        arm, seed = (m.group(2), int(m.group(3))) if m.group(2) else ("base", 0)
        e = json.loads(p.read_text())
        out[(arm, seed, int(m.group(4)))] = {k: {pid: c / v["attempts"] for pid, c in v["per_problem_correct"].items()}
                                             | {"_trunc": v["truncation_rate"], "_tok": v["mean_tokens"]}
                                             for k, v in e["sets"].items()}
    return out


def p1(d):
    xs = [v for k, v in d.items() if not k.startswith("_")]
    return sum(xs) / len(xs)


def main():
    E = load()
    lines = ["# F-heldout — evaluation-only re-run of saved weights (owner-requested extension, 2026-11-23)", "",
             "pass@1 in % (mean over problems of correct/attempts). held-out: 32 problems × 64 attempts; training: 32"
             " problems × 32 attempts; same model, sampler settings and per-problem seeds.", ""]
    summary = {}
    for st in ("hard_heldout", "hard_train"):
        lines += [f"## {st}", "", "| seed | round | h | u | usep | usep − u | h − u | usep − h | trunc h/u/usep (%) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        if ("base", 0, 0) in E and st in E[("base", 0, 0)]:
            lines.append(f"| base | 0 | {100 * p1(E[('base', 0, 0)][st]):.1f} | | | | | | |")
        for s in range(2, 7):
            r = FINAL[s]
            if True:
                ks = [("h", s, r), ("u", s, r), ("usep", s, r)]
                if not all(k in E and st in E[k] for k in ks):
                    continue
                v = [100 * p1(E[k][st]) for k in ks]
                tr = "/".join(f"{100 * E[k][st]['_trunc']:.1f}" for k in ks)
                lines.append(f"| {s} | {r} | {v[0]:.1f} | {v[1]:.1f} | {v[2]:.1f} | {v[2] - v[1]:+.1f} | {v[0] - v[1]:+.1f} | "
                             f"{v[2] - v[0]:+.1f} | {tr} |")
        # pre-set rule (amended D28): final weights per seed; bootstrap over problems (same resample for all seeds)
        for r in ("final",):
            seeds = [s for s in range(2, 7) if all((a, s, FINAL[s]) in E and st in E[(a, s, FINAL[s])] for a in ("h", "u", "usep"))]
            if not seeds:
                continue
            pids = sorted(k for k in E[("h", seeds[0], FINAL[seeds[0]])][st] if not k.startswith("_"))
            rng = random.Random(0)

            def diff(a, b, idx):
                return 100 * sum(sum(E[(a, s, FINAL[s])][st][pids[i]] - E[(b, s, FINAL[s])][st][pids[i]] for i in idx) / len(idx)
                                 for s in seeds) / len(seeds)

            res = {}
            for (a, b) in (("usep", "u"), ("h", "u"), ("usep", "h")):
                full = diff(a, b, range(len(pids)))
                per = [100 * (p1(E[(a, s, FINAL[s])][st]) - p1(E[(b, s, FINAL[s])][st])) for s in seeds]
                bs = sorted(diff(a, b, [rng.randrange(len(pids)) for _ in pids]) for _ in range(B))
                lo, hi = bs[int(0.025 * B)], bs[int(0.975 * B) - 1]
                pos = sum(x > 0 for x in per)
                if (a, b) in (("usep", "u"), ("h", "u")):
                    verdict = ("help" if full >= 1.5 and lo > 0 and pos >= len(seeds) - 1 else
                               "no measurable difference" if lo <= 0 <= hi else "unresolved")
                else:
                    verdict = "-"
                res[f"{a}-{b}"] = dict(mean=full, lo=lo, hi=hi, per_seed=per, positive=pos, n=len(seeds), verdict=verdict)
                lines.append(f"- round {r}, seeds {seeds}: mean {a} − {b} = {full:+.2f} points, 95% bootstrap over problems "
                             f"[{lo:+.2f}, {hi:+.2f}], per seed {', '.join(f'{x:+.1f}' for x in per)} "
                             f"({pos}/{len(seeds)} positive) → {verdict}")
            summary[f"{st}_r{r}"] = res
        lines.append("")
    (ROOT / "reports" / "tables" / "heldout.md").write_text("\n".join(lines) + "\n")
    (ROOT / "reports" / "tables" / "heldout.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
