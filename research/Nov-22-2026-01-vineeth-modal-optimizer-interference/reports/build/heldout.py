"""F-heldout (owner-requested extension, 2026-11-23): analysis rule pre-set in FAMILIES.md.
Reads artifacts/results/s01-hx-*/<run>_r<NNN>/eval_r<NNN>.json. Writes reports/tables/heldout.md and .json.
Run: ~/.venvs/qis-analysis/bin/python reports/build/heldout.py"""

from __future__ import annotations

import json
import math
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
                                             | {"_trunc": v["truncation_rate"], "_tok": v["mean_tokens"], "_n": v["attempts"]}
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
        # pre-set rule (amended D28): final weights per seed. Each comparison uses every seed that has both of its arms
        # (audit 2026-11-23: earlier versions required all three arms). Interval 1 (pre-set): bootstrap over problems,
        # seeds fixed. Interval 2 (added by the audit, labelled): hierarchical bootstrap, seeds then problems.
        r = "final"
        res = {}
        for (a, b) in (("usep", "u"), ("h", "u"), ("usep", "h")):
            seeds = [s for s in range(2, 7) if all((x, s, FINAL[s]) in E and st in E[(x, s, FINAL[s])] for x in (a, b))]
            if not seeds:
                continue
            pids = sorted(k for k in E[(a, seeds[0], FINAL[seeds[0]])][st] if not k.startswith("_"))
            d = {s: [E[(a, s, FINAL[s])][st][p] - E[(b, s, FINAL[s])][st][p] for p in pids] for s in seeds}
            rng = random.Random(0)
            full = 100 * sum(sum(v) / len(v) for v in d.values()) / len(seeds)
            per = [100 * sum(d[s]) / len(pids) for s in seeds]
            bs = []
            for _ in range(B):
                idx = [rng.randrange(len(pids)) for _ in pids]
                bs.append(100 * sum(sum(d[s][i] for i in idx) / len(idx) for s in seeds) / len(seeds))
            bs.sort()
            lo, hi = bs[int(0.025 * B)], bs[int(0.975 * B) - 1]
            hb = []
            for _ in range(B):
                ss = [seeds[rng.randrange(len(seeds))] for _ in seeds]
                hb.append(100 * sum(sum(d[s][rng.randrange(len(pids))] for _ in pids) / len(pids) for s in ss) / len(ss))
            hb.sort()
            hlo, hhi = hb[int(0.025 * B)], hb[int(0.975 * B) - 1]
            pos = sum(x > 0 for x in per)
            if (a, b) in (("usep", "u"), ("h", "u")):
                verdict = ("help" if full >= 1.5 and lo > 0 and pos >= len(seeds) - 1 else
                           "no measurable difference" if lo <= 0 <= hi else "unresolved")
            else:
                verdict = "-"
            # power (owner §15): minimum detectable difference at 80% power, two-sided alpha 0.05 = 2.80 x SE.
            # SE_problems: problems as the unit (per-problem difference averaged over seeds); SE_hier: SD of the
            # seed-then-problem bootstrap; SE_sampling: binomial sampling of the attempts alone (what more attempts
            # per problem could remove).
            dp = [sum(d[s][i] for s in seeds) / len(seeds) for i in range(len(pids))]
            m_ = sum(dp) / len(dp)
            se_p = 100 * math.sqrt(sum((x - m_) ** 2 for x in dp) / (len(dp) - 1)) / math.sqrt(len(dp))
            mh = sum(hb) / len(hb)
            se_h = math.sqrt(sum((x - mh) ** 2 for x in hb) / (len(hb) - 1))
            n_att = E[(a, seeds[0], FINAL[seeds[0]])][st]["_n"]
            var_s = 0.0
            for s_ in seeds:
                for p_ in pids:
                    for arm in (a, b):
                        q = E[(arm, s_, FINAL[s_])][st][p_]
                        var_s += q * (1 - q) / n_att
            se_s = 100 * math.sqrt(var_s) / (len(seeds) * len(pids))
            power = dict(se_problems=se_p, mdd_problems=2.80 * se_p, se_hier=se_h, mdd_hier=2.80 * se_h,
                         se_sampling=se_s, attempts=n_att, problems=len(pids))
            res[f"{a}-{b}"] = dict(mean=full, lo=lo, hi=hi, h_lo=hlo, h_hi=hhi, per_seed=per, seeds=seeds, positive=pos,
                                   n=len(seeds), verdict=verdict, power=power)
            lines.append(f"- {a} − {b}, final weights, seeds {seeds}: mean {full:+.2f} points; 95% bootstrap over problems "
                         f"[{lo:+.2f}, {hi:+.2f}] (pre-set); over seeds then problems [{hlo:+.2f}, {hhi:+.2f}] (audit "
                         f"addition); per seed {', '.join(f'{x:+.1f}' for x in per)} ({pos}/{len(seeds)} positive) → {verdict}")
            lines.append(f"  power: {len(pids)} problems × {n_att} attempts × {len(seeds)} seeds; SE {se_p:.2f} points "
                         f"(problems as unit) → smallest difference detectable with 80% power {2.80 * se_p:.2f}; with seeds "
                         f"as a random factor SE {se_h:.2f} → {2.80 * se_h:.2f}; attempt sampling alone SE {se_s:.2f}")
        summary[f"{st}_final"] = res
        lines.append("")
    # hard-puzzle companion (D29): uh vs uhsep, round 48, seeds 2-3 (h at round 48 was not re-evaluated, D28)
    lines += ["## Hard-puzzle companion (D29): uh and uhsep, round-48 weights", "",
              "| set | seed | uh | uhsep | uhsep − uh | trunc uh/uhsep (%) |", "|---|---|---|---|---|---|"]
    hp = {}
    for st in ("hard_heldout", "hard_train"):
        ds = []
        for s in (2, 3):
            ka, kb = ("uh", s, 48), ("uhsep", s, 48)
            if ka in E and kb in E and st in E[ka] and st in E[kb]:
                va, vb = 100 * p1(E[ka][st]), 100 * p1(E[kb][st])
                pids = sorted(k for k in E[ka][st] if not k.startswith("_"))
                ds.append([E[kb][st][p] - E[ka][st][p] for p in pids])
                lines.append(f"| {st} | {s} | {va:.1f} | {vb:.1f} | {vb - va:+.1f} | "
                             f"{100 * E[ka][st]['_trunc']:.1f}/{100 * E[kb][st]['_trunc']:.1f} |")
        if ds:
            rng = random.Random(0)
            n = len(ds[0])
            full = 100 * sum(sum(d) / n for d in ds) / len(ds)
            bs = sorted(100 * sum(sum(d[i] for i in idx) / n for d in ds) / len(ds)
                        for idx in ([rng.randrange(n) for _ in range(n)] for _ in range(B)))
            hp[st] = dict(mean=full, lo=bs[int(0.025 * B)], hi=bs[int(0.975 * B) - 1], seeds=len(ds))
            lines.append(f"| {st} | mean | | | {full:+.2f} [{hp[st]['lo']:+.2f}, {hp[st]['hi']:+.2f}] (problems resampled) | |")
    summary["hardpz_companion"] = hp
    lines.append("")
    (ROOT / "reports" / "tables" / "heldout.md").write_text("\n".join(lines) + "\n")
    (ROOT / "reports" / "tables" / "heldout.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
