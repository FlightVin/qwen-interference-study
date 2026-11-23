"""Diagnostics added after the final audit (2026-11-23; artifacts/audits/2026-11-23-final-audit.md). All from the
harvested logs, no new training; every analysis here was chosen after seeing the data (exploratory).
Writes reports/tables/diagnostics.md and .json, figure reports/figures/diag_step_exclusion.png.
Run: ~/.venvs/qis-analysis/bin/python reports/build/diagnostics.py

D1 success among non-truncated hard attempts (rounds 33-48), next to raw success
D2 hard step per real-gradient step: mean |hard update| on steps with a hard gradient, step 1 excluded, run / h
D3 law sensitivity to excluding the first k optimizer steps (k = 0, 1, 2, 4, 8), block 1 and all blocks
D4 ub2 against the beta2-weighted share (S_b2), the share its own optimizer sees
D5 within-run association of R and S without the common time trend: correlation of block-to-block differences
D6 robustness of the core recovery to removing problems: the spike problem omni-2215; each seed's top-3 h problems
D7 sampling noise at identical weights: round-1 hard results of arms that start from the same weights and seeds
D8 where the squared gradients sit: share of each layer group in each task's cumulative squared gradient
D9 gradient cosines between the tasks against the chance scale 1/sqrt(number of weights)
D10 numbers quoted in the report: gradient-norm medians, answer lengths, likelihood change, total step"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import load_runs  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (2, 3, 4, 5, 6)


def mean(x):
    x = [v for v in x if v is not None]
    return sum(x) / len(x) if x else None


def med(x):
    x = sorted(v for v in x if v is not None)
    return x[len(x) // 2] if x else None


def corr(a, b):
    n = len(a)
    if n < 3:
        return None
    ma, mb = sum(a) / n, sum(b) / n
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((y - mb) ** 2 for y in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb) if sa and sb else None


def f(v, n=2):
    return "–" if v is None else f"{v:.{n}f}"


def window(run, lo=33, hi=48, drop=()):
    c = n = nt = ct = 0
    for k in range(lo, hi + 1):
        for g in run["rounds"][k]["groups"]:
            if g["kind"] != "hard" or g["id"] in drop:
                continue
            c += g["correct"]
            n += g["n"]
            nt += g["n"] - g["truncated"]
    return (100 * c / n if n else None), (100 * c / nt if nt else None), (100 * (n - nt) / n if n else None)


def U(run, ks, k_ex=0, arrivals_only=False):
    tot = 0.0
    cnt = 0
    for k in ks:
        for st in run["rounds"][k]["steps"]:
            if not st.get("update") or st.get("t", 0) <= k_ex:
                continue
            if arrivals_only and not st["hard"].get("arrived"):
                continue
            tot += st["update"]["norm_hard"]
            cnt += 1
    return tot, cnt


def main():
    R = load_runs()
    L, J = ["# Diagnostics added after the final audit (2026-11-23) — all exploratory", "",
            "Built by `reports/build/diagnostics.py` from `artifacts/results/`. See the script's docstring for "
            "definitions.", ""], {}
    # D1
    L += ["## D1. Hard training success, rounds 33–48: all attempts vs non-truncated attempts (truncated = 0 reward)",
          "", "| run | seed | success (%) | success among non-truncated (%) | truncated (%) |", "|---|---|---|---|---|"]
    J["D1"] = {}
    for a in ("h", "u", "usep", "uh", "uhsep"):
        for s in SEEDS:
            if (a, s) in R:
                raw, nt, tr = window(R[(a, s)])
                J["D1"][f"{a}-s{s}"] = [raw, nt, tr]
                L.append(f"| {a} | {s} | {f(raw, 1)} | {f(nt, 1)} | {f(tr, 1)} |")
    # D2
    L += ["", "## D2. Hard step per real-gradient step (step 1 excluded), run / h of the same seed, rounds 1–48", "",
          "| run | seed | mean step on hard-gradient steps | h | ratio | per block (1–6) |", "|---|---|---|---|---|---|"]
    J["D2"] = {}
    for a in ("u", "usep", "uh", "uhsep", "ub2", "hyoked", "hyoked2", "hlr05", "hlr2", "hevent"):
        for s in SEEDS:
            ref = ("hb2", s) if a == "ub2" else ("h", s)
            if (a, s) not in R or ref not in R or max(R[(a, s)]["rounds"]) < 48:
                continue
            ks = range(1, 49)
            ux, nx = U(R[(a, s)], ks, 1, True)
            uh, nh = U(R[ref], ks, 1, True)
            blocks = []
            for b in range(6):
                kb = range(8 * b + 1, 8 * b + 9)
                p, q = U(R[(a, s)], kb, 1, True), U(R[ref], kb, 1, True)
                blocks.append((p[0] / p[1]) / (q[0] / q[1]) if p[1] and q[1] else None)
            r = (ux / nx) / (uh / nh) if nx and nh else None
            J["D2"][f"{a}-s{s}"] = {"ratio": r, "blocks": blocks}
            L.append(f"| {a} | {s} | {f(ux / nx if nx else None, 4)} | {f(uh / nh if nh else None, 4)} | {f(r)} | "
                     f"{', '.join(f(x) for x in blocks)} |")
    # D3 step exclusion
    law = json.loads((ROOT / "reports" / "tables" / "law.json").read_text())
    S_of = {(x["arm"], x["seed"], x["block"]): x["S"] for x in law["rows"]}
    L += ["", "## D3. Law: R/S when the first k optimizer steps are excluded from both runs", "",
          "Old main-study runs exclude round 1 (= k 4); this study's default is k 1.", "",
          "| run | seed | block-1 R/S at k = 0, 1, 2, 4, 8 | blocks outside [½, 2] at k = 0, 1, 2, 4, 8 |", "|---|---|---|---|"]
    J["D3"] = {}
    ksel = (0, 1, 2, 4, 8)
    fig, ax = plt.subplots(figsize=(6, 4))
    for a in ("u", "uh", "ub2"):
        for s in SEEDS:
            ref = ("hb2", s) if a == "ub2" else ("h", s)
            if (a, s) not in R or ref not in R:
                continue
            nb = max(R[(a, s)]["rounds"]) // 8
            b1, out = [], []
            for k in ksel:
                miss = 0
                for b in range(nb):
                    kb = range(8 * b + 1, 8 * b + 9)
                    q = U(R[(a, s)], kb, k)[0] / U(R[ref], kb, k)[0] / S_of[(a, s, b + 1)]
                    if b == 0:
                        b1.append(q)
                    miss += not (0.5 <= q <= 2)
                out.append(miss)
            J["D3"][f"{a}-s{s}"] = {"block1": b1, "outside": out}
            ax.plot(ksel, b1, marker="o", label=f"{a} s{s}")
            L.append(f"| {a} | {s} | {', '.join(f(x) for x in b1)} | {', '.join(str(x) for x in out)} |")
    ax.axhline(2, color="k", ls=":")
    ax.axhline(1, color="k")
    ax.set_xlabel("first k optimizer steps excluded")
    ax.set_ylabel("block-1 R / S")
    ax.set_yscale("log")
    ax.legend(fontsize=6, ncol=2)
    ax.grid(alpha=0.3)
    ax.set_title("Step-exclusion sensitivity of the law (block 1)", fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "figures" / "diag_step_exclusion.png", dpi=120)
    plt.close(fig)
    # D4 ub2 with S_b2
    L += ["", "## D4. `ub2` (β2 0.95) against the β2-weighted share", "", "| block | R (step 1 excl.) | S | S_b2 | R/S | R/S_b2 |",
          "|---|---|---|---|---|---|"]
    J["D4"] = []
    for x in law["rows"]:
        if x["arm"] == "ub2":
            J["D4"].append([x["block"], x["R_ex1"], x["S"], x["S_b2"]])
            L.append(f"| {x['block']} | {f(x['R_ex1'])} | {f(x['S'])} | {f(x['S_b2'])} | {f(x['R_ex1'] / x['S'])} | "
                     f"{f(x['R_ex1'] / x['S_b2'])} |")
    # D5 differenced correlation
    L += ["", "## D5. Within-run association of R and S: levels vs block-to-block differences (step 1 excluded)", "",
          "| run | seed | corr(R, S) | corr(ΔR, ΔS) | corr(R, block) | corr(S, block) |", "|---|---|---|---|---|---|"]
    J["D5"] = {}
    groups = {}
    for x in law["rows"]:
        if x["arm"] in ("usep", "uhsep", "unoclip", "ualt"):
            continue
        groups.setdefault((x["arm"], x["seed"]), []).append(x)
    for (a, s), xs in sorted(groups.items()):
        r_ = [x["R_ex1"] for x in xs]
        s_ = [x["S"] for x in xs]
        bl = list(range(len(xs)))
        dr = [r_[i + 1] - r_[i] for i in range(len(r_) - 1)]
        ds = [s_[i + 1] - s_[i] for i in range(len(s_) - 1)]
        v = [corr(r_, s_), corr(dr, ds), corr(r_, bl), corr(s_, bl)]
        J["D5"][f"{a}-s{s}"] = v
        L.append(f"| {a} | {s} | " + " | ".join(f(x) for x in v) + " |")
    # D6 problem exclusion
    L += ["", "## D6. Core recovery (usep − u)/(h − u), rounds 33–48, after removing problems from all arms", "",
          "| seed | all problems | without omni-2215 | without h's top-3 problems of that seed | h's top 3 |",
          "|---|---|---|---|---|"]
    J["D6"] = {}
    for s in SEEDS:
        if not all((a, s) in R for a in ("h", "u", "usep")):
            continue
        cnt = {}
        for k in range(33, 49):
            for g in R[("h", s)]["rounds"][k]["groups"]:
                if g["kind"] == "hard":
                    cnt[g["id"]] = cnt.get(g["id"], 0) + g["correct"]
        top3 = tuple(sorted(cnt, key=lambda i: -cnt[i])[:3])
        rec = []
        for drop in ((), ("omni-2215",), top3):
            h, u, p = (window(R[(a, s)], drop=drop)[0] for a in ("h", "u", "usep"))
            rec.append((p - u) / (h - u) if h - u else None)
        J["D6"][f"s{s}"] = {"recovery": rec, "top3": top3}
        L.append(f"| {s} | {' | '.join(f(x) for x in rec)} | {', '.join(top3)} |")
    # D7 round-1 noise
    L += ["", "## D7. Round 1 (identical starting weights and sampling seeds): hard correct answers of 64", "",
          "Arms that put the same groups in the same sampling batch get bit-identical samples, across GPU variants "
          "(DECISIONS D31); arms whose batch also holds puzzles (u, usep) differ from h through batch composition.", "",
          "| seed | h | hyoked | hevent | hlr05 | u | usep | uh | uhsep |", "|---|---|---|---|---|---|---|---|---|"]
    J["D7"] = {}
    for s in SEEDS:
        row = []
        for a in ("h", "hyoked", "hevent", "hlr05", "u", "usep", "uh", "uhsep"):
            row.append(R[(a, s)]["rounds"][1]["hard"]["correct"] if (a, s) in R else None)
        J["D7"][f"s{s}"] = row
        L.append(f"| {s} | " + " | ".join("–" if v is None else str(v) for v in row) + " |")
    # D8 layers. The per-round per-layer squared norms in the records are taken before clipping (grpo.py per_layer),
    # so a single spike can dominate sums; fractions are medians over rounds of the per-round fractions, and the
    # per-layer share is the clipped cumulative share the trainer keeps (layers.*.share_cum at round 48).
    L += ["", "## D8. Where each task's squared gradient sits (median over rounds 1–48 of the per-round fraction, "
          "pre-clip) and the clipped cumulative hard share per layer group at round 48", "",
          "| run | seed | hard: top groups (median fraction) | puzzles: top groups (median fraction) | hard share: L02 / embed / L27 / overall |",
          "|---|---|---|---|---|"]
    J["D8"] = {}
    for a in ("u", "uh"):
        for s in SEEDS:
            if (a, s) not in R:
                continue
            fh, fc = {}, {}
            for k in range(1, 49):
                lay = R[(a, s)]["rounds"][k].get("layers", {})
                th = sum(v["gh2"] for v in lay.values())
                tc = sum(v["gc2"] for v in lay.values())
                for Lname, v in lay.items():
                    if th > 0:
                        fh.setdefault(Lname, []).append(v["gh2"] / th)
                    if tc > 0:
                        fc.setdefault(Lname, []).append(v["gc2"] / tc)
            mh = {x: med(v) for x, v in fh.items()}
            mc = {x: med(v) for x, v in fc.items()}
            th5 = sorted(mh, key=lambda x: -mh[x])[:5]
            tc5 = sorted(mc, key=lambda x: -mc[x])[:5]
            last = R[(a, s)]["rounds"][48]
            shl = {x: last["layers"][x]["share_cum"] for x in ("L02", "embed", "L27")}
            J["D8"][f"{a}-s{s}"] = {"hard": {x: mh[x] for x in th5}, "comp": {x: mc[x] for x in tc5}, "share": shl,
                                    "share_all": last["share"]["cum"]}
            L.append(f"| {a} | {s} | {', '.join(f'{x} {mh[x]:.2f}' for x in th5)} | "
                     f"{', '.join(f'{x} {mc[x]:.2f}' for x in tc5)} | {shl['L02']:.3f} / {shl['embed']:.3f} / "
                     f"{shl['L27']:.3f} / {last['share']['cum']:.3f} |")
    # D9 cosines
    nw = None
    rj = ROOT / "artifacts" / "results" / "s01-u-s2" / "run.json"
    if rj.exists():
        nw = json.loads(rj.read_text()).get("n_weights")
    chance = 1 / math.sqrt(nw) if nw else None
    L += ["", f"## D9. Cosine between the two tasks' gradients on steps where both arrive (chance scale 1/√N = "
          f"{f(chance, 6)}, N = {nw})", "", "| run | seed | steps | median |cos| | 90th pct |cos| | mean cos | fraction > 0 |",
          "|---|---|---|---|---|---|---|"]
    J["D9"] = {"chance": chance}
    for a in ("u", "uh", "ub2"):
        for s in SEEDS:
            if (a, s) not in R:
                continue
            c = [st["cos_hc"] for k in R[(a, s)]["rounds"] if k <= 48 for st in R[(a, s)]["rounds"][k]["steps"]
                 if st.get("cos_hc") is not None]
            ac = sorted(abs(x) for x in c)
            v = [len(c), ac[len(ac) // 2], ac[int(0.9 * len(ac))], sum(c) / len(c), sum(x > 0 for x in c) / len(c)]
            J["D9"][f"{a}-s{s}"] = v
            L.append(f"| {a} | {s} | {v[0]} | {v[1]:.4f} | {v[2]:.4f} | {v[3]:+.4f} | {v[4]:.2f} |")
    # D10 numbers quoted in the report
    L += ["", "## D10. Numbers quoted in the report, recomputed here", ""]
    J["D10"] = {}
    for a in ("u", "uh", "usep"):
        for s in SEEDS:
            if (a, s) not in R:
                continue
            ks = [k for k in R[(a, s)]["rounds"] if k <= 48]
            hn = med([st["hard"]["norm_pre"] for k in ks for st in R[(a, s)]["rounds"][k]["steps"] if st["hard"].get("arrived")])
            cn = med([st["comp"]["norm_pre"] for k in ks for st in R[(a, s)]["rounds"][k]["steps"] if st["comp"].get("arrived")])
            J["D10"][f"{a}-s{s}"] = {"median_hard_norm_pre": hn, "median_comp_norm_pre": cn}
            L.append(f"- {a}-s{s}, rounds 1–48: median pre-clip gradient norm on arrival steps, hard {f(hn)}, companion {f(cn)}")
    for a in ("h", "u", "usep"):
        toks = []
        for s in SEEDS:
            if (a, s) in R:
                toks.append(mean([R[(a, s)]["rounds"][k]["hard"]["tok_mean"] for k in range(33, 49)]))
        J["D10"][f"tok_33_48_{a}"] = toks
        L.append(f"- hard answer length, rounds 33–48, {a} seeds 2–6: {', '.join(f(x, 0) for x in toks)} tokens")
    lg = []
    for s in SEEDS:
        if ("h", s) in R:
            rs = R[("h", s)]["rounds"]
            lg.append(rs[48]["likelihood_mean"]["hard_train"] - rs[1]["likelihood_mean"]["hard_train"])
    J["D10"]["lik_change_h_1_48"] = lg
    L.append(f"- change of the mean log-likelihood of stored hard solutions, round 1 → 48, h seeds 2–6: "
             f"{', '.join(f(x, 3) for x in lg)}")
    (ROOT / "reports" / "tables" / "diagnostics.md").write_text("\n".join(L) + "\n")
    (ROOT / "reports" / "tables" / "diagnostics.json").write_text(json.dumps(J, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
