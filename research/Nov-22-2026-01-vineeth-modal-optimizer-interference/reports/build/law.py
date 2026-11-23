"""Section "The quantitative law" (owner, 2026-11-23 10:07 EST; project-instructions §13): test
    hard step (joint run) ≈ hard step (alone) × √(hard share)
against every run with an update split, old and new, per run, seed and block. No pooled statistics.

Inputs: harvested runs (artifacts/results, via analysis.load_runs) and the old main-study runs
(reports/old_runs/old_runs.json, built by old_runs.py). Outputs: reports/tables/law.md, law.json,
reports/figures/law_R_vs_S.png.
Run: ~/.venvs/qis-analysis/bin/python reports/build/law.py

Definitions. Block = 8 rounds = 32 optimizer steps (12-round runs: rounds 1-8 and 9-12).
  U_hard(X, block) = sum over the block's steps of the norm of the hard part of the applied update.
  R = U_hard(X) / U_hard(reference, same seed, same block); reference = hard math alone with the same optimizer
      settings (h; hb2 for ub2, both beta2 = 0.95; old runs: Hard only seed 1).
  S = sqrt(cumulative hard share at the block's last step); share = sum of clipped hard squared gradient norms /
      sum of clipped hard + companion squared gradient norms, from step 1.
  S_b2 = sqrt(beta2-weighted share) (differs from S only for beta2 = 0.95).
  S_L (exploratory) = layer-resolved prediction: sqrt(sum_l w_l share_l / sum_l w_l), share_l = cumulative hard
      share in layer group l (embedding, 28 blocks, final norm), w_l = squared hard update of the reference in l.
  Step-1 view: the same without optimizer step t = 1 (new runs) or without round 1 (old runs, which logged only
      round-level exclusion); the first Adam step makes the shared-state split ill-conditioned (D23).
  Separate-state runs (usep, uhsep): each state holds one task, so the law predicts R = 1 (share 1).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import blocks_of, load_runs  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "reports" / "old_runs" / "old_runs.json"
JOINT = ("u", "ub2", "uh", "unoclip", "ualt")
SEP = ("usep", "uhsep")
LABEL = {"u": "easy puzzles, shared state", "ub2": "easy puzzles, beta2 0.95", "uh": "hard puzzles, shared state",
         "unoclip": "easy puzzles, no clipping", "ualt": "easy puzzles, alternating steps",
         "old-u": "main study: Unrelated (easy puzzles)", "old-r": "main study: Related (other math)",
         "usep": "easy puzzles, separate states", "uhsep": "hard puzzles, separate states"}
COL = {"u": "#d62728", "ub2": "#e377c2", "uh": "#ff7f0e", "unoclip": "#ff9896", "ualt": "#c5b0d5",
       "old-u": "#8c564b", "old-r": "#1f77b4", "usep": "#2ca02c", "uhsep": "#17becf"}


def corr(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return sxy / (sx * sy) if sx > 0 and sy > 0 else None


def layer_S(run, ref, ks):
    """Layer-resolved prediction for the block whose rounds are ks (exploratory)."""
    last = run["rounds"][ks[-1]].get("layers")
    if not last:
        return None
    num = den = 0.0
    for L, v in last.items():
        w = sum(ref["rounds"][k]["layers"][L]["u_hard"] ** 2 for k in ks if "layers" in ref["rounds"][k])
        sh = v.get("share_cum")
        if sh is None:
            continue
        num += w * sh
        den += w
    return math.sqrt(num / den) if den > 0 else None


def block_rows_new(runs):
    rows = []
    for (a, s), r in sorted(runs.items()):
        if a not in JOINT + SEP:
            continue
        ref_key = ("hb2", s) if a == "ub2" else ("h", s)
        if ref_key not in runs:
            continue
        ref = runs[ref_key]
        if max(r["rounds"]) == 12:
            spans = [(1, 8), (9, 12)]
        else:
            spans = [(x["rounds"][0], x["rounds"][1]) for x in blocks_of(r)]
        for bi, (lo, hi) in enumerate(spans, 1):
            ks = list(range(lo, hi + 1))
            if not all(k in r["rounds"] and k in ref["rounds"] for k in ks):
                continue

            def U(run, ex1):
                tot = sum(run["rounds"][k]["U_hard"] for k in ks)
                if ex1:
                    tot -= sum(st["update"]["norm_hard"] for k in ks for st in run["rounds"][k]["steps"]
                               if st.get("update") and st.get("t") == 1)
                return tot

            R = U(r, False) / U(ref, False)
            Rx = U(r, True) / U(ref, True)
            last = r["rounds"][hi]
            sh, shb = last["share"]["cum"], last["share"]["b2"]
            if a in SEP:
                S = Sb = SL = 1.0
            else:
                S, Sb, SL = math.sqrt(sh), math.sqrt(shb), layer_S(r, ref, ks)
            rows.append(dict(src="new", arm=a, seed=s, block=bi, rounds=f"{lo}–{hi}", R=R, R_ex1=Rx, S=S, S_b2=Sb,
                             S_L=SL, share=sh))
    return rows


def block_rows_old():
    if not OLD.exists():
        return []
    seg = json.loads(OLD.read_text())["segments"]
    rows = []
    for name, arm in (("u1", "old-u"), ("r1", "old-r")):
        for b in range(1, 17):
            x = seg[f"B{b:02d}"]["runs"][name]
            lo = 8 * (b - 1) + 1
            rows.append(dict(src="old", arm=arm, seed=1, block=b, rounds=f"{lo}–{lo + 7}", R=x["R"],
                             R_ex1=x["R_excl_round1"], S=x["S_cum"], S_b2=x["S_b2"], S_L=None,
                             share=x["share_cum_end"]))
    return rows


def summarize(rows, key):
    out = {}
    groups = {}
    for x in rows:
        groups.setdefault((x["arm"], x["seed"]), []).append(x)
    for (a, s), xs in sorted(groups.items()):
        rat = [x[key] / x["S"] for x in xs]
        within = sum(0.5 <= q <= 2.0 for q in rat)
        out[f"{a}-s{s}"] = dict(arm=a, seed=s, n=len(xs), S_min=min(x["S"] for x in xs), S_max=max(x["S"] for x in xs),
                                ratio_min=min(rat), ratio_max=max(rat), ratio_median=sorted(rat)[len(rat) // 2],
                                within2=within, corr=corr([x["S"] for x in xs], [x[key] for x in xs]),
                                above1=sum(q > 1 for q in rat))
    return out


def main():
    runs = load_runs()
    rows = block_rows_old() + block_rows_new(runs)
    S_all, S_ex = summarize(rows, "R"), summarize(rows, "R_ex1")
    # table
    L = ["# The quantitative law — per run, seed and block (owner instruction 2026-11-23 §13)", "",
         "Built by `reports/build/law.py` from `artifacts/results/` and `reports/old_runs/old_runs.json`. R = hard",
         "update of the run / hard update of hard-alone (same seed, same optimizer settings) summed over the block; S =",
         "√(cumulative hard share at the block's end); R₁ = R without the first Adam step (old runs: without round 1);",
         "S_L = layer-resolved prediction (exploratory); separate-state runs are predicted R = 1. Old runs: main study,",
         "seed 1 (the only old seed with the update split), 128 rounds.", "",
         "| run | seed | block | rounds | R | R₁ | S | R/S | R₁/S | S_b2 | S_L |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda v, n=2: "–" if v is None else f"{v:.{n}f}"
    for x in rows:
        L.append(f"| {x['arm']} | {x['seed']} | {x['block']} | {x['rounds']} | {f(x['R'])} | {f(x['R_ex1'])} | {f(x['S'])} | "
                 f"{f(x['R'] / x['S'])} | {f(x['R_ex1'] / x['S'])} | {f(x['S_b2'])} | {f(x['S_L'])} |")
    for title, SS in (("all steps", S_all), ("step 1 excluded", S_ex)):
        L += ["", f"## Per run and seed — {title}", "",
              "| run | seed | blocks | S range | R/S range | median R/S | blocks with R/S in [0.5, 2] | blocks R > S | corr(R, S) over blocks |",
              "|---|---|---|---|---|---|---|---|---|"]
        for k, v in SS.items():
            L.append(f"| {v['arm']} | {v['seed']} | {v['n']} | {f(v['S_min'])}–{f(v['S_max'])} | {f(v['ratio_min'])}–"
                     f"{f(v['ratio_max'])} | {f(v['ratio_median'])} | {v['within2']}/{v['n']} | {v['above1']}/{v['n']} | "
                     f"{f(v['corr'])} |")
    jl = [x for x in rows if x["arm"] not in SEP]
    L += ["", f"Shared-state blocks in all: {len(jl)}; R/S in [0.5, 2]: "
          f"{sum(0.5 <= x['R'] / x['S'] <= 2 for x in jl)} (all steps), "
          f"{sum(0.5 <= x['R_ex1'] / x['S'] <= 2 for x in jl)} (step 1 excluded). A count, not a pooled test."]
    lr = [x for x in rows if x["S_L"] is not None and x["arm"] not in SEP]
    if lr:
        L += [f"Layer-resolved prediction (new shared-state runs, {len(lr)} blocks): S_L/S from "
              f"{min(x['S_L'] / x['S'] for x in lr):.2f} to {max(x['S_L'] / x['S'] for x in lr):.2f}; "
              f"R₁/S_L from {min(x['R_ex1'] / x['S_L'] for x in lr):.2f} to {max(x['R_ex1'] / x['S_L'] for x in lr):.2f}."]
    (ROOT / "reports" / "tables" / "law.md").write_text("\n".join(L) + "\n")
    (ROOT / "reports" / "tables" / "law.json").write_text(json.dumps({"rows": rows, "per_run_all": S_all,
                                                                      "per_run_ex1": S_ex}, indent=1))
    # figure
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    for ax, key, title in ((axs[0], "R", "all optimizer steps"), (axs[1], "R_ex1", "first Adam step excluded")):
        seen = set()
        for x in rows:
            a = x["arm"]
            lab = f"{LABEL[a]}" if a not in seen else None
            seen.add(a)
            ax.scatter(x["S"], x[key], s=22, color=COL[a], marker="s" if a in SEP else ("^" if x["src"] == "old" else "o"),
                       label=lab, alpha=0.85, edgecolors="none")
        ax.plot([0, 1.05], [0, 1.05], "k-", lw=1, label="R = S")
        ax.plot([0, 1.05], [0, 2.1], "k:", lw=0.7, label="R = 2S and R = S/2")
        ax.plot([0, 1.05], [0, 0.525], "k:", lw=0.7)
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0, 1.9)
        ax.set_xlabel("S = √(cumulative hard share)  (separate states: 1)")
        ax.set_title(f"Hard step ratio R vs prediction S — {title}", fontsize=10)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("R = hard update (run) / hard update (hard alone), per 8-round block")
    axs[1].legend(fontsize=7, loc="upper left")
    fig.text(0.5, 0.005, "One point per run, seed and block. Triangles: main-study runs (seed 1, 128 rounds); circles: this "
             "study (seeds 2–6); squares: separate states. Old Related block 1 with step 1 lies off scale (R = 1.80).",
             ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(ROOT / "reports" / "figures" / "law_R_vs_S.png", dpi=130)
    plt.close(fig)
    print("\n".join(L[-60:]))


if __name__ == "__main__":
    main()
