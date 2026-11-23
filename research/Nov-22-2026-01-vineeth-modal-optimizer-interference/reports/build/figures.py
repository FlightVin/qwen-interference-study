"""Figures of PROJECT.md section 9, from harvested files only (artifacts/results/s01-<arm>-s<seed>/).
Run with the laptop analysis venv: ~/.venvs/qis-analysis/bin/python reports/build/figures.py
Writes reports/figures/*.png. One colour per arm, one line style per seed."""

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
FIG = ROOT / "reports" / "figures"
COL = {"h": "#1f77b4", "u": "#d62728", "usep": "#2ca02c", "hyoked": "#9467bd", "hyoked2": "#8c564b", "uh": "#ff7f0e",
       "uhsep": "#17becf", "peasy": "#7f7f7f", "phard": "#bcbd22", "ub2": "#e377c2", "hb2": "#aec7e8", "hevent": "#000000",
       "unoclip": "#ff9896", "ualt": "#c5b0d5"}
LS = {2: "-", 3: "--", 4: ":", 5: "-.", 6: (0, (1, 1))}


def smooth(xs, k=4):
    out = []
    for i in range(len(xs)):
        w = [x for x in xs[max(0, i - k + 1):i + 1] if x is not None]
        out.append(sum(w) / len(w) if w else None)
    return out


def per_round(run, f):
    rs = run["rounds"]
    ks = sorted(rs)
    return ks, [f(rs[k]) for k in ks]


def plot_lines(runs, f, title, ylabel, fname, arms=None, sm=1, logy=False):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (a, s), r in sorted(runs.items()):
        if arms and a not in arms:
            continue
        ks, ys = per_round(r, f)
        if sm > 1:
            ys = smooth(ys, sm)
        if all(y is None for y in ys):
            continue
        ax.plot(ks, ys, linestyle=LS.get(s, "-"), color=COL.get(a, "gray"), label=f"{a} s{s}", lw=1.4)
    ax.set_title(title)
    ax.set_xlabel("round")
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=120)
    plt.close(fig)


def main():
    runs = load_runs()
    if not runs:
        print("no runs harvested yet")
        return
    FIG.mkdir(parents=True, exist_ok=True)
    tsucc = lambda kind: (lambda r: r[kind]["success"] if r.get(kind) else None)
    plot_lines(runs, tsucc("hard"), "Hard-math training success (4-round mean)", "success", "J_hard.png", sm=4)
    plot_lines(runs, tsucc("comp"), "Puzzle training success (4-round mean)", "success", "J_puzzle.png", sm=4)
    for key, name in (("hard_train", "hard training"), ("hard_heldout", "hard held-out"), ("easy", "easy puzzles"),
                      ("hardpz", "hard puzzles")):
        plot_lines(runs, lambda r, key=key: r["likelihood_mean"].get(key), f"Probe log-likelihood: {name}",
                   "mean token log-prob", f"lik_{key}.png")
    plot_lines(runs, lambda r: r["share"]["cum"], "Cumulative hard share of the squared gradient", "share",
               "hard_share.png", arms={"u", "usep", "uh", "uhsep", "ub2", "unoclip", "ualt"})
    plot_lines(runs, lambda r: r["U_hard"], "Hard part of the applied update per round", "sum of norms", "U_hard.png", logy=True)
    plot_lines(runs, lambda r: r["U_total"], "Total applied update per round", "sum of norms", "U_total.png", logy=True)
    plot_lines(runs, lambda r: r["weights"]["dist_base"], "Distance of the weights from the base model", "L2", "dist_base.png")
    mean = lambda xs: (sum(xs) / len(xs)) if xs else None
    plot_lines(runs, lambda r: mean([s["hard"]["norm_pre"] for s in r["steps"] if s["hard"].get("arrived")]),
               "Hard gradient norm before clipping (steps with a hard gradient)", "norm", "gnorm_hard_pre.png", logy=True)
    plot_lines(runs, lambda r: mean([s["comp"]["norm_pre"] for s in r["steps"] if s["comp"].get("arrived")]),
               "Puzzle gradient norm before clipping", "norm", "gnorm_comp_pre.png", logy=True)
    plot_lines(runs, lambda r: mean([math.sqrt(s["hard"]["sq_in"]) for s in r["steps"] if s["hard"].get("arrived")]),
               "Hard gradient norm after clipping", "norm", "gnorm_hard_post.png", logy=True)
    plot_lines(runs, lambda r: r["hard"]["tok_mean"] if r.get("hard") else None, "Hard answer length (tokens)",
               "tokens", "hard_tokens.png", sm=4)
    plot_lines(runs, lambda r: (r["hard"]["truncated"] / r["hard"]["attempts"]) if r.get("hard") else None,
               "Hard answers truncated at 8,192 tokens (4-round mean)", "fraction", "hard_trunc.png", sm=4)
    # cumulative projections on the hard direction
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (a, s), r in sorted(runs.items()):
        ks, h = per_round(r, lambda x: x["pred_vs_real"]["hard_pred_hardpart"])
        _, c = per_round(r, lambda x: x["pred_vs_real"]["hard_pred_comppart"])
        cum = lambda v: [sum(v[:i + 1]) for i in range(len(v))]
        ax.plot(ks, cum(h), linestyle=LS.get(s, "-"), color=COL.get(a, "gray"), label=f"{a} s{s} hard part")
        if any(abs(x) > 0 for x in c):
            ax.plot(ks, cum(c), linestyle=LS.get(s, "-"), color=COL.get(a, "gray"), alpha=0.4, label=f"{a} s{s} puzzle part")
    ax.set_title("Cumulative first-order change of hard-solution likelihood (d_H · update)")
    ax.set_xlabel("round")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6, ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / "proj_dH.png", dpi=120)
    plt.close(fig)
    # R against S per block
    B = json.loads((ROOT / "reports" / "tables" / "blocks.json").read_text())["blocks"] if (ROOT / "reports" / "tables" / "blocks.json").exists() else {}
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for k, bl in B.items():
        a = k.split("-s")[0]
        pts = [(x["S"], x["R"]) for x in bl if x.get("R") is not None and x.get("S") is not None and x["S"] < 0.999]
        if pts:
            ax.scatter(*zip(*pts), color=COL.get(a, "gray"), label=k, s=18)
    ax.plot([0, 1], [0, 1], "k-", lw=0.8)
    ax.plot([0, 1], [0, 2], "k:", lw=0.6)
    ax.plot([0, 1], [0, 0.5], "k:", lw=0.6)
    ax.set_xlabel("S = sqrt(cumulative hard share)")
    ax.set_ylabel("R = U_hard / U_hard(h)")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.6)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6)
    ax.set_title("Hard update vs √(hard share), per block")
    fig.tight_layout()
    fig.savefig(FIG / "R_vs_S.png", dpi=120)
    plt.close(fig)
    # hard success per block, one panel per comparison (block means of 8 rounds)
    panels = [("Core: shared vs separate states", ("h", "u", "usep")),
              ("H2: step cut alone (seed 2-3)", ("h", "u", "hyoked", "hyoked2")),
              ("Dose: learning rate (seed 2)", ("h", "hlr05", "hlr2", "hyoked", "hevent")),
              ("Hard-puzzle companion (H5)", ("h", "uh", "uhsep"))]
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.2), sharey=True)
    for ax, (title, arms_) in zip(axs, panels):
        for (a, s), r in sorted(runs.items()):
            if a not in arms_ or (title.startswith("Dose") and s != 2) or (title.startswith("H2") and s not in (2, 3)):
                continue
            bl = blocks_of(r)
            if not bl:
                continue
            ax.plot([8 * x["block"] - 4 for x in bl], [100 * x["hard_success"] for x in bl], linestyle=LS.get(s, "-"),
                    color=COL.get(a, "gray"), marker="o", ms=3, label=f"{a} s{s}")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("round (block centre)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6, ncol=2)
    axs[0].set_ylabel("hard training success (%)")
    fig.tight_layout()
    fig.savefig(FIG / "J_hard_panels.png", dpi=120)
    plt.close(fig)
    # held-out pass@1 per evaluation
    sets = ("hard_heldout", "easy_heldout", "hardpz_heldout", "math500")
    fig, axs = plt.subplots(1, 4, figsize=(16, 4))
    for ax, name in zip(axs, sets):
        for (a, s), r in sorted(runs.items()):
            pts = sorted((k, e["sets"][name]["pass@k"]["1"]) for k, e in r["evals"].items() if name in e["sets"])
            if pts:
                ax.plot(*zip(*pts), linestyle=LS.get(s, "-"), marker="o", ms=3, color=COL.get(a, "gray"), label=f"{a} s{s}")
        ax.set_title(f"{name} pass@1")
        ax.set_xlabel("round")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "heldout_pass1.png", dpi=120)
    plt.close(fig)
    # per-problem hard success per block, one panel per run
    keys = sorted(runs)
    fig, axs = plt.subplots(1, len(keys), figsize=(2.2 * len(keys) + 1, 6), squeeze=False)
    for ax, k in zip(axs[0], keys):
        r = runs[k]
        ids = sorted({g["id"] for x in r["rounds"].values() for g in x["groups"] if g["kind"] == "hard"})
        if not ids:
            ax.set_visible(False)
            continue
        nb = max(r["rounds"]) // 8
        M = [[0.0] * nb for _ in ids]
        for rr, x in r["rounds"].items():
            b = (rr - 1) // 8
            if b >= nb:
                continue
            for g in x["groups"]:
                if g["kind"] == "hard":
                    M[ids.index(g["id"])][b] = g["correct"] / g["n"]
        ax.imshow(M, aspect="auto", cmap="viridis", vmin=0, vmax=0.5)
        ax.set_title(f"{k[0]} s{k[1]}", fontsize=8)
        ax.set_xlabel("block")
        ax.set_yticks([])
    fig.suptitle("Hard training success per problem and block (colour: 0 to ≥ 0.5)")
    fig.tight_layout()
    fig.savefig(FIG / "per_problem.png", dpi=110)
    plt.close(fig)
    print(f"figures in {FIG}")


if __name__ == "__main__":
    main()
