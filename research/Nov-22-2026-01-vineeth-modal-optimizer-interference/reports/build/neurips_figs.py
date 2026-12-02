"""Figures of the workshop paper (context/neurips_2024.tex), drawn at their printed size so that text stays legible.

  ~/.venvs/qis-analysis/bin/python reports/build/neurips_figs.py

Reuses the data loading, smoothing and style of paper_figs.py and style.py (same colours, line styles and markers per
setup). Writes context/figures/{teaser_success_step,law_matched_step,midway_success_cosine}.pdf at the repository root.
The midway figure reads the midway study's logs from MIDWAY (outside the repository; the same data_root as
reports/old_runs/old_runs.json).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_figs as P  # noqa: E402
import style as S  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
MIDWAY = REPO.parent / "babel-export" / "data" / "runs"
OUT = REPO / "context" / "figures"

S.apply()
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "lines.linewidth": 1.6, "lines.markersize": 4, "grid.linewidth": 0.5,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "axes.titlepad": 4,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})

SHORT = {
    "h": "Hard math alone",
    "usep": "Hard math + easy puzzles, separate Adam states",
    "u": "Hard math + easy puzzles, one shared Adam state",
    "hyoked": "Matched step (hard math alone, learning rate cut)",
}


def lines(ax, key, seeds, f, last, w):
    """Thin line per seed and a bold mean across seeds, as in paper_figs.seed_lines, at print weight."""
    R = P.runs()
    curves = []
    for s in seeds:
        if (key, s) not in R:
            continue
        x, y = P.series(R[(key, s)], f, last)
        ys = P.smooth(y, w) if w > 1 else y
        if len(seeds) > 1:
            ax.plot(x, ys, color=S.colour(key), lw=0.6, alpha=0.35, zorder=2)
        curves.append((x, ys))
    n = min(len(c[0]) for c in curves)
    x = curves[0][0][:n]
    m = np.nanmean(np.vstack([c[1][:n] for c in curves]), axis=0)
    ax.plot(x, m, color=S.colour(key), ls=S.ls(key), lw=1.8, zorder=3, marker=S.marker(key), markevery=8, ms=4)


def handle(key):
    return Line2D([], [], color=S.colour(key), ls=S.ls(key), marker=S.marker(key), lw=1.8, ms=4, label=SHORT[key])


def base_handle():
    return Line2D([], [], color=S.BASE_COLOUR, ls=(0, (2, 2)), lw=1.2, label="base model (2.3%)")


def window(ax, lo, hi, text):
    ax.axvspan(lo - 0.5, hi + 0.5, color=S.WINDOW_COLOUR, zorder=0)
    ax.text((lo + hi) / 2, 0.97, text, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.5,
            color="#555555")


def teaser():
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.3))
    ax = axs[0]
    for k in ("h", "usep", "u"):
        lines(ax, k, P.SEEDS, P.hard_succ, 48, 8)
    ax.axhline(P.BASE_HARD, color=S.BASE_COLOUR, ls=(0, (2, 2)), lw=1.2, zorder=1)
    ax.set_xlim(1, 48)
    ax.set_ylim(0, 20)
    ax.set_xlabel("training round")
    ax.set_ylabel("hard-math success (%)")
    ax = axs[1]
    for k in ("h", "usep", "u"):
        lines(ax, k, P.SEEDS, lambda r: r["U_hard"] if r["round"] > 1 else np.nan, 48, 4)
    ax.set_xlim(1, 48)
    ax.set_ylim(0, 0.14)
    ax.set_xlabel("training round")
    ax.set_ylabel("hard-math step")
    hs = [handle(k) for k in ("h", "usep", "u")] + [base_handle(),
          Line2D([], [], color="#888888", lw=0.6, alpha=0.6, label="thin lines: individual seeds")]
    fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=1.5)
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False, fontsize=7.5,
               handlelength=3, columnspacing=1.5)
    fig.savefig(OUT / "teaser_success_step.pdf")
    plt.close(fig)
    print("wrote teaser_success_step.pdf")


def law_matched():
    law = json.loads((P.TAB / "law.json").read_text())["rows"]
    # one colour and one marker per group (Okabe-Ito / Tol); shared state orange and separate states green, as elsewhere
    groups = [("old-u", ("old-u",), "Initial: easy puzzles", "#E69F00", "^"),
              ("old-r", ("old-r",), "Initial: related math", "#7570B3", "v"),
              ("u", ("u", "ub2", "unoclip", "ualt"), "Easy puzzles, shared", "#D55E00", "s"),
              ("uh", ("uh",), "Hard puzzles, shared", "#AA4499", "D"),
              ("usep", ("usep",), "Easy puzzles, separate", "#009E73", "o"),
              ("uhsep", ("uhsep",), "Hard puzzles, separate", "#56B4E9", "X")]
    fig = plt.figure(figsize=(6.6, 2.1))
    gs = fig.add_gridspec(1, 3, width_ratios=(1.15, 1, 1), wspace=0.32)
    ax = fig.add_subplot(gs[0])
    xs = np.linspace(0, 1.1, 50)
    ax.fill_between(xs, xs / 2, 2 * xs, color="#EEEEEE", zorder=0, label="factor of 2")
    ax.plot(xs, xs, color="#222222", lw=1.0, ls=(0, (5, 3)), zorder=1, label="measured = predicted")
    for key, arms, lab, col, mk in groups:
        pts = [(x["S"], x["R_ex1"]) for x in law if x["arm"] in arms]
        jit = (np.random.RandomState(0).rand(len(pts)) - 0.5) * 0.03 if key in ("usep", "uhsep") else 0
        ax.scatter(np.array([p[0] for p in pts]) + jit, [p[1] for p in pts], s=14, color=col,
                   marker=mk, edgecolor="white", linewidth=0.3, zorder=3, label=lab)
    ax.set_xlim(0, 1.1)
    ax.set_ylim(0, 1.45)
    ax.set_xlabel(r"predicted step ratio $\sqrt{s}$")
    ax.set_ylabel("measured block ratio")
    ax.set_title("Square-root law (all blocks)")
    ax.legend(loc="upper left", fontsize=5.5, handletextpad=0.3, borderpad=0.3, labelspacing=0.2, framealpha=0.9)
    shared = None
    for i, s in enumerate((2, 3)):
        ax = fig.add_subplot(gs[i + 1], sharey=shared)
        shared = shared or ax
        keys = ("h", "u", "hyoked")
        for k in keys:
            lines(ax, k, (s,), P.hard_succ, 64, 8)
        ax.axhline(P.BASE_HARD, color=S.BASE_COLOUR, ls=(0, (2, 2)), lw=1.2, zorder=1)
        ax.set_title(f"Matched step, {'first' if i == 0 else 'second'} seed")
        ax.set_xlim(1, 64)
        ax.set_ylim(0, 28)
        ax.set_xlabel("training round")
        if i == 0:
            ax.set_ylabel("hard-math success (%)")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
    short = {"h": "Hard math alone", "u": "Shared state (easy puzzles)", "hyoked": "Matched step"}
    hs = [Line2D([], [], color=S.colour(k), ls=S.ls(k), marker=S.marker(k), lw=1.8, ms=4, label=short[k])
          for k in ("h", "u", "hyoked")] + [base_handle()]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=4, frameon=False, fontsize=7,
               handlelength=2.5, columnspacing=1.0)
    fig.savefig(OUT / "law_matched_step.pdf")
    plt.close(fig)
    print("wrote law_matched_step.pdf")


def midway():
    """Initial study (seeds 0 and 1, 128 rounds): hard-math training success (8-round trailing mean) and the
    Adam-corrected cosine between companion and hard-math gradients (logged `adam.cos_comp_hard`: both gradients
    divided by sqrt(v_hat)+eps of the state before the step; per-round mean over steps with both gradients, then a
    16-round trailing mean)."""
    import statistics as st

    sty = {"hard": ("Hard math alone", S.colour("h"), S.ls("h"), S.marker("h")),
           "unrelated": ("+ unrelated companions (word puzzles)", S.colour("u"), S.ls("u"), S.marker("u")),
           "related": ("+ related companions (easy math)", S.colour("old-r"), "-", "v")}

    def rows(run):
        return [json.loads(l) for l in (MIDWAY / run / "rounds.jsonl").read_text().splitlines() if l.strip()]

    def trail(x, y, w):
        return np.array([np.nanmean(y[max(0, i - w + 1): i + 1]) for i in range(len(y))])

    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.15))
    for j, seed in enumerate((0, 1)):
        ax = axs[j]
        for comp in ("hard", "related", "unrelated"):
            rr = rows(f"{comp}-s{seed}-r128")
            x = np.array([r["round"] for r in rr])
            y = np.array([100 * r["hard_success"] for r in rr])
            lab, c, ls_, mk = sty[comp]
            ax.plot(x, trail(x, y, 8), color=c, ls=ls_, marker=mk, markevery=16, ms=3.5, lw=1.5)
        ax.set_title(f"Training success, seed {seed}", fontsize=8)
        ax.set_xlim(1, 128)
        ax.set_ylim(0, 40)
        ax.set_xticks([0, 32, 64, 96, 128])
        ax.set_xlabel("training round")
        if j == 0:
            ax.set_ylabel("hard-math success (%)")
        ax = axs[2 + j]
        ax.axhline(0, color="#888888", lw=0.8, zorder=1)
        for comp in ("related", "unrelated"):
            rr = rows(f"{comp}-s{seed}-r128")
            x, y = [], []
            for r in rr:
                vs = [(s.get("adam") or {}).get("cos_comp_hard") for s in (r.get("steps") or [])]
                vs = [v for v in vs if v is not None]
                x.append(r["round"])
                y.append(st.mean(vs) if vs else np.nan)
            lab, c, ls_, mk = sty[comp]
            ax.plot(x, trail(np.array(x), np.array(y, dtype=float), 16), color=c, ls=ls_, marker=mk, markevery=16,
                    ms=3.5, lw=1.5)
        ax.set_title(f"Corrected cosine, seed {seed}", fontsize=8)
        ax.set_xlim(1, 128)
        ax.set_ylim(-0.04, 0.04)
        ax.set_xticks([0, 32, 64, 96, 128])
        ax.set_xlabel("training round")
        if j == 0:
            ax.set_ylabel(r"$\cos(D^{-1}g_C,\,D^{-1}g_H)$")
    hs = [Line2D([], [], color=c, ls=ls_, marker=mk, lw=1.5, ms=3.5, label=lab) for lab, c, ls_, mk in sty.values()]
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=0.6)
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, fontsize=7.5,
               handlelength=3, columnspacing=1.5)
    fig.savefig(OUT / "midway_success_cosine.pdf")
    plt.close(fig)
    print("wrote midway_success_cosine.pdf")


# Easy puzzles trained alone, training success over rounds 33-48, mean of two seeds as reported by the author
# (2026-12-02). Only seed 2 (88.8%) is in this repository's results; the second seed's run is not.
PUZZLES_ALONE = 87.0


def repair():
    """Separate states, per seed (seeds 2-6): hard-math training success over rounds 33-48, hard-math step relative to
    hard math alone (summed U_hard over rounds 2-48), and easy-puzzle training success over rounds 33-48. Thin grey
    lines join one seed across setups; large markers are means over seeds."""
    R = P.runs()

    def win(key, s, f, lo, hi):
        r = R[(key, s)]["rounds"]
        v = [f(r[k]) for k in r if lo <= k <= hi]
        v = [x for x in v if x == x]
        return float(np.mean(v))

    def step(key, s):
        tot = lambda k: sum(R[(k, s)]["rounds"][r]["U_hard"] for r in R[(k, s)]["rounds"] if 2 <= r <= 48)
        return tot(key) / tot("h")

    seeds = P.SEEDS
    panels = [
        ("Hard-math success", "training success (%)", ("h", "u", "usep"),
         lambda k, s: win(k, s, P.hard_succ, 33, 48), None),
        ("Hard-math step", "step relative to alone", ("u", "usep"), step, 1.0),
        ("Easy-puzzle success", "training success (%)", ("u", "usep"),
         lambda k, s: win(k, s, P.comp_succ, 33, 48), PUZZLES_ALONE),
    ]
    xl = {"h": "alone", "u": "shared", "usep": "separate"}
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.05), gridspec_kw={"width_ratios": (1.3, 1, 1)})
    for ax, (title, ylab, keys, f, ref) in zip(axs, panels):
        vals = {k: [f(k, s) for s in seeds] for k in keys}
        xs = np.arange(len(keys))
        for i in range(len(seeds)):
            ax.plot(xs, [vals[k][i] for k in keys], color="#BBBBBB", lw=0.8, zorder=1)
        for x, k in zip(xs, keys):
            ax.scatter([x] * len(seeds), vals[k], s=12, color=S.colour(k), marker=S.marker(k), alpha=0.55, zorder=2,
                       edgecolor="none")
            m = float(np.mean(vals[k]))
            ax.scatter([x], [m], s=46, color=S.colour(k), marker=S.marker(k), edgecolor="black", linewidth=0.6,
                       zorder=3)
            ax.annotate(f"{m:.2f}" if m < 2 else f"{m:.1f}", (x, m), xytext=(7, 0), textcoords="offset points",
                        fontsize=7, va="center")
        if ref is not None:
            ax.axhline(ref, color="#555555", ls=(0, (3, 2)), lw=0.9, zorder=0)
            ax.text(-0.35, ref, " hard math alone" if ref == 1.0 else " puzzles alone", fontsize=6.5,
                    va="bottom", ha="left", color="#555555")
        ax.set_xticks(xs)
        ax.set_xticklabels([xl[k] for k in keys])
        ax.set_xlim(-0.4, len(keys) - 0.6 + 0.25)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.grid(axis="x", visible=False)
    axs[1].set_ylim(0, 1.25)
    axs[2].set_ylim(79, 90.5)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "repair_seeds.pdf")
    plt.close(fig)
    print("wrote repair_seeds.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    teaser()
    law_matched()
    midway()
    repair()
