"""Figures of the report (reports/report.md), built from harvested files only.

  ~/.venvs/qis-analysis/bin/python reports/build/paper_figs.py            # all figures
  ~/.venvs/qis-analysis/bin/python reports/build/paper_figs.py fig04 fig15 # selected figures

Writes reports/figures/paper/figNN_<name>.png. Style (names, colours, sizes) comes from style.py.
Inputs: artifacts/results/ (rounds.jsonl, eval files, held-out re-evaluations), artifacts/sim/output.txt,
reports/old_runs/old_runs.json, reports/tables/{law,heldout,diagnostics}.json (themselves built from harvested files
by law.py, heldout.py and diagnostics.py)."""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
from analysis import load_runs  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "artifacts" / "results"
TAB = ROOT / "reports" / "tables"
OUT = ROOT / "reports" / "figures" / "paper"
SEEDS = (2, 3, 4, 5, 6)
BASE_HARD = 2.3  # base-model hard-math pass@1 (%), training and held-out sets, 32 x 16 attempts
_R = None


def runs():
    global _R
    if _R is None:
        _R = load_runs()
    return _R


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", name)


def series(run, f, last=None):
    rs = run["rounds"]
    ks = [k for k in sorted(rs) if last is None or k <= last]
    return np.array(ks), np.array([f(rs[k]) for k in ks], dtype=float)


def smooth(y, w=8):
    out = np.full_like(y, np.nan, dtype=float)
    for i in range(len(y)):
        seg = y[max(0, i - w + 1): i + 1]
        seg = seg[~np.isnan(seg)]
        out[i] = seg.mean() if len(seg) else np.nan
    return out


def seed_lines(ax, key, seeds, f, last=None, w=8, label=None, raw=False, scale=1.0):
    """Thin light line per seed, bold mean across seeds (smoothed with a trailing window of w rounds)."""
    R = runs()
    curves = []
    for s in seeds:
        if (key, s) not in R:
            continue
        x, y = series(R[(key, s)], f, last)
        y = y * scale
        ys = smooth(y, w) if w > 1 else y
        if raw:
            ax.plot(x, y, color=S.colour(key), lw=0.7, alpha=0.12, zorder=1)
        ax.plot(x, ys, color=S.colour(key), lw=1.1, alpha=0.38, ls="-", zorder=2)
        curves.append((x, ys))
    if not curves:
        return
    n = min(len(c[0]) for c in curves)
    x = curves[0][0][:n]
    m = np.nanmean(np.vstack([c[1][:n] for c in curves]), axis=0)
    ax.plot(x, m, color=S.colour(key), ls=S.ls(key), lw=3.0, zorder=3, marker=S.marker(key), markevery=8, ms=8,
            label=(label or S.name(key)) + (f" (mean of {len(curves)} seeds)" if len(curves) > 1 else f" (seed {seeds[0]})"))


def window(ax, lo, hi, text, y=0.97):
    ax.axvspan(lo - 0.5, hi + 0.5, color=S.WINDOW_COLOUR, zorder=0)
    ax.text((lo + hi) / 2, y, text, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=12,
            color="#555555")


def base_line(ax, v=BASE_HARD, text="base model"):
    ax.axhline(v, color=S.BASE_COLOUR, ls=(0, (2, 2)), lw=1.8, zorder=1, label=f"{text} ({v:.1f}%)")


def legend_below(ax, ncol=1, fig=None, handles=None, seeds_note=True):
    from matplotlib.lines import Line2D
    kw = dict(loc="upper center", ncol=ncol, frameon=False, fontsize=12.5)
    h, l = handles if handles else ax.get_legend_handles_labels()
    if seeds_note and any("seeds)" in x for x in l):
        h = list(h) + [Line2D([], [], color="#888888", lw=1.1, alpha=0.6)]
        l = list(l) + ["thin lines: individual seeds"]
    if fig is not None:
        fig.legend(h, l, bbox_to_anchor=(0.5, 0.0), **kw)
    else:
        ax.legend(h, l, bbox_to_anchor=(0.5, -0.16), **kw)


def plain_log(ax, axis="y"):
    from matplotlib.ticker import FuncFormatter
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


hard_succ = lambda r: 100 * r["hard"]["success"] if r.get("hard") else np.nan
comp_succ = lambda r: 100 * r["comp"]["success"] if r.get("comp") else np.nan


# ------------------------------------------------------------------------------------------------ figures
def fig01():
    """Mechanism schematic: one shared Adam divisor vs separate divisors (no data)."""
    fig, axs = plt.subplots(1, 2, figsize=(18, 7.5))
    for ax, shared in ((axs[0], True), (axs[1], False)):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        ax.set_title("One shared Adam state" if shared else "Separate Adam states, one per task", fontsize=16)
        box = lambda x, y, w, h, c, t, fs=14: (ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.15", fc=c, ec="#333333", lw=1.4)),
            ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs))
        box(0.3, 7.4, 4.1, 1.9, "#CFE3F2", "hard-math gradient\nsmall, arrives rarely")
        box(5.6, 7.4, 4.1, 1.9, "#F6D5C2", "puzzle gradient\nlarge, arrives often")
        if shared:
            box(1.6, 3.9, 6.8, 2.2, "#F2F2F2",
                "one running average of squared gradients:\nv ≈ v(hard) + v(puzzles), mostly puzzles")
            ax.annotate("", xy=(3.2, 6.15), xytext=(2.35, 7.35), arrowprops=dict(arrowstyle="-|>", lw=2))
            ax.annotate("", xy=(6.8, 6.15), xytext=(7.65, 7.35), arrowprops=dict(arrowstyle="-|>", lw=2.6))
            box(0.3, 0.2, 4.1, 2.9, "#CFE3F2", "hard step = m(hard) / √v\nshrinks to about\n√(hard share) of its\nsize when alone")
            box(5.6, 0.2, 4.1, 2.9, "#F6D5C2", "puzzle step =\nm(puzzles) / √v\nalmost unchanged")
            ax.annotate("", xy=(2.35, 3.25), xytext=(3.6, 3.85), arrowprops=dict(arrowstyle="-|>", lw=2))
            ax.annotate("", xy=(7.65, 3.25), xytext=(6.4, 3.85), arrowprops=dict(arrowstyle="-|>", lw=2))
        else:
            box(0.3, 3.9, 4.1, 2.2, "#F2F2F2", "average of squared\nhard gradients only")
            box(5.6, 3.9, 4.1, 2.2, "#F2F2F2", "average of squared\npuzzle gradients only")
            for x in (2.35, 7.65):
                ax.annotate("", xy=(x, 6.15), xytext=(x, 7.35), arrowprops=dict(arrowstyle="-|>", lw=2))
                ax.annotate("", xy=(x, 2.85), xytext=(x, 3.85), arrowprops=dict(arrowstyle="-|>", lw=2))
            box(0.3, 0.5, 4.1, 2.3, "#CFE3F2", "hard step\nsame size as\nwhen trained alone")
            box(5.6, 0.5, 4.1, 2.3, "#F6D5C2", "puzzle step\nsame size as\nwhen trained alone")
    save(fig, "fig01_mechanism")


def fig02():
    """Simulation: hard-task progress relative to the hard task alone, per optimizer variant."""
    txt = (ROOT / "artifacts" / "sim" / "output.txt").read_text().split("\n\nB.")[0]
    rows = {}
    for m in re.finditer(r"^\s+(\w+)\s+b2=([\d.]+)\s+hard progress\s+([\d.]+) \(sd ([\d.]+)\)", txt, re.M):
        rows[(m.group(1), m.group(2))] = (float(m.group(3)), float(m.group(4)))
    items = [("shared", "0.999", "One shared Adam state, gradient clipping"),
             ("shared_noclip", "0.999", "One shared state, no clipping"),
             ("alternate", "0.999", "One shared state, one task per step"),
             ("shared", "0.95", "One shared state, β2 = 0.95"),
             ("per_task_event", "0.999", "Separate states, each steps only\nwhen its task has a gradient"),
             ("energy_eq", "0.999", "One shared state, tasks rescaled\nto equal gradient size"),
             ("per_task", "0.999", "Separate Adam states")]
    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(items))[::-1]
    vals = [rows[(k, b)] for k, b, _ in items]
    cols = [S.colour("u") if k.startswith(("shared", "alternate")) else S.colour("usep") if k.startswith("per_task")
            else "#999999" for k, _, _ in items]
    ax.barh(y, [v[0] for v in vals], xerr=[v[1] for v in vals], color=cols, edgecolor="#333333", capsize=4, height=0.62)
    for yi, v in zip(y, vals):
        ax.text(v[0] + v[1] + 0.02, yi, f"{v[0]:.2f}", va="center", fontsize=13)
    ax.set_yticks(y, [t for _, _, t in items])
    ax.axvline(1.0, color="#333333", ls=(0, (4, 3)), lw=1.6)
    ax.text(1.0, -0.62, " hard task alone", fontsize=12, va="center")
    ax.set_xlim(0, 1.25)
    ax.set_ylim(-0.9, len(items) - 0.4)
    ax.set_xlabel("progress of the hard task, relative to the hard task alone")
    ax.set_title("Simulation with synthetic gradients (error bars: standard deviation over 12 seeds)", fontsize=13)
    ax.grid(axis="y", alpha=0)
    save(fig, "fig02_simulation")


def fig03():
    """Main-study logs (seed 1): measured hard step vs the √(hard share) prediction, per 8-round block."""
    seg = json.loads((ROOT / "reports" / "old_runs" / "old_runs.json").read_text())["segments"]
    fig, ax = plt.subplots(figsize=S.ONE)
    for run, key in (("u1", "old-u"), ("r1", "old-r")):
        b = np.arange(1, 17)
        R = [seg[f"B{i:02d}"]["runs"][run]["R_excl_round1"] for i in b]
        Sv = [seg[f"B{i:02d}"]["runs"][run]["S_cum"] for i in b]
        x = 8 * b - 4
        ax.plot(x, R, color=S.colour(key), marker=S.marker(key), lw=2.8, label=f"{S.name(key)}: measured")
        ax.plot(x, Sv, color=S.colour(key), ls=(0, (4, 3)), lw=2.2, label=f"{S.name(key)}: predicted √(hard share)")
    ax.set_ylim(0, 0.7)
    ax.set_xlim(0, 130)
    ax.set_xlabel("training round (centre of each 8-round block)")
    ax.set_ylabel("hard-math step relative to hard math alone")
    legend_below(ax, ncol=1)
    save(fig, "fig03_main_study_logs")


def fig05():
    fig, ax = plt.subplots(figsize=S.ONE)
    window(ax, 33, 48, "pre-set test window")
    for k in ("h", "usep", "u"):
        seed_lines(ax, k, SEEDS, hard_succ, last=48)
    base_line(ax)
    ax.set_xlim(1, 48)
    ax.set_ylim(0, 22)
    ax.set_xlabel("training round")
    ax.set_ylabel("hard-math training success (%)")
    legend_below(ax)
    save(fig, "fig05_core_success")


def fig06():
    fig, ax = plt.subplots(figsize=S.ONE)
    window(ax, 33, 48, "pre-set\nwindow")
    window(ax, 49, 64, "second\nwindow")
    ax.axvline(48.5, color="#999999", lw=1.4)
    for k in ("h", "usep", "u"):
        seed_lines(ax, k, (2, 3, 4), hard_succ, last=64)
    base_line(ax)
    ax.set_xlim(1, 64)
    ax.set_ylim(0, 28)
    ax.set_xlabel("training round")
    ax.set_ylabel("hard-math training success (%)")
    legend_below(ax)
    save(fig, "fig06_core_success_64")


def fig07():
    fig, ax = plt.subplots(figsize=S.ONE)
    for k in ("h", "usep", "u"):
        seed_lines(ax, k, SEEDS, lambda r: r["U_hard"] if r["round"] > 1 else np.nan, last=48, w=4)
    ax.set_xlim(1, 48)
    ax.set_ylim(0, None)
    ax.set_xlabel("training round")
    ax.set_ylabel("hard-math part of the update per round\n(L2 norm, summed over 4 steps)")
    ax.set_ylim(0, 0.14)
    legend_below(ax)
    save(fig, "fig07_hard_step")


def fig08():
    fig, ax = plt.subplots(figsize=S.ONE)
    sh = lambda r: 100 * r["share"]["cum"] if r["share"]["cum"] and r["share"]["cum"] > 0 else np.nan
    seed_lines(ax, "u", SEEDS, sh, last=48, w=1)
    seed_lines(ax, "uh", (2, 3), sh, last=48, w=1)
    ax.set_yscale("log")
    ax.set_ylim(0.1, 40)
    ax.set_xlim(1, 48)
    ax.set_xlabel("training round")
    ax.set_ylabel("hard-math share of the squared\ngradient entering Adam (%, log scale)")
    plain_log(ax)
    legend_below(ax)
    save(fig, "fig08_hard_share")


def fig21():
    law = json.loads((TAB / "law.json").read_text())["rows"]
    groups = [("old-u", ("old-u",)), ("old-r", ("old-r",)), ("u", ("u", "ub2", "unoclip", "ualt")), ("uh", ("uh",)),
              ("usep", ("usep",)), ("uhsep", ("uhsep",))]
    lab = {"u": "This study: easy puzzles, shared state", "uh": "This study: hard puzzles, shared state",
           "usep": "This study: easy puzzles, separate states (predicted 1)",
           "uhsep": "This study: hard puzzles, separate states (predicted 1)"}
    fig, ax = plt.subplots(figsize=(9, 7))
    xs = np.linspace(0, 1.1, 50)
    ax.fill_between(xs, xs / 2, 2 * xs, color="#EEEEEE", zorder=0, label="within a factor of 2 of the prediction")
    ax.plot(xs, xs, color="#222222", lw=1.8, ls=(0, (5, 3)), zorder=1, label="measured = predicted")
    for key, arms in groups:
        pts = [(x["S"], x["R_ex1"]) for x in law if x["arm"] in arms]
        jit = (np.random.RandomState(0).rand(len(pts)) - 0.5) * 0.03 if key in ("usep", "uhsep") else 0
        ax.scatter(np.array([p[0] for p in pts]) + jit, [p[1] for p in pts], s=46, color=S.colour(key),
                   marker=S.marker(key), edgecolor="white", linewidth=0.6, zorder=3, label=lab.get(key, S.name(key)))
    ax.set_xlim(0, 1.1)
    ax.set_ylim(0, 1.45)
    ax.set_xlabel("predicted hard step: √(hard-math share of squared gradient)")
    ax.set_ylabel("measured hard step relative to hard math alone")
    ax.legend(loc="upper left", fontsize=11.5)
    save(fig, "fig21_law")


def fig09():
    R = runs()
    fig, ax = plt.subplots(figsize=S.ONE)

    def med_norm(kind):
        def f(r):
            v = sorted(st[kind]["norm_pre"] for st in r["steps"] if st[kind].get("arrived"))
            return v[len(v) // 2] if v else np.nan
        return f

    for key, kind, label, col, lsty in (("u", "comp", "Easy-puzzle gradient", S.colour("u"), "--"),
                                         ("uh", "comp", "Hard-puzzle gradient", S.colour("uh"), "--"),
                                         ("u", "hard", "Hard-math gradient", S.colour("h"), "-")):
        seeds = SEEDS if key == "u" else (2, 3)
        curves = []
        for s in seeds:
            x, y = series(R[(key, s)], med_norm(kind), 48)
            ys = smooth(y, 8)
            ax.plot(x, ys, color=col, lw=1.0, alpha=0.35)
            curves.append(ys)
        ax.plot(x, np.nanmean(np.vstack(curves), axis=0), color=col, ls=lsty, lw=3,
                label=f"{label} (mean of {len(seeds)} seeds)")
    ax.axhline(1.0, color="#333333", ls=":", lw=1.6)
    ax.text(47.5, 1.03, "clipping threshold", ha="right", va="bottom", fontsize=12, color="#333333")
    ax.set_ylim(0, 4.6)
    ax.set_xlim(1, 48)
    ax.set_title("Shared-state runs (hard math from the easy-puzzle runs, 5 seeds)", fontsize=13)
    ax.set_xlabel("training round")
    ax.set_ylabel("gradient norm before clipping\n(median over steps with a gradient)")
    legend_below(ax)
    save(fig, "fig09_gradient_size")


def fig10():
    fig, axs = plt.subplots(1, 2, figsize=S.TWO, sharey=True)
    for ax, s in ((axs[0], 2), (axs[1], 3)):
        window(ax, 33, 48, "pre-set\nwindow")
        keys = ("h", "u", "hyoked", "hyoked2") if s == 2 else ("h", "u", "hyoked")
        for k in keys:
            seed_lines(ax, k, (s,), hard_succ, last=64)
        base_line(ax)
        ax.set_title(f"seed {s}")
        ax.set_xlim(1, 64)
        ax.set_xlabel("training round")
    axs[0].set_ylim(0, 28)
    axs[0].set_ylabel("hard-math training success (%)")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=S.colour(k), ls=S.ls(k), marker=S.marker(k), lw=3, ms=8, label=S.name(k))
          for k in ("h", "u", "hyoked", "hyoked2")] + [Line2D([], [], color=S.BASE_COLOUR, ls=(0, (2, 2)), lw=1.8,
                                                          label="base model (2.3%)")]
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 0.06), ncol=2, frameon=False, fontsize=12.5)
    save(fig, "fig10_lr_cut")


def fig11():
    R = runs()
    fig, ax = plt.subplots(figsize=S.ONE)
    ax.axhspan(0.85, 1.15, color="#E5F2E5", zorder=0, label="pre-set validity band (±15%)")
    for k, s in (("hyoked", 2), ("hyoked2", 2), ("hyoked", 3)):
        y, u = R[(k, s)]["rounds"], R[("u", s)]["rounds"]
        ratio = [sum(y[r]["U_hard"] for r in range(8 * b + 1, 8 * b + 9)) /
                 sum(u[r]["U_hard"] for r in range(8 * b + 1, 8 * b + 9)) for b in range(8)]
        lab = {("hyoked", 2): "first run, seed 2", ("hyoked2", 2): "corrected rerun, seed 2", ("hyoked", 3): "seed 3"}[(k, s)]
        ax.plot(np.arange(1, 9), ratio, color=S.colour(k), ls=S.ls(k) if s == 2 else "-", marker=S.marker(k),
                ms=9, label=lab, alpha=1 if s == 2 else 0.7)
    ax.annotate("first run: 0.72\n(fewer steps with a hard\ngradient: 7 instead of 9)", xy=(5, 0.72), xytext=(5.6, 0.6), fontsize=12,
                arrowprops=dict(arrowstyle="->"))
    ax.annotate("rerun overshoots: 1.21", xy=(5, 1.21), xytext=(5.6, 1.33), fontsize=12, arrowprops=dict(arrowstyle="->"))
    ax.set_ylim(0.5, 1.45)
    ax.set_xlabel("8-round block")
    ax.set_ylabel("hard step of the learning-rate-cut run\nrelative to the shared-state run")
    ax.legend(loc="lower left")
    save(fig, "fig11_lr_cut_validity")


def fig12():
    D2 = json.loads((TAB / "diagnostics.json").read_text())["D2"]
    summ = json.loads((TAB / "blocks.json").read_text())["summary"]
    pts = [("h", 1.0), ("hlr05", D2["hlr05-s2"]["ratio"]), ("hlr2", D2["hlr2-s2"]["ratio"]),
           ("hevent", D2["hevent-s2"]["ratio"]), ("hyoked", D2["hyoked-s2"]["ratio"]),
           ("hyoked2", D2["hyoked2-s2"]["ratio"]), ("u", D2["u-s2"]["ratio"])]
    fig, ax = plt.subplots(figsize=(10, 6))
    for k, x in pts:
        y = summ[f"{k}-s2"]["success_33_48"]
        ax.scatter([x], [y], s=150, color=S.colour(k), marker=S.marker(k), edgecolor="#222222", zorder=3,
                   label=S.name(k))
    base_line(ax)
    ax.set_xscale("log")
    ax.set_xticks([0.2, 0.3, 0.5, 1, 2], ["0.2", "0.3", "0.5", "1", "2"])
    ax.set_xlim(0.15, 3)
    ax.set_ylim(0, 12)
    ax.set_title("Seed 2, one run per setup", fontsize=13)
    ax.set_xlabel("hard-math step on steps with a hard gradient,\nrelative to hard math alone (log scale)")
    ax.set_ylabel("hard-math training success,\nrounds 33–48 (%)")
    legend_below(ax, ncol=2)
    save(fig, "fig12_dose_response")


def fig13():
    fig, axs = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for k, seeds, lab in (("u", SEEDS, "with hard math, one shared Adam state"),
                          ("usep", SEEDS, "with hard math, separate Adam states"), ("peasy", (2,), "puzzles alone")):
        seed_lines(axs[0], k, seeds, comp_succ, last=48, label=lab)
    for k, seeds, lab in (("uh", (2, 3), "with hard math, one shared Adam state"),
                          ("uhsep", (2, 3), "with hard math, separate Adam states"), ("phard", (2,), "puzzles alone")):
        seed_lines(axs[1], k, seeds, comp_succ, last=48, label=lab)
    axs[0].set_title("easy word puzzles")
    axs[1].set_title("hard word puzzles")
    for ax in axs:
        ax.set_xlim(1, 48)
        ax.set_xlabel("training round")
        legend_below(ax)
    axs[0].set_ylim(0, 100)
    axs[0].set_ylabel("puzzle training success (%)")
    save(fig, "fig13_puzzle_success")


def fig17():
    fig, ax = plt.subplots(figsize=S.ONE)
    window(ax, 33, 48, "pre-set test window")
    for k in ("h", "uhsep", "uh"):
        seed_lines(ax, k, (2, 3), hard_succ, last=48)
    base_line(ax)
    ax.set_xlim(1, 48)
    ax.set_ylim(0, 22)
    ax.set_xlabel("training round")
    ax.set_ylabel("hard-math training success (%)")
    legend_below(ax)
    save(fig, "fig17_hard_puzzles")


def _dotplot(ax, rows, ylab=None):
    for i, (label, d, col, mk) in enumerate(rows):
        x0 = i
        ps = d["per_seed"]
        jit = np.linspace(-0.12, 0.12, len(ps))
        ax.scatter(x0 + jit, ps, s=70, color=col, marker=mk, alpha=0.55, edgecolor="none", zorder=2)
        ax.errorbar([x0 + 0.28], [d["mean"]], yerr=[[d["mean"] - d["lo"]], [d["hi"] - d["mean"]]], fmt="o",
                    color=col, ms=11, capsize=7, lw=2.6, zorder=3, markeredgecolor="#222222")
        ax.text(x0 + 0.38, d["mean"], f"{d['mean']:+.1f}", va="center", fontsize=13)
    ax.axhline(0, color="#333333", lw=1.4)
    ax.set_xticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(-0.5, len(rows) - 0.3)
    if ylab:
        ax.set_ylabel(ylab)


def fig22():
    H = json.loads((TAB / "heldout.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=S.TWO, sharey=True)
    for ax, key, title in ((axs[0], "hard_train_final", "problems trained on (32 × 32 attempts)"),
                           (axs[1], "hard_heldout_final", "held-out problems (32 × 64 attempts)")):
        rows = [("hard math alone\nminus shared state", H[key]["h-u"], S.colour("h"), "o"),
                ("separate states\nminus shared state", H[key]["usep-u"], S.colour("usep"), "^")]
        _dotplot(ax, rows, "difference in pass@1 (percentage points)" if ax is axs[0] else None)
        ax.set_title(title)
    axs[0].set_ylim(-14, 19)
    fig.suptitle("Final weights (round 64 for seeds 2–4, 48 for seeds 5–6), hard math + easy puzzles\n"
                 "faint: seeds; error bars: 95% interval over problems",
                 fontsize=13.5, y=1.02)
    save(fig, "fig22_final_weights")


def fig23():
    fig, ax = plt.subplots(figsize=S.ONE)
    R = runs()
    for k in ("h", "usep", "u"):
        per = {}
        for s in SEEDS:
            if (k, s) not in R:
                continue
            ev = R[(k, s)]["evals"]
            pts = sorted((r, 100 * e["sets"]["hard_heldout"]["pass@k"]["1"]) for r, e in ev.items()
                         if "hard_heldout" in e["sets"])
            ax.plot(*zip(*pts), color=S.colour(k), lw=1.0, alpha=0.35)
            for r, v in pts:
                per.setdefault(r, []).append(v)
        xs = sorted(per)
        ax.plot(xs, [np.mean(per[x]) for x in xs], color=S.colour(k), ls=S.ls(k), marker=S.marker(k), lw=3, ms=8,
                label=f"{S.name(k)} (mean of seeds 2–6; 2–4 after round 48)")
    base_line(ax)
    ax.set_xlim(0, 66)
    ax.set_ylim(0, 12)
    ax.set_xlabel("training round")
    ax.set_ylabel("held-out hard-math pass@1 (%)\n(32 problems × 8 attempts)")
    legend_below(ax)
    save(fig, "fig23_heldout_over_training")


def fig14():
    R = runs()
    fig, axs = plt.subplots(1, 2, figsize=S.TWO)
    for i, k in enumerate(("h", "u", "usep")):
        L, T = [], []
        for s in SEEDS:
            rs = R[(k, s)]["rounds"]
            ks = range(33, 49)
            L.append(np.mean([rs[r]["hard"]["tok_mean"] for r in ks]))
            T.append(100 * sum(rs[r]["hard"]["truncated"] for r in ks) / sum(rs[r]["hard"]["attempts"] for r in ks))
        for ax, v in ((axs[0], L), (axs[1], T)):
            ax.bar(i, np.mean(v), color=S.colour(k), alpha=0.35, edgecolor=S.colour(k), lw=2, width=0.6)
            ax.scatter(i + np.linspace(-0.15, 0.15, len(v)), v, s=70, color=S.colour(k), marker=S.marker(k), zorder=3,
                       edgecolor="#222222")
    names = ["hard math\nalone", "shared\nstate", "separate\nstates"]
    for ax in axs:
        ax.set_xticks(range(3), names)
        ax.grid(axis="x", alpha=0)
    axs[0].set_ylabel("mean hard-math answer length (tokens)")
    axs[1].set_ylabel("hard-math answers cut off at\n8,192 tokens (%)")
    axs[0].set_ylim(0, 5200)
    pass
    axs[0].set_title("answer length, rounds 33–48\n(bars: mean of seeds 2–6; points: seeds)", fontsize=13)
    axs[1].set_title("truncated answers, rounds 33–48\n(easy-puzzle runs; hard math alone for reference)", fontsize=13)
    axs[1].set_ylim(-0.6, 25)
    save(fig, "fig14_length_truncation")


def fig15():
    R = runs()
    s = 3
    cnt = {}
    for k in ("h", "usep"):
        for r in range(1, 49):
            for g in R[(k, s)]["rounds"][r]["groups"]:
                if g["kind"] == "hard":
                    cnt[g["id"]] = cnt.get(g["id"], 0) + g["correct"]
    top = sorted(cnt, key=lambda i: -cnt[i])[:6]
    fig, axs = plt.subplots(2, 3, figsize=(16, 9), sharex=True, sharey=True)
    for ax, pid in zip(axs.ravel(), top):
        for k in ("h", "usep", "u"):
            pts = [(r, g["correct"]) for r in range(1, 49) for g in R[(k, s)]["rounds"][r]["groups"] if g["id"] == pid]
            ax.plot(*zip(*pts), color=S.colour(k), ls=S.ls(k), marker=S.marker(k), ms=8, lw=2.4, label=S.name(k))
        ax.set_title(f"problem {pid.split('-')[1]}", fontsize=15)
        ax.set_ylim(-0.5, 16.5)
        ax.set_yticks([0, 4, 8, 12, 16])
    for ax in axs[1]:
        ax.set_xlabel("training round")
    for ax in axs[:, 0]:
        ax.set_ylabel("correct answers of 16")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.suptitle("Seed 3: the six problems with most correct answers under hard math alone and separate states\n"
                 "(each problem is visited once in every 8 rounds; 16 answers per visit)",
                 fontsize=15)
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=13, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig15_per_problem")


def fig16():
    R = runs()
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw=dict(wspace=0.32))
    pid = "omni-2215"
    for k in ("h", "usep", "u"):
        pts = [(r, g["correct"]) for r in range(1, 65) for g in R[(k, 4)]["rounds"][r]["groups"] if g["id"] == pid]
        axs[0].plot(*zip(*pts), color=S.colour(k), ls=S.ls(k), marker=S.marker(k), ms=9, label=S.name(k))
    for r in (29, 47):
        axs[0].axvline(r, color="#B2182B", lw=1.6, ls=":")
    for r in (29, 47):
        axs[0].text(r + 0.6, 16.2, "spike", color="#B2182B", fontsize=12, va="top")
    axs[0].set_ylim(0, 16.5)
    axs[0].set_xlim(0, 66)
    axs[0].set_xlabel("training round")
    axs[0].set_ylabel("correct answers of 16 on the problem")
    axs[0].set_title("seed 4, problem 2215 (spikes occurred in\nthe separate-state run)", fontsize=14)
    legend_below(axs[0])
    x, y = [], []
    for r in range(1, 65):
        for st in R[("usep", 4)]["rounds"][r]["steps"]:
            if st["hard"].get("arrived"):
                x.append(r + (st["k"] - 1) / 4)
                y.append(st["hard"]["norm_pre"])
    axs[1].scatter(x, y, s=22, color=S.colour("usep"), alpha=0.7)
    axs[1].axhline(1.0, color="#333333", ls=":", lw=1.6)
    axs[1].text(1, 1.15, "clipping threshold", fontsize=12)
    axs[1].set_yscale("log")
    axs[1].set_xlabel("training round")
    axs[1].set_ylabel("hard-math gradient norm\nbefore clipping (log scale)")
    plain_log(axs[1])
    axs[1].set_title("separate states, seed 4: two large spikes")
    for r, v, dx in ((29, 26.4, -22), (47, 28.3, -4)):
        axs[1].annotate(f"round {r}: {v}", xy=(r + 0.25, v), xytext=(r + dx, v * 2.2), fontsize=12,
                        arrowprops=dict(arrowstyle="->"))
    axs[1].set_ylim(0.05, 200)
    save(fig, "fig16_seed4")


def fig18():
    law = json.loads((TAB / "law.json").read_text())["rows"]
    fig, ax = plt.subplots(figsize=S.ONE)
    for arm, lab in (("u", "β2 = 0.999 (standard)"), ("ub2", "β2 = 0.95 (shorter memory)")):
        rows = [x for x in law if x["arm"] == arm and x["seed"] == 2][:6]
        key = "u" if arm == "u" else "ub2"
        ax.plot([x["block"] for x in rows], [x["R_ex1"] for x in rows], color=S.colour(key), ls=S.ls(key),
                marker=S.marker(key), ms=9, label=f"Shared state, {lab}")
    ax.set_ylim(0, 1)
    ax.axhline(1, color="#333333", lw=1.2, ls=":")
    ax.text(6, 0.98, "same step as hard math alone (no cut)", ha="right", va="top", fontsize=12)
    ax.set_xlabel("8-round block (seed 2)")
    ax.set_ylabel("hard-math step relative to\nhard math alone with the same β2")
    legend_below(ax)
    save(fig, "fig18_beta2")


def fig19():
    fig, axs = plt.subplots(1, 2, figsize=S.TWO)
    for k in ("h", "hevent"):
        seed_lines(axs[0], k, (2,), lambda r: r["weights"]["dist_base"], last=48, w=1)
        seed_lines(axs[1], k, (2,), hard_succ, last=48)
    axs[0].set_ylabel("distance of the weights from\nthe base model (L2 norm)")
    axs[1].set_ylabel("hard-math training success (%)")
    axs[0].set_title("distance from the base model: about 30% smaller")
    axs[1].set_title("hard-math success, rounds 33–48: 8.5% vs 9.7%")
    for ax in axs:
        ax.set_xlabel("training round")
        ax.set_xlim(1, 48)
        ax.set_ylim(0, None)
    base_line(axs[1])
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    legend_below(axs[0], ncol=2, fig=fig)
    axs[1].set_ylim(0, 16)
    save(fig, "fig19_skip_zero_gradient")


def fig20():
    B = json.loads((TAB / "blocks.json").read_text())["blocks"]
    R = runs()
    u, h = R[("u", 2)]["rounds"], R[("h", 2)]["rounds"]
    ref = [sum(u[k]["U_hard"] for k in range(lo, hi + 1)) / sum(h[k]["U_hard"] for k in range(lo, hi + 1))
           for lo, hi in ((1, 8), (9, 12))]
    data = [("u", ref), ("unoclip", [x["R"] for x in B["unoclip-s2-short"]]), ("ualt", [x["R"] for x in B["ualt-s2-short"]])]
    fig, ax = plt.subplots(figsize=(10, 5.8))
    w = 0.26
    for i, (k, v) in enumerate(data):
        xs = np.arange(2) + (i - 1) * w
        ax.bar(xs, v, width=w, color=S.colour(k), edgecolor="#222222", label=S.name(k).replace("Hard math + easy puzzles, ", ""))
        for x, y in zip(xs, v):
            ax.text(x, y + 0.012, f"{y:.2f}", ha="center", fontsize=12)
    ax.axhline(0.5, color="#333333", ls=(0, (4, 3)), lw=1.6)
    ax.text(1.42, 0.51, "pre-set test passes at ≤ 0.5", ha="right", fontsize=12)
    ax.set_xticks([0, 1], ["rounds 1–8", "rounds 9–12"])
    ax.set_ylim(0, 0.6)
    ax.set_ylabel("hard-math step relative to hard math alone")
    ax.grid(axis="x", alpha=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, frameon=False,
              title="hard math + easy puzzles:", title_fontsize=12.5)
    save(fig, "fig20_clip_and_alternation")


def fig04():
    e = json.loads((RES / "s01-base-eval" / "eval_r000.json").read_text())["sets"]
    items = [("hard_train", "hard math,\ntraining\nproblems"), ("hard_heldout", "hard math,\nheld-out\nproblems"),
             ("hardpz_heldout", "hard word\npuzzles,\nheld-out"), ("easy_heldout", "easy word\npuzzles,\nheld-out"),
             ("math500", "MATH-500\nsubset")]
    fig, ax = plt.subplots(figsize=(11, 6))
    v = [100 * e[k]["pass@k"]["1"] for k, _ in items]
    ax.bar(range(len(items)), v, color="#999999", edgecolor="#222222", width=0.6)
    for i, (k, _) in enumerate(items):
        ax.text(i, v[i] + 1.2, f"{v[i]:.1f}%\n({e[k]['n_items']} × {e[k]['attempts']})", ha="center", fontsize=12)
    ax.set_xticks(range(len(items)), [t for _, t in items])
    ax.set_ylim(0, 100)
    ax.set_ylabel("base-model pass@1 (%)")
    ax.set_title("Base model before training (in brackets: problems × attempts per problem)", fontsize=13)
    ax.grid(axis="x", alpha=0)
    save(fig, "fig04_base_model")


def fig24():
    H = json.loads((TAB / "heldout.json").read_text())["hardpz_companion"]
    rows_by = {}
    for f in sorted(RES.glob("s01-hx-hpz/*/eval_r048.json")):
        e = json.loads(f.read_text())
        for st, v in e["sets"].items():
            rows_by.setdefault(st, {})[f.parent.name] = 100 * sum(v["per_problem_correct"].values()) / (v["attempts"] * v["n_items"])
    fig, axs = plt.subplots(1, 2, figsize=S.TWO, sharey=True)
    for ax, st, title in ((axs[0], "hard_train", "problems trained on (32 × 32 attempts)"),
                          (axs[1], "hard_heldout", "held-out problems (32 × 64 attempts)")):
        per = [rows_by[st][f"s01-uhsep-s{s}_r048"] - rows_by[st][f"s01-uh-s{s}_r048"] for s in (2, 3)]
        d = dict(H[st], per_seed=per)
        _dotplot(ax, [("separate states\nminus shared state", d, S.colour("uhsep"), "v")],
                 "difference in pass@1 (percentage points)" if ax is axs[0] else None)
        ax.set_title(title)
    axs[0].set_ylim(-5, 16)
    fig.suptitle("Round-48 weights, hard math + hard puzzles, seeds 2–3 (faint: seeds; error bars: 95% interval over problems)",
                 fontsize=13.5, y=1.02)
    save(fig, "fig24_hard_puzzles_final_weights")


FIGS = {f.__name__: f for f in (fig01, fig02, fig03, fig04, fig05, fig06, fig07, fig08, fig09, fig10, fig11, fig12, fig13, fig14, fig15, fig16, fig17, fig18, fig19, fig20, fig21, fig22, fig23, fig24)}

if __name__ == "__main__":
    S.apply()
    names = sys.argv[1:] or list(FIGS)
    for n in names:
        FIGS[n]()
