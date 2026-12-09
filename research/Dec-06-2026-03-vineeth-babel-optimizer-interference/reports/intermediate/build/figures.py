"""Figures for the intermediate Phase A report (PNG 200 dpi + PDF). One colour per condition across all figures;
line style encodes the seed; the seed mean is the thick solid line."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import analysis as A  # noqa: E402

COND_COLOR = {"H": "#257de0", "HR": "#f47230", "HRsep": "#00b894"}
COND_LABEL = {"H": "math only", "HR": "math + puzzles (shared state)", "HRsep": "math + puzzles (separate states)"}
SEED_STYLE = {0: "--", 1: ":"}
OPT_NAME = {"sgd": "SGD with momentum", "adam": "Adam", "soap": "SOAP", "muon": "Muon"}
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
NODATA = "#f2f2f2"
N_ROUNDS = 128

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "lines.solid_capstyle": "round", "figure.dpi": 100,
    "pdf.fonttype": 42, "svg.hashsalt": "boi",
})


def save(fig, outdir: Path, name: str):
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{name}.png", dpi=200, bbox_inches="tight", metadata={"Software": None})
    fig.savefig(outdir / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return [f"{name}.png", f"{name}.pdf"]


def _legend_handles(conds, seeds=(0, 1), mean=True):
    h = [Line2D([], [], color=COND_COLOR[c], lw=2.4, label=COND_LABEL[c]) for c in conds]
    h += [Line2D([], [], color=INK2, lw=1.3, ls=SEED_STYLE[s], label=f"seed {s}") for s in seeds]
    if mean:
        h.append(Line2D([], [], color=INK2, lw=2.4, ls="-", label="seed mean (where both seeds exist)"))
    return h


def _missing_note(runs, opt, conds):
    miss = []
    for c in conds:
        for s in (0, 1):
            r = runs.get(f"A-{opt}-{c}-s{s}")
            if r is None:
                miss.append(f"{COND_LABEL[c]}, seed {s}: not started")
            elif r["last_valid_round"] == 0:
                miss.append(f"{COND_LABEL[c]}, seed {s}: no valid rounds")
    return miss


# ------------------------------------------------------------------------------------------ curves
def fig_curves(runs, opt, outdir):
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 7.0), sharex=True)
    extent = 0
    for ax, task, conds in ((axes[0], "math", ["H", "HR", "HRsep"]), (axes[1], "puzzle", ["HR", "HRsep"])):
        for c in conds:
            ser = {}
            for s in (0, 1):
                r = runs.get(f"A-{opt}-{c}-s{s}")
                if r is None or r["last_valid_round"] == 0:
                    continue
                y = A.series(r, task)
                if not y or any(v is None for v in y):
                    continue
                ser[s] = y
                x = list(range(1, len(y) + 1))
                extent = max(extent, len(y))
                ax.plot(x, [100 * v for v in y], color=COND_COLOR[c], lw=0.6, alpha=0.28, ls=SEED_STYLE[s])
                sm = A.preg.smooth(y, 8)
                ax.plot(x, [100 * v for v in sm], color=COND_COLOR[c], lw=1.3, ls=SEED_STYLE[s])
                ax.plot([x[-1]], [100 * sm[-1]], marker="|", ms=9, mew=1.6, color=COND_COLOR[c])
            if len(ser) == 2:
                n = min(len(ser[0]), len(ser[1]))
                m = [(ser[0][i] + ser[1][i]) / 2 for i in range(n)]
                ax.plot(range(1, n + 1), [100 * v for v in A.preg.smooth(m, 8)], color=COND_COLOR[c], lw=2.4)
        ax.set_ylabel(("math" if task == "math" else "puzzle") + " success per round (%)")
        ax.set_ylim(bottom=0)
    for ax in axes:
        if extent < N_ROUNDS:
            ax.axvspan(extent + 0.5, N_ROUNDS + 0.5, color=NODATA, zorder=0, lw=0)
        ax.set_xlim(0.5, N_ROUNDS + 0.5)
        ax.set_xticks([1, 16, 32, 48, 64, 80, 96, 112, 128])
    if extent < N_ROUNDS:
        for ax in axes:
            ax.text(extent + 2, 0.03, "no data yet", transform=ax.get_xaxis_transform(), color=INK2,
                    va="bottom", fontsize=8)
    axes[1].set_xlabel("training round (each round: 128 math answers sampled, then 4 updates)")
    axes[0].set_title(f"{OPT_NAME[opt]}: math success while training (thin: per round; thick: 8-round trailing mean)",
                      loc="left")
    axes[1].set_title(f"{OPT_NAME[opt]}: puzzle success while training (mixed conditions only)", loc="left")
    axes[0].legend(handles=_legend_handles(["H", "HR", "HRsep"]), loc="upper left", frameon=False, ncol=2)
    miss = _missing_note(runs, opt, ["H", "HR", "HRsep"])
    note = "Short vertical tick = last valid round of a run."
    if miss:
        note += " Missing: " + "; ".join(miss) + "."
    fig.text(0.0, -0.01, note, fontsize=7.5, color=INK2, wrap=True, ha="left", va="top")
    return save(fig, outdir, f"curves_{opt}")


# ------------------------------------------------------------------------------------------ paired effects
def fig_effects(rows, optimizers, outdir):
    fig, axes = plt.subplots(1, len(optimizers), figsize=(15.0, 4.6), sharey=True)
    hz_spec = {64: (-0.26, "#555555", "white", "rounds 1-64"), 96: (0.0, "#000000", "#000000", "rounds 1-96"),
               "common_max": (0.26, "#6a4ce2", "#6a4ce2", "all common rounds")}
    names = [c[0] for c in A.CONTRASTS]
    for ax, opt in zip(axes, optimizers):
        ax.axhline(0, color=INK2, lw=0.8)
        for i, name in enumerate(names):
            n_val = 0
            for hz, (dx, col, mfc, _) in hz_spec.items():
                x0 = i + dx
                sel = [r for r in rows if r["optimizer"] == opt and r["contrast"] == name and r["horizon"] == hz]
                for r in sel:
                    if r["seed"] == "mean" or r.get("effect") is None:
                        continue
                    n_val += 1
                    xs = x0 + (-0.05 if r["seed"] == 0 else 0.05)
                    lo, hi = r["ci95"]
                    ax.errorbar([xs], [r["effect"]], yerr=[[r["effect"] - lo], [hi - r["effect"]]],
                                fmt="o" if r["seed"] == 0 else "s", color=col, ms=5, mfc=mfc, lw=1.0, capsize=2)
                    if hz == "common_max":
                        ax.annotate(f"R={r['R']}", (xs, hi), xytext=(0, 3), textcoords="offset points",
                                    ha="center", fontsize=6.5, color=col)
                mr = [r for r in sel if r["seed"] == "mean" and r.get("effect") is not None]
                if mr:
                    ax.plot([x0 - 0.1, x0 + 0.1], [mr[0]["effect"]] * 2, color=col, lw=2.4)
                    if hz == "common_max":
                        ax.annotate(f"mean\nR={mr[0]['R']}", (x0 + 0.1, mr[0]["effect"]), xytext=(2, 0),
                                    textcoords="offset points", va="center", fontsize=6.5, color=col)
            if n_val == 0:
                ax.text(i, 0.03, "no paired\nruns yet", transform=ax.get_xaxis_transform(), ha="center",
                        va="bottom", fontsize=7, color=INK2)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(["interference\nshared\nminus alone", "intervention\nseparate\nminus shared",
                            "residual\nseparate\nminus alone"], fontsize=7.5)
        ax.set_xlim(-0.5, len(names) - 0.5)
        ax.set_title(OPT_NAME[opt], loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("mean paired difference in\nmath success per round (points)")
    h = []
    for hz, (_, col, mfc, lab) in hz_spec.items():
        h.append(Line2D([], [], color=col, marker="o", mfc=mfc, ls="", label=f"seed 0, {lab}"))
        h.append(Line2D([], [], color=col, marker="s", mfc=mfc, ls="", label=f"seed 1, {lab}"))
    h.append(Line2D([], [], color=INK2, lw=2.4, label="seed mean (both seeds, same rounds)"))
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.18))
    fig.suptitle("Paired effects on math success per round. Whiskers: 95% moving-block bootstrap over rounds within "
                 "one run pair (round-to-round noise only; two seeds). R = rounds used. Alone = math only; shared/separate = "
                 "math + puzzles with shared/separate optimizer states.", x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    return save(fig, outdir, "paired_effects")


# ------------------------------------------------------------------------------------------ held-out
def fig_heldout(runs, baseline, optimizers, outdir):
    fig, axes = plt.subplots(3, len(optimizers), figsize=(12.0, 8.0), sharex=True, sharey="row")
    specs = [("math_heldout", "pass1", "held-out math pass@1 (%)"),
             ("puzzle_heldout", "pass1", "held-out puzzle pass@1 (%)"),
             ("math_heldout", "truncation", "held-out math answers\ntruncated (%)")]
    for j, opt in enumerate(optimizers):
        for i, (st, fld, lab) in enumerate(specs):
            ax = axes[i, j]
            b = (baseline.get("sets", {}).get(st) or {}).get(fld)
            for c in ("H", "HR", "HRsep"):
                for s in (0, 1):
                    r = runs.get(f"A-{opt}-{c}-s{s}")
                    if r is None or not r["evals"]:
                        continue
                    xs = [0] + [e["round"] for e in r["evals"]]
                    ys = [b] + [(e["sets"].get(st) or {}).get(fld) for e in r["evals"]]
                    pts = [(x, 100 * y) for x, y in zip(xs, ys) if y is not None]
                    ax.plot(*zip(*pts), color=COND_COLOR[c], ls=SEED_STYLE[s], lw=1.3, marker="o", ms=3)
            if b is not None:
                ax.plot([0], [100 * b], marker="*", ms=10, color=INK, ls="", zorder=5)
            if i == 0:
                ax.set_title(OPT_NAME[opt], loc="left")
            if j == 0:
                ax.set_ylabel(lab)
            if i == 2:
                ax.set_xlabel("training round of evaluation")
            ax.set_xticks([0, 32, 64, 96, 128])
            ax.set_xlim(-4, 132)
    h = _legend_handles(["H", "HR", "HRsep"], mean=False)
    h.append(Line2D([], [], color=INK, marker="*", ms=10, ls="", label="before training (shared baseline)"))
    fig.legend(handles=h, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Held-out evaluation (64 items x 16 draws per task) after rounds 16, 32, ...", x=0.01, ha="left")
    fig.tight_layout()
    return save(fig, outdir, "heldout")


# ------------------------------------------------------------------------------------------ signal
def fig_signal(signal, runs, optimizers, outdir):
    fig, axes = plt.subplots(2, len(optimizers), figsize=(12.0, 5.8), sharex=True, sharey="row")
    for j, opt in enumerate(optimizers):
        for c in ("H", "HR", "HRsep"):
            for s in (0, 1):
                rid = f"A-{opt}-{c}-s{s}"
                rows = [r for r in signal.get(rid, []) if r["n_steps"] > 0]
                if not rows:
                    continue
                x = [(r["rounds"][0] + r["rounds"][1]) / 2 for r in rows]
                y0 = [100 * r["zero_math_frac"] if r["zero_math_frac"] is not None else None for r in rows]
                y1 = [100 * r["math_mixed_frac"] if r["math_mixed_frac"] is not None else None for r in rows]
                for ax, y in ((axes[0, j], y0), (axes[1, j], y1)):
                    pts = [(a, b) for a, b in zip(x, y) if b is not None]
                    if pts:
                        ax.plot(*zip(*pts), color=COND_COLOR[c], ls=SEED_STYLE[s], lw=1.3, marker="o", ms=3)
        # baseline expectation of the mixed-group fraction (same items, pre-training success rates)
        # same seed -> same math items in every condition, so every run of the optimizer contributes
        base = [r for rid, rows in signal.items() if rid.startswith(f"A-{opt}-") for r in rows
                if r.get("math_mixed_expected_baseline") is not None]
        if base:
            mx = sum(r["math_mixed_expected_baseline"] for r in base) / len(base)
            axes[1, j].axhline(100 * mx, color=INK2, lw=1.0, ls="-.")
        axes[0, j].set_title(OPT_NAME[opt], loc="left")
        axes[1, j].set_xlabel("training round (16-round blocks)")
        axes[1, j].set_xticks([0, 32, 64, 96, 128])
    axes[0, 0].set_ylabel("updates with no math\ngradient (% of steps)")
    axes[1, 0].set_ylabel("math groups with mixed\noutcomes (% of groups)")
    h = _legend_handles(["H", "HR", "HRsep"], mean=False)
    h.append(Line2D([], [], color=INK2, ls="-.", label="expected from pre-training success rates"))
    fig.legend(handles=h, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("Math learning signal: silent updates and informative groups", x=0.01, ha="left")
    fig.tight_layout()
    return save(fig, outdir, "signal")


# ------------------------------------------------------------------------------------------ mechanism
def fig_mechanism(mech, runs, optimizers, outdir):
    rows_spec = [("cos_HR", "cosine of math and puzzle\ngradients (raw)"),
                 ("pre_cos", "cosine after the optimizer's\npre-step transform"),
                 ("clipfreq", "steps with clipping (%)")]
    fig, axes = plt.subplots(3, len(optimizers), figsize=(12.0, 7.6), sharex=True)
    for j, opt in enumerate(optimizers):
        for c in ("H", "HR", "HRsep"):
            for s in (0, 1):
                rid = f"A-{opt}-{c}-s{s}"
                rows = mech.get(rid, [])
                if not rows:
                    continue
                x = [(r["rounds"][0] + r["rounds"][1]) / 2 for r in rows]
                for i, (k, _) in enumerate(rows_spec):
                    if k == "clipfreq":
                        key = "clipped_H_freq" if c == "HRsep" else "clipped_freq"
                        y = [100 * r[key] if r.get(key) is not None else None for r in rows]
                    else:
                        if c == "H":
                            continue
                        y = [r.get(k) for r in rows]
                    pts = [(a, b) for a, b in zip(x, y) if b is not None]
                    if pts:
                        axes[i, j].plot(*zip(*pts), color=COND_COLOR[c], ls=SEED_STYLE[s], lw=1.3, marker="o", ms=2.5)
        axes[0, j].set_title(OPT_NAME[opt], loc="left")
        for i in range(2):
            axes[i, j].axhline(0, color=INK2, lw=0.7)
        axes[2, j].set_xlabel("training round (8-round blocks)")
        axes[2, j].set_xticks([0, 32, 64, 96, 128])
        axes[2, j].set_ylim(-3, 103)
        if opt == "muon":
            axes[1, j].text(0.02, 0.97, "fallback (AdamW) tensors only", transform=axes[1, j].transAxes,
                            fontsize=7, color=INK2, va="top")
    for i, (_, lab) in enumerate(rows_spec):
        axes[i, 0].set_ylabel(lab)
    h = _legend_handles(["H", "HR", "HRsep"], mean=False)
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Gradient geometry and clipping, block means over 32 updates (cosines: steps where both tasks "
                 "have a gradient; y-scales differ between optimizers; clipping: joint clip for math only and shared state, "
                 "math clip for separate states)",
                 x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    return save(fig, outdir, "mechanism")


def fig_norm_ratio(ratios, optimizers, outdir):
    fig, axes = plt.subplots(1, len(optimizers), figsize=(12.0, 3.4), sharey=True)
    for ax, opt in zip(axes, optimizers):
        ax.axhline(1.0, color=INK2, lw=0.8)
        drew = False
        for c in ("HR", "HRsep"):
            for s in (0, 1):
                rr = ratios.get(f"{opt}|{c}|s{s}")
                if not rr or not rr.get("blocks"):
                    continue
                bl = rr["blocks"]
                x = [8 * b["block"] - 4 for b in bl]
                pts = [(a, b["ratio"]) for a, b in zip(x, bl) if b["ratio"] is not None]
                if pts:
                    drew = True
                    ax.plot(*zip(*pts), color=COND_COLOR[c], ls=SEED_STYLE[s], lw=1.3, marker="o", ms=3)
                if c == "HR" and any(b.get("sqrt_s") is not None for b in bl):
                    pts = [(a, b["sqrt_s"]) for a, b in zip(x, bl) if b.get("sqrt_s") is not None]
                    ax.plot(*zip(*pts), color=INK, ls=SEED_STYLE[s], lw=1.0, marker="x", ms=4)
        if not drew:
            msg = ("math update attributed on part\nof the weights only; not shown" if opt == "muon"
                   else "no paired math-only run\nwith valid steps yet")
            ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha="center", va="center", color=INK2, fontsize=8)
        ax.set_title(OPT_NAME[opt], loc="left")
        ax.set_xlabel("training round (8-round blocks)")
        ax.set_xticks([0, 32, 64, 96, 128])
        ax.set_xlim(0, 132)
    axes[0].set_ylabel("math update size relative\nto math only (sum of norms)")
    h = _legend_handles(["HR", "HRsep"], mean=False)
    h.append(Line2D([], [], color=INK, marker="x", ls="--", label="square root of math share s (Adam)"))
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Math update size in mixed training relative to the paired math-only run (1 = same size)",
                 x=0.01, ha="left")
    fig.tight_layout()
    return save(fig, outdir, "norm_ratio")


# ------------------------------------------------------------------------------------------ cost
def fig_cost(runs, opt, outdir):
    fig, ax = plt.subplots(1, 1, figsize=(7.0, 4.0))
    for c in ("H", "HR", "HRsep"):
        for s in (0, 1):
            r = runs.get(f"A-{opt}-{c}-s{s}")
            if r is None or r["last_valid_round"] == 0:
                continue
            tok = A.cumulative_tokens_before(r)
            y = A.series(r, "math")[:len(tok)]
            if not y:
                continue
            sm = A.preg.smooth(y, 8)
            ax.plot([t / 1e6 for t in tok], [100 * v for v in sm], color=COND_COLOR[c], ls=SEED_STYLE[s], lw=1.5)
    ax.set_xlabel("generated tokens consumed before the round, all tasks (millions)")
    ax.set_ylabel("math success per round (%),\n8-round trailing mean")
    ax.set_ylim(bottom=0)
    ax.set_title(f"{OPT_NAME[opt]}: math success against generation cost", loc="left")
    ax.legend(handles=_legend_handles(["H", "HR", "HRsep"], mean=False), frameon=False, loc="upper left")
    return save(fig, outdir, f"cost_tokens_{opt}")
