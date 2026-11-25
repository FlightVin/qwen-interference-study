"""Figures for Appendices E–H (the follow-up study, `Nov-23-2026-02-vineeth-modal-interference-r128`), owner
instruction of 2026-11-25. Reads that study's tables read-only (reports/tables/d3_r*.json, hg.json) and writes
reports/figures/appx-*.png here. Usage: python appx_figs.py (needs numpy, matplotlib).

One idea per figure; setup names as in the text; a dotted line at round 64 where the follow-up starts.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

style.apply()
plt.rcParams.update({"font.size": 16, "axes.labelsize": 17, "axes.titlesize": 17, "xtick.labelsize": 15,
                     "ytick.labelsize": 15, "legend.fontsize": 15})
S02 = HERE.parents[2] / "Nov-23-2026-02-vineeth-modal-interference-r128" / "reports" / "tables"
FIG = HERE.parent / "figures"
SIZE = (12, 6.5)
NAMES = {"h": "hard math alone", "u": "shared state", "usep": "separate states", "rescue": "rescue"}
COL = {"h": style.colour("h"), "u": style.colour("u"), "usep": style.colour("usep"), "rescue": "#CC79A7"}
MK = {"h": "o", "u": "s", "usep": "^", "rescue": "*"}
SEED_LS = {2: "-", 3: "--"}
X = np.arange(16) * 8 + 4.5           # block centres, rounds 1-128


def d3(r):
    return json.loads((S02 / f"d3_r{r:03d}.json").read_text())


def hg():
    return json.loads((S02 / "hg.json").read_text())


def start_line(ax, label=True):
    ax.axvline(64.5, color="#555555", lw=1.6, ls=":")
    if label:
        lo, hi = ax.get_ylim()
        ax.text(65.5, lo + 0.03 * (hi - lo), "follow-up starts\n(round 64)", fontsize=14, color="#444444",
                va="bottom")


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


def gap_points(ax, x, c, first, dx=0.12):
    lo, hi = c["rule"]["ci95"]
    ax.errorbar(x, c["delta"], yerr=[[c["delta"] - lo], [hi - c["delta"]]], fmt="o", color="#111111", ms=12,
                capsize=10, lw=2.8, label="mean of two seeds, with the general 95% interval" if first else None)
    for s, m, sg in ((2, "s", -1), (3, "^", 1)):
        ax.plot(x + sg * dx, c["per_seed"][f"s{s}"], m, color="#7A7A7A", ms=11, label=f"seed {s}" if first else None)


def fig_e1():
    c = d3(64)["comparisons"]
    keys = [("slowdown (h - u)", "hard math alone\nminus shared state"),
            ("repair (usep - u)", "separate states\nminus shared state"),
            ("secondary (usep - h)", "separate states\nminus hard math alone")]
    fig, ax = plt.subplots(figsize=SIZE)
    for i, (k, _) in enumerate(keys):
        gap_points(ax, i, c[k], i == 0)
    ax.axhline(0, color="#333333", lw=1.3)
    ax.set_xticks(range(3), [lab for _, lab in keys])
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylabel("Difference in held-out pass@1 (points)")
    ax.set_title("Round 64: held-out differences on 301 problems")
    ax.legend(loc="upper right")
    save(fig, "appx-e-heldout-r64.png")


def fig_heldout_rounds(key, title, fname):
    fig, ax = plt.subplots(figsize=SIZE)
    for i, r in enumerate((64, 96, 128)):
        gap_points(ax, r, d3(r)["comparisons"][key], i == 0, dx=2.5)
    ax.axhline(0, color="#333333", lw=1.3)
    ax.set_xticks([64, 96, 128])
    ax.set_xlim(54, 138)
    ax.set_xlabel("Training round of the evaluated weights")
    ax.set_ylabel("Difference in held-out pass@1 (points)")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=14)
    save(fig, fname)


def fig_success(seed):
    b = hg()["block_success"]
    fig, ax = plt.subplots(figsize=SIZE)
    for k in ("h", "u", "usep"):
        ax.plot(X, b[f"{k}-s{seed}"], color=COL[k], marker=MK[k], ls=style.ls(k), label=NAMES[k])
    ax.set_xlim(0, 130)
    ax.set_xlabel("Training round (centre of 8-round block)")
    ax.set_ylabel("Hard-math training success (%)")
    ax.set_title(f"Seed {seed}: hard-math success on the training problems")
    ax.legend(loc="upper left")
    start_line(ax)
    save(fig, f"appx-f-train-success-s{seed}.png")


def fig_gap():
    b = hg()["block_success"]
    fig, ax = plt.subplots(figsize=SIZE)
    for s in (2, 3):
        g = np.array(b[f"h-s{s}"]) - np.array(b[f"u-s{s}"])
        ax.plot(X, g, color=COL["u"], ls=SEED_LS[s], marker="s" if s == 2 else "^", label=f"seed {s}")
    ax.axhline(0, color="#333333", lw=1.3)
    ax.set_xlim(0, 130)
    ax.set_xlabel("Training round (centre of 8-round block)")
    ax.set_ylabel("Hard math alone minus shared state\n(training success, points)")
    ax.set_title("The training-set slowdown, rounds 1–128")
    ax.legend(loc="upper left")
    start_line(ax)
    save(fig, "appx-f-train-gap.png")


def fig_step_shared():
    sr = hg()["step_ratio"]
    fig, ax = plt.subplots(figsize=SIZE)
    for k in ("usep", "u"):
        for s in (2, 3):
            ax.plot(X, sr[f"{k}-s{s}"], color=COL[k], ls=SEED_LS[s], marker=MK[k], label=f"{NAMES[k]}, seed {s}")
    ax.axhline(1, color="#333333", lw=1.3)
    ax.set_ylim(0, 1.7)
    ax.set_xlim(0, 130)
    ax.set_xlabel("Training round (centre of 8-round block)")
    ax.set_ylabel("Hard-math step as a fraction\nof the step of hard math alone")
    ax.set_title("The shared state keeps its step cut through round 128")
    ax.legend(loc="upper left", ncol=2, fontsize=14)
    start_line(ax)
    save(fig, "appx-f-step.png")


def fig_trunc():
    fig, ax = plt.subplots(figsize=SIZE)
    rounds = [64, 96, 128]
    for k in ("h", "u", "usep"):
        for s in (2, 3):
            y = [100 * d3(r)["pass1"][f"{k}-s{s}"]["truncation"] for r in rounds]
            ax.plot(rounds, y, color=COL[k], ls=SEED_LS[s], marker=MK[k], ms=10, label=f"{NAMES[k]}, seed {s}")
    ax.set_xticks(rounds)
    ax.set_xlim(58, 134)
    ax.set_xlabel("Training round of the evaluated weights")
    ax.set_ylabel("Held-out answers truncated (%)")
    ax.set_title("Held-out answers cut at 8,192 tokens")
    ax.legend(loc="upper left", fontsize=14)
    save(fig, "appx-f-truncation.png")


def fig_rescue_step():
    sr = hg()["step_ratio"]
    fig, ax = plt.subplots(figsize=SIZE)
    for k in ("rescue", "u"):
        for s in (2, 3):
            ax.plot(X[8:], sr[f"{k}-s{s}"][8:], color=COL[k], ls=SEED_LS[s], marker=MK[k], ms=13 if k == "rescue" else 9,
                    label=f"{NAMES[k]}, seed {s}")
    ax.axhline(1, color="#333333", lw=1.3)
    ax.axhline(0.7, color="#888888", lw=1.4, ls="--")
    ax.text(57, 0.72, "0.7: least step that counts as restored", fontsize=14, color="#444444")
    ax.set_ylim(0, 1.15)
    ax.set_xlim(56, 130)
    ax.set_xlabel("Training round (centre of 8-round block)")
    ax.set_ylabel("Hard-math step as a fraction\nof the step of hard math alone")
    ax.set_title("The rescue's step stays below full size")
    ax.legend(loc="lower right", ncol=2, fontsize=14)
    start_line(ax, label=False)
    save(fig, "appx-g-rescue-step.png")


def fig_rescue_success():
    b = hg()["block_success"]
    fig, ax = plt.subplots(figsize=SIZE)
    for k in ("rescue", "u"):
        for s in (2, 3):
            ax.plot(X[7:], b[f"{k}-s{s}"][7:], color=COL[k], ls=SEED_LS[s], marker=MK[k], ms=13 if k == "rescue" else 9,
                    label=f"{NAMES[k]}, seed {s}")
    ax.set_xlim(56, 130)
    ax.set_xlabel("Training round (centre of 8-round block)")
    ax.set_ylabel("Hard-math training success (%)")
    ax.set_title("The rescue stays level with the shared state")
    ax.legend(loc="upper left", fontsize=14)
    start_line(ax, label=False)
    save(fig, "appx-g-rescue-success.png")


def main():
    for old in FIG.glob("appx-*.png"):
        old.unlink()
    fig_e1()
    fig_heldout_rounds("slowdown (h - u)", "Held-out slowdown: hard math alone minus shared state",
                       "appx-f-heldout-slowdown.png")
    fig_heldout_rounds("repair (usep - u)", "Held-out repair: separate states minus shared state",
                       "appx-f-heldout-repair.png")
    for s in (2, 3):
        fig_success(s)
    fig_gap()
    fig_step_shared()
    fig_trunc()
    fig_rescue_step()
    fig_rescue_success()
    print(sorted(p.name for p in FIG.glob("appx-*.png")))


if __name__ == "__main__":
    main()
