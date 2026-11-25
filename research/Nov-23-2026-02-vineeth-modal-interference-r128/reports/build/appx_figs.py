"""Figures for Appendices A–D of study 01's report (owner §1 part 5). Written to study 01's reports/figures/ with an
`appx-` prefix; study 01's style.py (colours, sizes) is imported read-only. Usage: appx_figs.py

Inputs: reports/tables/d3_r{064,096,128}.json, reports/tables/hg.json (this study).
"""
import json
import sys
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[2]
S01 = STUDY.parent / "Nov-22-2026-01-vineeth-modal-optimizer-interference" / "reports"
sys.path.insert(0, str(S01 / "build"))
import style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

style.apply()
TAB = STUDY / "reports" / "tables"
FIG = S01 / "figures"
SHORT = {"h": "hard math alone", "u": "shared state", "usep": "separate states", "rescue": "rescue"}
RESCUE = ("Shared state until round 64, then separate states (rescue)", "#E69F00", (0, (6, 2)), "*")


def sty(k):
    return RESCUE if k == "rescue" else style.SETUPS[k]


def heldout_gap(key, title, fname, ylab):
    fig, ax = plt.subplots(figsize=style.ONE)
    rounds = [64, 96, 128]
    for i, r in enumerate(rounds):
        c = json.loads((TAB / f"d3_r{r:03d}.json").read_text())["comparisons"][key]
        lo, hi = c["rule"]["ci95"]
        ax.errorbar(r, c["delta"], yerr=[[c["delta"] - lo], [hi - c["delta"]]], fmt="o", color="#222222",
                    ms=10, capsize=8, lw=2.4, label="mean of two seeds, 95% interval (rule D3)" if i == 0 else None)
        for s, m in (("s2", "s"), ("s3", "^")):
            ax.plot(r + (-3 if s == "s2" else 3), c["per_seed"][s], m, color="#888888", ms=9,
                    label=f"seed {s[1]}" if i == 0 else None)
    ax.axhline(0, color="#444444", lw=1.2)
    ax.set_xticks(rounds)
    ax.set_xlim(52, 140)
    ax.set_xlabel("Training round of the weights evaluated")
    ax.set_ylabel(ylab)
    ax.set_title(title)
    ax.legend(loc="lower left")
    fig.savefig(FIG / fname)
    plt.close(fig)


def success_by_seed(hg, seed):
    fig, ax = plt.subplots(figsize=style.ONE)
    x = np.arange(16) * 8 + 4.5
    for k in ("h", "u", "usep", "rescue"):
        y = np.array(hg["block_success"][f"{k}-s{seed}"])
        if k == "rescue":
            x2, y2 = x[7:], y[7:]
        else:
            x2, y2 = x, y
        n, c, l, m = sty(k)
        ax.plot(x2, y2, linestyle=l, color=c, marker=m, label=n)
    ax.axvline(64.5, color="#777777", lw=1.2, ls=":")
    lo, hi = ax.get_ylim()
    ax.text(66, lo + 0.03 * (hi - lo), "study 02 starts", fontsize=12, color="#555555", va="bottom")
    ax.set_xlabel("Training round (centre of 8-round block)")
    ax.set_ylabel("Hard-math training success (%)")
    ax.set_title(f"Seed {seed}: hard-math training success, rounds 1–128")
    ax.set_xlim(0, 130)
    ax.legend(loc="upper left", fontsize=11)
    fig.savefig(FIG / f"appx-b-train-success-s{seed}.png")
    plt.close(fig)


def gap_blocks(hg):
    fig, ax = plt.subplots(figsize=style.ONE)
    x = np.arange(16) * 8 + 4.5
    for seed, m in ((2, "s"), (3, "^")):
        h = np.array(hg["block_success"][f"h-s{seed}"])
        u = np.array(hg["block_success"][f"u-s{seed}"])
        ax.plot(x, h - u, color=style.colour("u"), marker=m, linestyle="-" if seed == 2 else "--",
                label=f"seed {seed}")
    ax.axhline(0, color="#444444", lw=1.2)
    ax.axvline(64.5, color="#777777", lw=1.2, ls=":")
    ax.set_xlabel("Training round (centre of 8-round block)")
    ax.set_ylabel("Hard math alone minus shared state (points)")
    ax.set_title("The training-set slowdown after round 64")
    ax.set_xlim(0, 130)
    ax.legend(loc="upper left")
    fig.savefig(FIG / "appx-b-train-gap.png")
    plt.close(fig)


def step_ratio(hg):
    fig, ax = plt.subplots(figsize=style.ONE)
    x = np.arange(16) * 8 + 4.5
    for k in ("u", "usep", "rescue"):
        y = np.mean([hg["step_ratio"][f"{k}-s{s}"] for s in (2, 3)], axis=0)
        n, c, l, m = sty(k)
        if k == "rescue":
            ax.plot(x[8:], y[8:], linestyle=l, color=c, marker=m, ms=11, label=n)
        else:
            ax.plot(x, y, linestyle=l, color=c, marker=m, label=n)
    ax.axhline(1, color="#444444", lw=1.2)
    ax.axhline(0.7, color="#999999", lw=1.0, ls=":")
    ax.text(3, 0.63, "D5 threshold 0.7", fontsize=12, color="#555555")
    ax.axvline(64.5, color="#777777", lw=1.2, ls=":")
    ax.set_ylim(0, 1.5)
    ax.set_xlim(0, 130)
    ax.set_xlabel("Training round (centre of 8-round block)")
    ax.set_ylabel("Hard-math step per gradient, ÷ hard math alone")
    ax.set_title("Hard-math step size against hard math alone (mean of seeds 2, 3)")
    ax.legend(loc="lower right", fontsize=11)
    fig.savefig(FIG / "appx-c-step-ratio.png")
    plt.close(fig)


def rescue_vs(hg):
    fig, ax = plt.subplots(figsize=style.ONE)
    x = np.arange(16) * 8 + 4.5
    for seed, lw in ((2, "-"), (3, "--")):
        for k in ("u", "rescue"):
            y = np.array(hg["block_success"][f"{k}-s{seed}"])
            n, c, _, m = sty(k)
            ax.plot(x[7:], y[7:], linestyle=lw, color=c, marker=m, ms=9 if k == "rescue" else 7,
                    label=f"{'rescue' if k == 'rescue' else 'shared state continued'}, seed {seed}")
    ax.set_xlabel("Training round (centre of 8-round block)")
    ax.set_ylabel("Hard-math training success (%)")
    ax.set_title("Rescue against the shared state continued unchanged")
    ax.set_xlim(56, 130)
    ax.legend(loc="upper left", fontsize=11)
    fig.savefig(FIG / "appx-c-rescue-success.png")
    plt.close(fig)


def truncation():
    fig, ax = plt.subplots(figsize=style.ONE)
    rounds = [64, 96, 128]
    for k in ("h", "u", "usep"):
        for seed, mk in ((2, "-"), (3, "--")):
            y = [100 * json.loads((TAB / f"d3_r{r:03d}.json").read_text())["pass1"][f"{k}-s{seed}"]["truncation"]
                 for r in rounds]
            n, c, _, m = sty(k)
            ax.plot(rounds, y, linestyle=mk, color=c, marker=m, label=f"{SHORT[k]}, seed {seed}")
    ax.set_xticks(rounds)
    ax.set_xlabel("Training round of the weights evaluated")
    ax.set_ylabel("Answers cut at 8,192 tokens (%)")
    ax.set_title("Truncation on the large held-out set")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=12)
    fig.savefig(FIG / "appx-b-truncation.png")
    plt.close(fig)


def main():
    hg = json.loads((TAB / "hg.json").read_text())
    heldout_gap("slowdown (h - u)", "Held-out slowdown: hard math alone minus shared state", "appx-a-heldout-slowdown.png",
                "Pass@1 difference on 301 problems (points)")
    heldout_gap("repair (usep - u)", "Held-out repair: separate states minus shared state", "appx-a-heldout-repair.png",
                "Pass@1 difference on 301 problems (points)")
    for s in (2, 3):
        success_by_seed(hg, s)
    gap_blocks(hg)
    step_ratio(hg)
    rescue_vs(hg)
    truncation()
    print(sorted(p.name for p in FIG.glob("appx-*.png")))


if __name__ == "__main__":
    main()
