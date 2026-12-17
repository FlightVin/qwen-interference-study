"""Headline figure of the final report: one row per optimizer (Adam, SOAP, Muon), four panels per row.

  1. Math training success (math-only, shared-state, separate-state).
  2. Puzzle training success (shared-state, separate-state).
  3. Gradient shares in the shared-state runs: math share = |g_H| / (|g_H| + |g_R|) per update (raw gradients,
     before the clip; `share_norm_H` in steps.jsonl), puzzle share = 1 - math share.
  4. Raw cosine between the math and puzzle gradients over all weights (`cos_HR`), mixed runs.

Every curve is a mean over 8-round blocks (32 updates), then over the two seeds; the band spans the two seeds.
Steps without a defined value (e.g. cosine when the math gradient is zero) are left out of a block's mean; a run's
block is left out when fewer than 4 of its 32 updates have a value (late Muon separate-state blocks).

Usage (from the study folder):
  PYTHONPATH=code ~/.venvs/qis-analysis/bin/python reports/final/build/headline_figure.py \
      --export artifacts/results/boi-A-export9/export
Writes reports/final/figures/headline.png and build/out/headline.json (the plotted numbers).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)   # all-NaN blocks (no math gradient) are expected

BUILD = Path(__file__).resolve().parents[2] / "intermediate" / "build"   # reuse the Phase A loaders and style
sys.path.insert(0, str(BUILD))
import data as D  # noqa: E402
import analysis as A  # noqa: E402
import figures as F  # noqa: E402  (sets the shared rcParams)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
OPTS = [("adam", "Adam"), ("soap", "SOAP"), ("muon", "Muon")]
BLOCK = 8
NB = 128 // BLOCK
X = np.arange(NB) * BLOCK + BLOCK / 2 + 0.5          # block centres in rounds
MATH_FILL, PUZ_FILL = "#5b5b5b", "#d6d6d6"            # neutral: colour stays reserved for the condition


def round_blocks(run, task):
    s = A.series(run, task)
    out = []
    for b in range(NB):
        v = [x for x in s[b * BLOCK:(b + 1) * BLOCK] if x is not None]
        out.append(100 * float(np.mean(v)) if len(v) == BLOCK else np.nan)
    return out


MIN_STEPS = 4   # a block value needs >= 4 of its 32 updates with a defined value (cosine: both gradients non-zero)


def step_blocks(run, key):
    out = []
    for b in range(NB):
        v = [s[key] for s in run["steps"] if b * BLOCK < s["round"] <= (b + 1) * BLOCK and s.get(key) is not None]
        out.append(float(np.mean(v)) if len(v) >= MIN_STEPS else np.nan)
    return out


def seeds(runs, opt, cond, fn):
    rows = [fn(runs[D.run_id(opt, cond, s)]) for s in (0, 1)]
    return np.array(rows, float)


def band(ax, y2, color, lw=2.2, label=None):
    m = np.nanmean(y2, axis=0)
    ax.fill_between(X, np.nanmin(y2, axis=0), np.nanmax(y2, axis=0), color=color, alpha=0.18, lw=0)
    ax.plot(X, m, color=color, lw=lw, label=label)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    a = ap.parse_args()
    validity = D.load_validity()
    runs = D.load_export(Path(a.export), validity, D.load_substitutes())["runs"]

    fig, axes = plt.subplots(3, 4, figsize=(13.5, 7.6), sharex=True,
                             gridspec_kw={"wspace": 0.30, "hspace": 0.20})
    out = {}
    for i, (opt, name) in enumerate(OPTS):
        o = out[opt] = {}
        ax_m, ax_p, ax_s, ax_c = axes[i]
        # 1-2: success
        for cond in ("H", "HR", "HRsep"):
            o[f"math_{cond}"] = band(ax_m, seeds(runs, opt, cond, lambda r: round_blocks(r, "math")),
                                     F.COND_COLOR[cond]).tolist()
        for cond in ("HR", "HRsep"):
            o[f"puzzle_{cond}"] = band(ax_p, seeds(runs, opt, cond, lambda r: round_blocks(r, "puzzle")),
                                       F.COND_COLOR[cond]).tolist()
        for ax in (ax_m, ax_p):
            ax.set_ylim(0, 90)
            ax.set_yticks([0, 20, 40, 60, 80])
        # 3: gradient shares (shared-state runs)
        sh = np.nanmean(seeds(runs, opt, "HR", lambda r: step_blocks(r, "share_norm_H")), axis=0)
        o["math_share_HR"] = sh.tolist()
        edges = np.arange(NB + 1) * BLOCK                # one flat step per 8-round block
        ax_s.stairs(100 * sh, edges, baseline=0, fill=True, color=MATH_FILL, lw=0)
        ax_s.stairs(np.full(NB, 100.0), edges, baseline=100 * sh, fill=True, color=PUZ_FILL, lw=0)
        ax_s.axhline(50, color="white", lw=0.8, ls=(0, (3, 3)))
        ax_s.set_ylim(0, 100)
        ax_s.set_yticks([0, 25, 50, 75, 100])
        ax_s.grid(False)
        ax_s.text(64, 100 * np.nanmean(sh) / 2, "math", ha="center", va="center", color="white", fontsize=10)
        ax_s.text(64, 100 * np.nanmean(sh) + (100 - 100 * np.nanmean(sh)) / 2, "puzzles", ha="center",
                  va="center", color=F.INK, fontsize=10)
        # 4: cosine
        for cond in ("HR", "HRsep"):
            o[f"cos_{cond}"] = band(ax_c, seeds(runs, opt, cond, lambda r: step_blocks(r, "cos_HR")),
                                    F.COND_COLOR[cond]).tolist()
        ax_c.axhline(0, color=F.INK2, lw=0.9)
        hi = max(0.03, float(np.ceil(np.nanmax(o["cos_HR"] + o["cos_HRsep"]) * 100) / 100))
        ax_c.set_ylim(-0.01, hi)                       # y-scale differs by row; stated in the caption
        step = 0.01 if hi <= 0.04 else 0.02
        ax_c.set_yticks([-0.01] + list(np.arange(0, hi + 1e-9, step)))
        ax_m.set_ylabel(name, fontsize=13, fontweight="bold", labelpad=10)
        for ax in axes[i]:
            ax.set_xlim(0, 128)
            ax.set_xticks([0, 32, 64, 96, 128])
    titles = ["Math training success (%)", "Puzzle training success (%)",
              "Gradient size share, shared state (%)", "Math–puzzle gradient cosine"]
    for ax, t in zip(axes[0], titles):
        ax.set_title(t, fontsize=11.5, loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("Training round")
    handles = [Line2D([], [], color=F.COND_COLOR[c], lw=2.4, label=lab) for c, lab in
               (("H", "math-only"), ("HR", "shared state (math + puzzles)"),
                ("HRsep", "separate states (math + puzzles)"))]
    handles.append(Patch(color=F.INK2, alpha=0.18, label="range of the two seeds"))
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.005),
               fontsize=10.5)
    fig.subplots_adjust(top=0.90, left=0.06, right=0.99, bottom=0.08)
    dst = HERE.parent / "figures" / "headline.png"
    fig.savefig(dst, dpi=150)
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "headline.json").write_text(json.dumps({"x_rounds": X.tolist(), "series": out}, indent=1))
    print(dst)
    for opt, o in out.items():
        print(opt, "math share mean %.3f" % np.nanmean(o["math_share_HR"]),
              "cos HR mean %.4f" % np.nanmean(o["cos_HR"]), "cos HRsep mean %.4f" % np.nanmean(o["cos_HRsep"]),
              "cos range [%.4f, %.4f]" % (np.nanmin(o["cos_HR"] + o["cos_HRsep"]), np.nanmax(o["cos_HR"] + o["cos_HRsep"])))


if __name__ == "__main__":
    main()
