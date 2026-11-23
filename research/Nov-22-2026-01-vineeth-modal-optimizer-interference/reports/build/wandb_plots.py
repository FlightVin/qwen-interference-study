"""Offline copies of the W&B charts (owner request 2026-11-23): every metric logged to W&B by the training runs,
drawn from the local W&B exports in artifacts/wandb/ (history_round.csv: x = round; history_step.csv: x = optimizer
step). One PNG per metric, two panels: core runs (h, u, usep; seeds 2-6) and all other runs. A run's -x64
continuation is joined to it (one line per run); where two W&B runs hold the same round (a failed first attempt and
its rerun, e.g. hlr2), the export with more rows wins.
Run: ~/.venvs/qis-analysis/bin/python reports/build/wandb_plots.py  ->  reports/figures/wandb/{round,step}/*.png + INDEX.md"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WB = ROOT / "artifacts" / "wandb"
OUT = ROOT / "reports" / "figures" / "wandb"
CORE = ("h", "u", "usep")
COL = {"h": "#1f77b4", "u": "#d62728", "usep": "#2ca02c", "hyoked": "#9467bd", "hyoked2": "#8c564b", "uh": "#ff7f0e",
       "uhsep": "#17becf", "peasy": "#7f7f7f", "phard": "#bcbd22", "ub2": "#e377c2", "hb2": "#aec7e8", "hevent": "#000000",
       "unoclip": "#ff9896", "ualt": "#c5b0d5", "hlr05": "#393b79", "hlr2": "#637939", "canary-u": "#cccccc",
       "canary-usep": "#999999"}
LS = {2: "-", 3: "--", 4: ":", 5: "-.", 6: (0, (1, 1))}
SKIP = {"_runtime", "_step", "_timestamp", "round", "opt_step"}


def num(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def load(kind: str, xkey: str):
    """{(arm, seed): {x: {metric: value}}}"""
    by = {}
    for d in sorted(WB.iterdir()):
        cfg, hist = d / "config.json", d / kind
        if not (cfg.exists() and hist.exists()):
            continue
        c = json.loads(cfg.read_text())
        rows = list(csv.DictReader(open(hist)))
        key = (c["arm"], int(c["seed"]))
        cur = by.setdefault(key, {"_n": {}, "data": {}})
        for r in rows:
            x = num(r.get(xkey))
            if x is None:
                continue
            prev_n = cur["_n"].get(x, -1)
            if len(rows) >= prev_n:
                cur["data"][x] = {k: num(v) for k, v in r.items() if k not in SKIP}
                cur["_n"][x] = len(rows)
    return {k: v["data"] for k, v in by.items()}


def draw(runs, metric, xlabel, path):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    any_pts = False
    for ax, core in ((axs[0], True), (axs[1], False)):
        for (a, s), data in sorted(runs.items()):
            if (a in CORE) != core:
                continue
            pts = sorted((x, r[metric]) for x, r in data.items() if r.get(metric) is not None)
            if not pts:
                continue
            any_pts = True
            ax.plot(*zip(*pts), linestyle=LS.get(s, "-"), color=COL.get(a, "gray"), lw=1.0,
                    marker="o" if len(pts) < 20 else None, ms=2.5, label=f"{a} s{s}")
        ax.set_title(("core runs (h, u, usep)" if core else "other runs"), fontsize=9)
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3)
        if ax.lines:
            ax.legend(fontsize=6, ncol=3)
    if not any_pts:
        plt.close(fig)
        return False
    fig.suptitle(metric, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return True


def main():
    index = ["# Offline copies of the W&B charts", "",
             "Drawn by `reports/build/wandb_plots.py` from the W&B exports in `artifacts/wandb/` (41 W&B runs of all "
             "training jobs). Project: https://forge.coreweave.com/wandb/RL-experiments/qis-optimizer-interference", ""]
    for kind, xkey, xlabel in (("history_round.csv", "round", "round"), ("history_step.csv", "opt_step", "optimizer step")):
        runs = load(kind, xkey)
        metrics = sorted({m for d in runs.values() for r in d.values() for m in r})
        sub = OUT / kind.split("_")[1].split(".")[0]
        sub.mkdir(parents=True, exist_ok=True)
        made = []
        for m in metrics:
            fn = m.replace("/", "__").replace("@", "at") + ".png"
            if draw(runs, m, xlabel, sub / fn):
                made.append((m, fn))
        index += [f"## {kind} ({len(made)} metrics, {len(runs)} runs)", ""] + \
                 [f"- [{m}]({sub.name}/{fn})" for m, fn in made] + [""]
        print(kind, len(made), "plots,", len(runs), "runs")
    (OUT / "INDEX.md").write_text("\n".join(index) + "\n")


if __name__ == "__main__":
    main()
