"""Figure: the noise standard. The Adam math-only seed-0 run and its repeat (same seed, items, code and GPU type).
Run from the study folder:
  ~/.venvs/qis-analysis/bin/python reports/final/build/noise_figure.py --export artifacts/results/boi-A-export9/export
Writes reports/final/figures/noise_repeat.png.
"""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--export", required=True)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "figures", "noise_repeat.png")


def rounds(run):
    d = {}
    for l in open(os.path.join(a.export, run, "rounds.jsonl")):
        x = json.loads(l)
        d[x["round"]] = x["math"]["success"]          # last record per round wins (resumed rounds)
    return [100 * d[r] for r in range(1, 129)]


def heldout(run):
    out = {}
    for l in open(os.path.join(a.export, run, "evals.jsonl")):
        x = json.loads(l)
        out[x["round"]] = 100 * x["sets"]["math_heldout"]["pass1"]
    return sorted(out.items())


runs = {"original": "A-adam-H-s0", "repeat": "A-adam-H-s0-rep"}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
blk = {}
for lab, run in runs.items():
    x = rounds(run)
    b = [sum(x[i:i + 8]) / 8 for i in range(0, 128, 8)]
    blk[lab] = b
    ax[0].plot([8 * i + 4.5 for i in range(16)], b, marker="o", label=lab)
    h = heldout(run)
    ax[2].plot([r for r, _ in h], [v for _, v in h], marker="o", label=lab)
gap = [r - o for r, o in zip(blk["repeat"], blk["original"])]
ax[1].bar([8 * i + 4.5 for i in range(16)], gap, width=6, color="grey")
ax[1].axhline(0, color="black", lw=0.8)
ax[0].set(title="Math training success, 8-round block means", xlabel="round", ylabel="% correct")
ax[1].set(title="Repeat minus original, per 8-round block", xlabel="round", ylabel="points")
ax[2].set(title="Held-out math pass@1", xlabel="round", ylabel="% correct")
for x in (ax[0], ax[2]):
    x.legend()
fig.suptitle("Two Adam math-only runs that differ only by GPU nondeterminism")
fig.tight_layout()
fig.savefig(OUT, dpi=130)
print("wrote", OUT, "max block gap %.2f" % max(gap), "mean gap %.2f" % (sum(gap) / 16))
