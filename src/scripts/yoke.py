"""Learning-rate multiplier of arm `hyoked` (PROJECT.md section 6).

a_r = sum over the 4 steps of round r of the hard update norm in `u`; b_r = the same for the update norm in `h`
(same seed). mu_r = (a_{r-2} + ... + a_{r+2}) / (b_{r-2} + ... + b_{r+2}), the window cut at rounds 1 and 48,
limited to [0.05, 1.5]. With --correct (arm `hyoked2`): each block's mu is multiplied by
U_hard(u)/U_hard(hyoked) of that block (the validity-check correction).
Usage: python src/scripts/yoke.py --seed 2 --out FILE [--correct]"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ri import config  # noqa: E402
from ri.store import save_json  # noqa: E402


def rounds(run):
    p = config.RUNS / run / "rounds.jsonl"
    rs = {}
    for line in p.read_text().splitlines():
        if line:
            r = json.loads(line)
            rs[r["round"]] = r   # last record per round wins (a resume rewrites rounds)
    return rs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--correct", action="store_true")
    ap.add_argument("--rounds", type=int, default=48)
    a = ap.parse_args()
    u, h = rounds(f"s01-u-s{a.seed}"), rounds(f"s01-h-s{a.seed}")
    R = a.rounds
    missing = [r for r in range(1, R + 1) if r not in u or r not in h]
    if missing:
        sys.exit(f"!! rounds missing in u or h: {missing[:10]}")
    A = {r: u[r]["U_hard"] for r in u}
    B = {r: h[r]["U_hard"] for r in h}
    mu = []
    for r in range(1, R + 1):
        w = range(max(1, r - 2), min(R, r + 2) + 1)
        x = sum(A[k] for k in w) / sum(B[k] for k in w)
        mu.append(min(1.5, max(0.05, x)))
    out = {"seed": a.seed, "rule": "PROJECT.md section 6, window +-2 rounds, limits [0.05, 1.5]", "a": [A[r] for r in range(1, R + 1)],
           "b": [B[r] for r in range(1, R + 1)], "mu_raw": list(mu)}
    if a.correct:
        y = rounds(f"s01-hyoked-s{a.seed}")
        fac = []
        for b in range(R // 8):
            ks = range(8 * b + 1, 8 * b + 9)
            f = sum(A[k] for k in ks) / sum(y[k]["U_hard"] for k in ks)
            fac.append(f)
            for k in ks:
                mu[k - 1] = mu[k - 1] * f
        out["block_correction"] = fac
    out["mu"] = mu
    save_json(Path(a.out), out)
    print("mu per block:", [round(sum(mu[8 * b:8 * b + 8]) / 8, 3) for b in range(R // 8)])


if __name__ == "__main__":
    main()
