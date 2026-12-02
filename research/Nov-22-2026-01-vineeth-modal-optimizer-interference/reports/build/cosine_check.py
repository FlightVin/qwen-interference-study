"""Exploratory check (owner's question, report-final Appendix): are the two tasks' gradients, before and after Adam's
per-weight rescaling, perpendicular on average? Reads the per-step records in artifacts/results/<run>/rounds.jsonl
(read-only) and writes reports/tables/cosine_check.{json,md}. Usage: python cosine_check.py

Per run, over optimizer steps 2..end (step 1 has no Adam state yet):
- raw:    cosine of the hard and puzzle gradients, steps where both carry a gradient (cos_hc).
- adam:   the same after dividing each gradient by sqrt(v_hat)+eps of the state before the step (cos_hc_adam);
          in separate-state runs each task's own state.
- update: cosine of the hard and puzzle parts of the applied update (update.cos_hard_comp), every step where both
          parts are non-zero (momentum included).
For each: mean signed value, its standard error from 8-round block means (steps within a block are correlated),
median |cos|, 90th percentile |cos|, fraction negative.
- cross_v: the cross term 2<g_h,g_p> as a fraction of the squared gradient entering Adam, summed from step 1
  (shared runs: the part of v that the step law neglects).
- hard_grad_vs_hard_dir / puzzle_grad_vs_hard_dir: signed cosine of each task's LOSS gradient with d_H, the ASCENT
  direction of the log-likelihood of stored correct hard-math solutions (positive = the update lowers that likelihood).
- proj_hard / proj_puzzle: sum over steps 2..end of <d_H, u_hard> and <d_H, u_puzzle>, the movement of the weights
  along d_H caused by each part of the applied update (raw direction paired with the rescaled update).
"""
import json
import math
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parents[1] / "artifacts" / "results"
OUT = HERE.parent / "tables"
RUNS = {  # label: run folder (64-round records where they exist)
    "shared, seed 2": "s01-u-s2-x64", "shared, seed 3": "s01-u-s3-x64", "shared, seed 4": "s01-u-s4-x64",
    "shared, seed 5": "s01-u-s5", "shared, seed 6": "s01-u-s6",
    "separate, seed 2": "s01-usep-s2-x64", "separate, seed 3": "s01-usep-s3-x64", "separate, seed 4": "s01-usep-s4-x64",
    "separate, seed 5": "s01-usep-s5", "separate, seed 6": "s01-usep-s6",
    "shared, hard puzzles, seed 2": "s01-uh-s2", "shared, hard puzzles, seed 3": "s01-uh-s3",
    "separate, hard puzzles, seed 2": "s01-uhsep-s2", "separate, hard puzzles, seed 3": "s01-uhsep-s3",
    "shared, short memory, seed 2": "s01-ub2-s2", "shared, no clip, seed 2": "s01-unoclip-s2",
}


def stats(pairs):
    """pairs: list of (round, value). Mean, block SE, median |x|, p90 |x|, fraction negative, n."""
    if not pairs:
        return None
    xs = [v for _, v in pairs]
    blocks = {}
    for r, v in pairs:
        blocks.setdefault((r - 1) // 8, []).append(v)
    bm = [sum(b) / len(b) for b in blocks.values()]
    se = st.stdev(bm) / math.sqrt(len(bm)) if len(bm) > 1 else None
    a = sorted(abs(x) for x in xs)
    return {"n": len(xs), "mean": sum(xs) / len(xs), "se_block": se, "median_abs": a[len(a) // 2],
            "p90_abs": a[int(0.9 * (len(a) - 1))], "frac_neg": sum(x < 0 for x in xs) / len(xs)}


def run_stats(folder):
    raw, adam, upd, own, cross = [], [], [], [], []
    xnum = xden = ph = pp = 0.0
    for line in (RES / folder / "rounds.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        for s in r["steps"]:
            h, c = s["hard"], s["comp"]
            if h.get("sq_in") is not None and c.get("sq_in") is not None:
                xden += h["sq_in"] + c["sq_in"]
                if s.get("cos_hc") is not None:
                    xnum += 2 * h["coef"] * c["coef"] * h["norm_pre"] * c["norm_pre"] * s["cos_hc"]
            if s["t"] < 2:
                continue
            if s.get("cos_hc") is not None:
                raw.append((r["round"], s["cos_hc"]))
            if s.get("cos_hc_adam") is not None:
                adam.append((r["round"], s["cos_hc_adam"]))
            u = s.get("update") or {}
            if u.get("has_dH"):
                ph += u.get("dH_hard") or 0.0
                pp += u.get("dH_comp") or 0.0
            if u.get("cos_hard_comp") is not None and u.get("norm_hard", 0) > 1e-9 and u.get("norm_comp", 0) > 1e-9:
                upd.append((r["round"], u["cos_hard_comp"]))
            if s.get("cos_h_dH") is not None:
                own.append((r["round"], s["cos_h_dH"]))
            if s.get("cos_c_dH") is not None:
                cross.append((r["round"], s["cos_c_dH"]))
    return {"raw": stats(raw), "adam": stats(adam), "update": stats(upd), "cross_v": xnum / xden if xden else None,
            "hard_grad_vs_hard_dir": stats(own), "puzzle_grad_vs_hard_dir": stats(cross),
            "proj_hard": ph, "proj_puzzle": pp}


def main():
    out = {k: run_stats(f) for k, f in RUNS.items() if (RES / f / "rounds.jsonl").exists()}
    OUT.mkdir(exist_ok=True)
    (OUT / "cosine_check.json").write_text(json.dumps(out, indent=1))
    f = lambda d: "—" if d is None else (f"{d['mean']:+.4f} ± {d['se_block']:.4f}; |·| med {d['median_abs']:.3f}, "
                                         f"p90 {d['p90_abs']:.3f}; neg {d['frac_neg']:.2f}; n {d['n']}")
    md = ["| Run | Raw gradients | After Adam rescaling | Update parts | Cross term in v | Hard grad · hard dir | "
          "Puzzle grad · hard dir | Movement along hard dir: hard part, puzzle part |", "|---|---|---|---|---|---|---|---|"]
    for k, d in out.items():
        cv = "—" if d["cross_v"] is None else f"{d['cross_v']:+.4f}"
        g = lambda x: "—" if x is None else f"{x['mean']:+.4f} ± {x['se_block']:.4f}"
        md.append(f"| {k} | {f(d['raw'])} | {f(d['adam'])} | {f(d['update'])} | {cv} | "
                  f"{g(d['hard_grad_vs_hard_dir'])} | {g(d['puzzle_grad_vs_hard_dir'])} | "
                  f"{d['proj_hard']:+.4f}, {d['proj_puzzle']:+.4f} |")
    (OUT / "cosine_check.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
