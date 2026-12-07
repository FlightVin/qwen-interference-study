"""LR calibration summary (DECISIONS: "optimizer settings and LR calibration protocol" + its amendment). Laptop-side.

python -m boi.pilot_summary RESULTS_DIR [--out FILE]

Per pilot (harvested distillate boi-A-<rule>-HR-s100-pilot-lr<lr>):
  drift     median over rounds of the fp32 probe k3 drift across the round's 4 steps (math probe): THE statistic
  drift_max max of the same (reported); dabs/dabs_max median/max of mean |dlogp| per round (gate: dabs_max <= 10x
            the Adam 2e-6 dabs median, amendment 4)
  kl24      (bf16, floor-limited; reported only) median over steps at positions 2-4 of the per-token k3 KL(behavior||current) on math answers
  kl4       median of the same at position 4 only (stability gate: <= 4x the Adam 2e-6 reference)
  rel_med / rel_max   median / max per-step relative motion ||u||/||theta|| (gate: max <= 10x Adam reference median)
  finite    every logged step norm and round metric is finite
  learn     math and puzzle training success, rounds 13-16 minus rounds 1-4 (gate: not below -10 points)
Choice per rule: among stable grid points, the LR whose drift is closest on a log scale to the Adam 2e-6 drift.
The reference (Adam 2e-6) is exempt from the relative gates it defines (amendment 3).
Flags an edge choice (grid must be extended by one factor-3 step in that direction).
"""

import argparse
import gzip
import json
import math
import re
import statistics as S
from pathlib import Path


def rows(p):
    p = Path(p)
    if p.exists():
        return [json.loads(l) for l in open(p) if l.strip()]
    gz = Path(str(p) + ".gz")
    return [json.loads(l) for l in gzip.open(gz, "rt") if l.strip()] if gz.exists() else []


def fin(x):
    return x is None or (isinstance(x, (int, float)) and math.isfinite(x))


def summarize(d: Path) -> dict:
    st, rd = rows(d / "steps.jsonl"), rows(d / "rounds.jsonl")
    kl = lambda s: s["math"]["k3_sum"] / s["math"]["tokens"] if s.get("math") and s["math"].get("tokens") else None
    k24 = [kl(s) for s in st if s.get("step") in (2, 3, 4) and kl(s) is not None]
    k4 = [kl(s) for s in st if s.get("step") == 4 and kl(s) is not None]
    rel = [s["rel_motion"] for s in st if s.get("rel_motion") is not None]
    dr = [r["drift_fp32"]["math"]["round"]["k3"] for r in rd if r.get("drift_fp32")]
    da = [r["drift_fp32"]["math"]["round"]["abs_lr"] for r in rd if r.get("drift_fp32")]
    finite = all(fin(s.get(k)) for s in st for k in ("u_norm", "g_norm_preclip", "rel_motion", "w_norm")) and \
        all(fin(r[t]["success"]) for r in rd for t in ("math", "puzzle") if r.get(t))
    rd = sorted(rd, key=lambda r: r["round"])
    succ = lambda t, a, b: S.mean(r[t]["success"] for r in rd if a <= r["round"] <= b) if len(rd) >= b else None
    learn = {t: (None if succ(t, 13, 16) is None else 100 * (succ(t, 13, 16) - succ(t, 1, 4))) for t in ("math", "puzzle")}
    return {"steps": len(st), "rounds": len(rd), "finite": finite,
            "kl24": S.median(k24) if k24 else None, "kl4": S.median(k4) if k4 else None,
            "drift": S.median(dr) if dr else None, "drift_max": max(dr) if dr else None,
            "dabs": S.median(da) if da else None, "dabs_max": max(da) if da else None,
            "drift_cum16": rd[-1]["drift_fp32"]["math"]["cum"]["k3"] if rd and rd[-1].get("drift_fp32") else None,
            "rel_med": S.median(rel) if rel else None, "rel_max": max(rel) if rel else None,
            "clip_frac": S.mean(s.get("clip_coef", min(s.get("clip_coef_H", 1.0), s.get("clip_coef_R", 1.0))) < 1 for s in st) if st else None,
            "math_success": [round(r["math"]["success"], 3) for r in rd],
            "puzzle_success": [round(r["puzzle"]["success"], 3) for r in rd],
            "learn_pts": learn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="pilot2")
    a = ap.parse_args()
    pat = re.compile(rf"boi-A-(\w+)-HR-s100-{a.tag}-lr([0-9.e-]+)$")
    P = {}
    for d in sorted(Path(a.results).iterdir()):
        m = pat.match(d.name)
        if m and (d / "DONE.json").exists():
            P[(m.group(1), m.group(2))] = summarize(d)
    ref = P.get(("adam", "2e-6"))
    out = {"pilots": {f"{r}@{lr}": v for (r, lr), v in P.items()}, "reference": "adam@2e-6", "choice": {}}
    if ref and ref["steps"] == 64:
        for (r, lr), v in P.items():
            is_ref = (r, lr) == ("adam", "2e-6")  # amendment 3: the reference defines the relative gates; exempt from them
            gates = {"finite": v["finite"], "complete": v["steps"] == 64,
                     "rel_max": is_ref or (v["rel_max"] is not None and v["rel_max"] <= 10 * ref["rel_med"]),
                     # amendment 4: the max-round gate uses mean |dlogp| (k3's exponential tail makes its max a
                     # single-token statistic); the choice statistic stays the median k3
                     "drift_max": is_ref or (v["dabs_max"] is not None and v["dabs_max"] <= 10 * ref["dabs"]),
                     "learn": all(x is not None and x >= -10 for x in v["learn_pts"].values())}
            v["gates"], v["stable"] = gates, all(gates.values())
            v["log_kl_dist"] = abs(math.log(v["drift"] / ref["drift"])) if v["drift"] else None
            v["log_abs_dist"] = abs(math.log(v["dabs"] / ref["dabs"])) if v["dabs"] else None  # sensitivity only
        for rule in sorted({r for r, _ in P}):
            grid = sorted((float(lr), lr) for r, lr in P if r == rule)
            ok = [(P[(rule, lr)]["log_kl_dist"], f, lr) for f, lr in grid if P[(rule, lr)].get("stable")]
            if rule == "adam" and P[("adam", "2e-6")].get("stable"):
                pick = "2e-6"
            else:
                pick = min(ok)[2] if ok else None
            lrs = [lr for _, lr in grid]
            out["choice"][rule] = {"lr": pick, "grid": lrs, "complete_grid": len(lrs) == 3,
                                   "edge": pick is not None and rule != "adam" and pick in (lrs[0], lrs[-1]),
                                   "none_stable": not ok,
                                   "pick_by_abs": (min((P[(rule, lr)]["log_abs_dist"], f, lr) for f, lr in grid
                                                       if P[(rule, lr)].get("stable"))[2] if ok else None)}
    js = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(js)
    for k, v in out["pilots"].items():
        print(f"{k:16s} steps={v['steps']:2d} finite={v['finite']} drift32={v['drift'] or 0:.2e} max={v['drift_max'] or 0:.2e} "
              f"abs={v['dabs'] or 0:.2e} absmax={v['dabs_max'] or 0:.2e} cum16={v['drift_cum16'] or 0:.2e} kl24_bf16={v['kl24']:.2e} "
              f"rel_med={v['rel_med']:.2e} rel_max={v['rel_max']:.2e} clip={v['clip_frac']:.2f} "
              f"learn={ {t: (round(x, 1) if x is not None else None) for t, x in v['learn_pts'].items()} } "
              f"stable={v.get('stable')} dist={v.get('log_kl_dist')}")
    print(json.dumps(out["choice"], indent=1))


if __name__ == "__main__":
    main()
