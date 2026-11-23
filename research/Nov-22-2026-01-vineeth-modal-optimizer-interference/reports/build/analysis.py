"""Block quantities and hypothesis tests of PROJECT.md section 2, from harvested files only.

Reads artifacts/results/s01-<arm>-s<seed>/rounds.jsonl (+ eval_r*.json, run.json) and writes
reports/tables/blocks.json, reports/tables/summary.md. Standard library only.

Definitions (PROJECT.md sections 2, 3):
  block b = rounds 8b-7 .. 8b; U_hard = sum over the block's steps of the hard update norm;
  R(X) = U_hard(X) / U_hard(h, same seed, block) (for ub2: / hb2); S = sqrt(cumulative hard share at block end);
  A = U_hard / (steps with a hard gradient); success = hard training success in rounds 33-48 (percentage points);
  N = max(3, largest difference between two seeds of the same arm among h, u, usep).
Usage: python3 reports/build/analysis.py
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "artifacts" / "results"
OUT = ROOT / "reports" / "tables"
NAME = re.compile(r"^s01-([a-z0-9]+)-s(\d+)(-x64)?$")
WINDOWS = {"33-48": (33, 48), "49-64": (49, 64)}   # 49-64: added by owner instruction of 2026-11-22


def load_runs():
    runs = {}
    for d in sorted(RES.glob("s01-*-s*")):
        m = NAME.match(d.name)
        if not m or not (d / "rounds.jsonl").exists():
            continue
        key = (m.group(1), int(m.group(2)))
        run = runs.setdefault(key, {"rounds": {}, "evals": {}, "info": {}, "expid": []})
        rs = {}
        for line in (d / "rounds.jsonl").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rs[r["round"]] = r
        # an -x64 extension holds the whole record (rounds 1-64); keep the longer record
        if len(rs) >= len(run["rounds"]):
            run["rounds"] = rs
            if (d / "run.json").exists():
                run["info"] = json.loads((d / "run.json").read_text())
        for f in d.glob("eval_r*.json"):
            e = json.loads(f.read_text())
            run["evals"][e["round"]] = e
        run["expid"].append(d.name)
    return runs


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def blocks_of(run):
    rs = run["rounds"]
    n = max(rs) if rs else 0
    out = []
    for b in range(n // 8):
        ks = [k for k in range(8 * b + 1, 8 * b + 9) if k in rs]
        if len(ks) < 8:
            break
        last = rs[ks[-1]]
        steps = [s for k in ks for s in rs[k]["steps"]]
        hg = [g for k in ks for g in rs[k]["groups"] if g["kind"] == "hard"]
        cg = [g for k in ks for g in rs[k]["groups"] if g["kind"] == "comp"]
        U = sum(rs[k]["U_hard"] for k in ks)
        # D23 (exploratory): the same without optimizer step t = 1, where the shared-state split is ill-conditioned
        U_ex1 = U - sum(s["update"]["norm_hard"] for s in steps if s.get("update") and s.get("t") == 1)
        arr = sum(rs[k]["arrivals"]["hard"] for k in ks)
        sh = last["share"]["cum"]
        out.append({
            "block": b + 1, "rounds": [ks[0], ks[-1]], "U_hard": U, "U_hard_ex_t1": U_ex1, "U_comp": sum(rs[k]["U_comp"] for k in ks),
            "U_total": sum(rs[k]["U_total"] for k in ks), "hard_arrivals": arr, "A": U / arr if arr else None,
            "S": math.sqrt(sh) if sh is not None else None, "share_cum": sh, "share_b2": last["share"]["b2"],
            "hard_success": (sum(g["correct"] for g in hg) / sum(g["n"] for g in hg)) if hg else None,
            "comp_success": (sum(g["correct"] for g in cg) / sum(g["n"] for g in cg)) if cg else None,
            "hard_tok_mean": mean([g["tok_mean"] for g in hg]),
            "hard_trunc_rate": (sum(g["truncated"] for g in hg) / sum(g["n"] for g in hg)) if hg else None,
            "hard_unboxed_rate": (sum(g["unboxed"] for g in hg) / sum(g["n"] for g in hg)) if hg else None,
            "clip_rate": mean([1.0 if (s["hard"]["coef"] < 1 or s["comp"]["coef"] < 1) else 0.0 for s in steps]),
            "hard_norm_pre": mean([s["hard"]["norm_pre"] for s in steps if s["hard"].get("arrived")]),
            "comp_norm_pre": mean([s["comp"]["norm_pre"] for s in steps if s["comp"].get("arrived")]),
            "skipped": sum(rs[k]["skipped_steps"] for k in ks),
            "lik_hard_train": last["likelihood_mean"].get("hard_train"),
            "lik_hard_heldout": last["likelihood_mean"].get("hard_heldout"),
            "lik_easy": last["likelihood_mean"].get("easy"), "lik_hardpz": last["likelihood_mean"].get("hardpz"),
            "dH_hard": sum(rs[k]["pred_vs_real"]["hard_pred_hardpart"] for k in ks),
            "dH_comp": sum(rs[k]["pred_vs_real"]["hard_pred_comppart"] for k in ks),
            "dist_base": last["weights"]["dist_base"],
        })
    return out


def window_success(run, lo=33, hi=48, kind="hard"):
    rs = run["rounds"]
    gs = [g for k in range(lo, hi + 1) if k in rs for g in rs[k]["groups"] if g["kind"] == kind]
    if not gs or any(k not in rs for k in range(lo, hi + 1)):
        return None
    return 100.0 * sum(g["correct"] for g in gs) / sum(g["n"] for g in gs)


def lik_gain(run, key="hard_train", r=48):
    rs = run["rounds"]
    r0 = run["info"].get("likelihood_r0", {}).get(key)
    if r not in rs or not r0:
        return None
    return rs[r]["likelihood_mean"].get(key) - sum(r0.values()) / len(r0)


def _blk(B, key):
    return {x["block"]: x for x in B.get(key, []) if "block" in x}


def hypothesis_tests(B, summ, N, runs):
    """The numeric tests of PROJECT.md section 2, per seed. Each entry: the numbers and a verdict string:
    "supported", "refuted", "undecided" or "not run"."""
    T = {}
    # Pre-set tests use the planned seeds 2-4; seeds 5-6 (F-core-more, D26) are follow-up and reported per seed
    # beside them (audit 2026-11-23: earlier versions let them enter the pre-set verdicts).
    all_seeds = sorted({s for (_, s) in runs})
    seeds = [s for s in all_seeds if s in (2, 3, 4)]
    succ = lambda a, s: summ.get(f"{a}-s{s}", {}).get("success_33_48")
    gain = lambda a, s: summ.get(f"{a}-s{s}", {}).get("lik_gain_hard_train")
    # H1: u, every seed: R <= 0.5 in all 6 blocks and 0.5S <= R <= 2S in >= 5 of 6
    h1 = {}
    for s in seeds:
        b = _blk(B, f"u-s{s}")
        if len(b) < 6 or any(b[k].get("R") is None for k in b):
            continue
        Rs = [b[k]["R"] for k in sorted(b)][:6]
        Ss = [b[k]["S"] for k in sorted(b)][:6]
        inband = sum(0.5 * x <= r <= 2 * x for r, x in zip(Rs, Ss))
        sup = all(r <= 0.5 for r in Rs) and inband >= 5
        ref = sum(r > 0.8 for r in Rs) > 3 or (6 - inband) >= 3
        h1[s] = {"R": Rs, "S": Ss, "in_band": inband, "verdict": "supported" if sup else "refuted" if ref else "undecided",
                 "success_u_minus_h": (succ("u", s) - succ("h", s)) if succ("u", s) is not None and succ("h", s) is not None else None}
    T["H1"] = h1
    # H2 and H3 per success window (33-48 pre-set; 49-64 added by owner instruction of 2026-11-22)
    for wname, (lo, hi) in WINDOWS.items():
        sk = f"success_{lo}_{hi}"
        gk = "lik_gain_hard_train" if hi == 48 else "lik_gain_hard_train_64"
        succ = lambda a, s: summ.get(f"{a}-s{s}", {}).get(sk)
        gain = lambda a, s: summ.get(f"{a}-s{s}", {}).get(gk)
        nb = hi // 8
        # H2: hyoked validity (U within 15% of u in every block up to the window's end) and success within N of u
        h2 = {}
        for s in seeds:
            for arm in ("hyoked2", "hyoked"):
                y, u = _blk(B, f"{arm}-s{s}"), _blk(B, f"u-s{s}")
                if len(y) >= nb and len(u) >= nb and succ(arm, s) is not None and succ("u", s) is not None:
                    ratio = [y[k]["U_hard"] / u[k]["U_hard"] for k in range(1, nb + 1)]
                    valid = all(abs(r - 1) <= 0.15 for r in ratio)
                    d = succ(arm, s) - succ("u", s)
                    gap = (succ("h", s) - succ("u", s)) if succ("h", s) is not None else None
                    h2[s] = {"arm": arm, "U_ratio_to_u": ratio, "valid": valid, "success_minus_u": d, "h_minus_u": gap,
                             "lik_gain_minus_u": (gain(arm, s) - gain("u", s)) if gain(arm, s) is not None and gain("u", s) is not None else None,
                             "verdict": ("invalid (validity check failed)" if not valid else
                                         "not judged (h - u < 4 in this window)" if gap is None or gap < 4 else
                                         "consistent (within N of u)" if abs(d) <= N else
                                         "refuted: hyoked above u" if d > 0 else "refuted: hyoked below u")}
                    break
        T[f"H2_{wname}"] = h2
        # H3: usep validity (0.8 <= R <= 1.25 in >= 5 of 6 blocks); decisive: >= 2 seeds with h - u >= 4 and ratios >= 0.8
        h3 = {}
        for s in seeds:
            b = _blk(B, f"usep-s{s}")
            if len(b) < 6 or None in (succ("h", s), succ("u", s), succ("usep", s)):
                continue
            Rs = [b[k].get("R") for k in range(1, 7)]
            valid = sum(r is not None and 0.8 <= r <= 1.25 for r in Rs) >= 5
            gap = succ("h", s) - succ("u", s)
            ratio = (succ("usep", s) - succ("u", s)) / gap if gap else None
            lg = (gain("h", s) - gain("u", s)) if None not in (gain("h", s), gain("u", s)) else None
            lratio = (gain("usep", s) - gain("u", s)) / lg if lg and gain("usep", s) is not None else None
            h3[s] = {"R_blocks_1_6": Rs, "valid": valid, "h_minus_u": gap, "recovery_ratio": ratio,
                     "lik_recovery_ratio": lratio, "usep_minus_u": succ("usep", s) - succ("u", s)}
        eligible = {s: v for s, v in h3.items() if v["h_minus_u"] >= 4}
        ok = [s for s, v in eligible.items() if (v["recovery_ratio"] or 0) >= 0.8 and (v["lik_recovery_ratio"] or 0) >= 0.8]
        refuted = bool(eligible) and all(v["valid"] and abs(v["usep_minus_u"]) <= N for v in eligible.values())
        # puzzle condition of H3: easy-puzzle metrics of usep within 5 points of peasy (seed 2 only exists for peasy)
        pz = {}
        pe = summ.get("peasy-s2", {})
        for s_ in seeds:
            us = summ.get(f"usep-s{s_}", {})
            if pe and us.get("comp_success_33_48") is not None:
                e48u = us["evals"].get(48, us["evals"].get("48", {})).get("easy_heldout")
                e48p = pe["evals"].get(48, pe["evals"].get("48", {})).get("easy_heldout")
                pz[s_] = {"train_success_33_48_minus_peasy": us["comp_success_33_48"] - pe["comp_success_33_48"],
                          "heldout_pass1_r48_minus_peasy_points": (100 * (e48u - e48p)) if None not in (e48u, e48p) else None}
        T[f"H3_{wname}_puzzle_condition"] = pz
        # The full pre-set rule (audit 2026-11-23): success recovery in >= 2 eligible seeds AND the validity check in
        # every seed AND usep's easy-puzzle training success within 5 points of peasy (training success; held-out
        # pass@1 reported beside it).
        invalid = [s_ for s_, v in h3.items() if not v["valid"]]
        pz_fail = [s_ for s_, v in pz.items() if s_ in h3 and abs(v["train_success_33_48_minus_peasy"]) > 5]  # percentage points
        reasons = ([f"validity check fails in seeds {invalid}"] if invalid else []) + \
                  ([f"puzzle condition fails in seeds {pz_fail}"] if pz_fail else []) + \
                  ([f"success recovery in only {len(ok)} seed(s)"] if len(ok) < 2 else [])
        T[f"H3_{wname}"] = {"per_seed": h3, "eligible_seeds": sorted(eligible), "seeds_recovered": ok,
                            "invalid_seeds": invalid, "puzzle_condition_fails": pz_fail,
                            "success_component": "met" if len(ok) >= 2 else "not met",
                            "verdict": ("not decidable: h - u < 4 in every seed" if not eligible else
                                        "supported" if not reasons else "refuted" if refuted else
                                        "undecided (" + "; ".join(reasons) + ")")}
    # Follow-up seeds (5, 6): H1 update-size test and H3 components per seed, not part of the pre-set verdicts
    fu = {}
    for s in [x for x in all_seeds if x not in (2, 3, 4)]:
        b = _blk(B, f"u-s{s}")
        if len(b) >= 6 and all(b[k].get("R") is not None for k in b):
            Rs = [b[k]["R"] for k in sorted(b)][:6]
            Ss = [b[k]["S"] for k in sorted(b)][:6]
            inband = sum(0.5 * x <= r <= 2 * x for r, x in zip(Rs, Ss))
            sup = all(r <= 0.5 for r in Rs) and inband >= 5
            ref = sum(r > 0.8 for r in Rs) > 3 or (6 - inband) >= 3
            fu[f"H1_s{s}"] = {"R": Rs, "S": Ss, "in_band": inband,
                              "verdict": "supported" if sup else "refuted" if ref else "undecided"}
        bs = _blk(B, f"usep-s{s}")
        if len(bs) >= 6:
            Rs = [bs[k].get("R") for k in range(1, 7)]
            fu[f"H3_validity_s{s}"] = {"R": Rs, "in_band": sum(r is not None and 0.8 <= r <= 1.25 for r in Rs)}
    T["follow_up_seeds"] = fu
    return T


def main():
    runs = load_runs()
    OUT.mkdir(parents=True, exist_ok=True)
    B = {f"{a}-s{s}": blocks_of(r) for (a, s), r in runs.items()}
    for (a, s), r in runs.items():
        ref = ("hb2", s) if a == "ub2" else ("h", s)
        if ref in runs and (a, s) != ref:
            rb = {x["block"]: x for x in B[f"{ref[0]}-s{s}"]}
            for x in B[f"{a}-s{s}"]:
                y = rb.get(x["block"])
                x["R"] = x["U_hard"] / y["U_hard"] if y and y["U_hard"] else None
                x["R_ex_t1"] = x["U_hard_ex_t1"] / y["U_hard_ex_t1"] if y and y["U_hard_ex_t1"] else None
                x["A_ref"] = y["A"] if y else None
        # 12-round runs: R over rounds 1-8 and 9-12 against h of the same seed
        if r["info"].get("rounds") == 12 and ("h", s) in runs:
            h = runs[("h", s)]["rounds"]
            for lo, hi in ((1, 8), (9, 12)):
                ks = range(lo, hi + 1)
                if all(k in r["rounds"] and k in h for k in ks):
                    B.setdefault(f"{a}-s{s}-short", []).append(
                        {"rounds": [lo, hi], "R": sum(r["rounds"][k]["U_hard"] for k in ks) / sum(h[k]["U_hard"] for k in ks)})
    summ = {}
    for (a, s), r in sorted(runs.items()):
        summ[f"{a}-s{s}"] = {"rounds_done": len(r["rounds"]), "success_33_48": window_success(r),
                             "success_49_64": window_success(r, 49, 64),
                             "lik_gain_hard_train_64": lik_gain(r, r=64),
                             "success_1_48": window_success(r, 1, 48), "comp_success_33_48": window_success(r, kind="comp"),
                             "lik_gain_hard_train": lik_gain(r), "lik_gain_hard_heldout": lik_gain(r, "hard_heldout"),
                             "evals": {k: {n: v["pass@k"]["1"] for n, v in e["sets"].items()} for k, e in sorted(r["evals"].items())}}
    seeds = {}
    for (a, s) in runs:
        if a in ("h", "u", "usep") and summ[f"{a}-s{s}"]["success_33_48"] is not None:
            seeds.setdefault(a, []).append(summ[f"{a}-s{s}"]["success_33_48"])
    spread = [max(v) - min(v) for v in seeds.values() if len(v) > 1]
    N = max([3.0] + spread)
    tests = hypothesis_tests(B, summ, N, runs)
    json.dump({"blocks": B, "summary": summ, "noise_floor_N": N, "tests": tests}, open(OUT / "blocks.json", "w"), indent=1)
    lines = [f"# Block table (built by reports/build/analysis.py)\n", f"Noise floor N = {N:.1f} points.\n"]
    for k, bl in sorted(B.items()):
        lines.append(f"\n## {k}\n\n| block | U_hard | R | S | A | hard succ | comp succ | clip rate | hard tok | dist |\n|---|---|---|---|---|---|---|---|---|---|")
        f = lambda x, p=3: "-" if x is None else (f"{x:.{p}f}" if abs(x) >= 1e-3 or x == 0 else f"{x:.2e}")
        for x in bl:
            lines.append(f"| {x.get('block', x['rounds'])} | {f(x.get('U_hard'), 4)} | {f(x.get('R'), 2)} | {f(x.get('S'), 2)} | "
                         f"{f(x.get('A'), 5)} | {f(x.get('hard_success'))} | {f(x.get('comp_success'))} | {f(x.get('clip_rate'), 2)} | "
                         f"{f(x.get('hard_tok_mean'), 0)} | {f(x.get('dist_base'), 4)} |")
    lines.append("\n## Summary per run\n\n| run | rounds | success 33-48 | success 1-48 | puzzle 33-48 | lik gain train | lik gain held-out |\n|---|---|---|---|---|---|---|")
    for k, v in summ.items():
        g = lambda x, p=2: "-" if x is None else f"{x:.{p}f}"
        lines.append(f"| {k} | {v['rounds_done']} | {g(v['success_33_48'], 1)} | {g(v['success_1_48'], 1)} | {g(v['comp_success_33_48'], 1)} | "
                     f"{g(v['lik_gain_hard_train'], 4)} | {g(v['lik_gain_hard_heldout'], 4)} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"{len(runs)} runs; tables in {OUT}")


if __name__ == "__main__":
    main()
