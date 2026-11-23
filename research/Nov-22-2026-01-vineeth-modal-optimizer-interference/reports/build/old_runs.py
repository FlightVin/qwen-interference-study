#!/usr/bin/env python3
"""Analysis of the previous phase's 128-round GRPO runs (CPU only, standard library + numpy).

Reads, for the six runs hard/unrelated/related x seeds 0/1 (`<setup>-s<seed>-r128`), the round records
(`rounds.jsonl`, written by previous-phases/qwen-interference-study-phase-2/scripts/train_grpo.py with
per-step diagnostics from ri/grpo.py `Trainer.step` / `Trainer._update_terms`) and the sampled answers
(`samples/rNNN.jsonl.gz`), and writes `old_runs.json` (every number) and `old_runs.md` (tables).

Usage: python3 old_runs.py [DATA_ROOT] [--out OUT_DIR]
  DATA_ROOT defaults to ~/Desktop/Courses/deep-rl/project/babel-export/data/runs
  OUT_DIR   defaults to ../old_runs (next to this build/ directory)

Definitions (study PROJECT.md): block b = rounds 8(b-1)+1 .. 8b, 4 optimizer steps per round (32 steps).
  clip coefficient c_s = min(1, 1/(grad_norm_preclip_s + 1e-6)) (as in grpo.py).
  U_hard(X, block) = sum over the block's steps of update.norm_u_hard (hard-only run: update.norm_u).
  R(X) = U_hard(X) / U_hard(hard run, same seed, same block).
  Hard share (cumulative, from step 1 of the run) at step t = sum_{s<=t} (c_s n_h,s)^2 /
      sum_{s<=t} [(c_s n_h,s)^2 + (c_s n_c,s)^2];  S = sqrt(share at the block's last step).
  Hard share (beta2): e_x,t = b2 e_x,t-1 + (1-b2)(c_t n_x,t)^2, bias-corrected by 1-b2^t, b2 = 0.999;
      share = e_h/(e_h+e_c) at the block's last step; S_b2 = sqrt(share).
  A step has a hard gradient iff steps[k].hard.attempts > 0 (some hard attempt with nonzero advantage).
  R_arr(X) = [U_hard(X)/n_hard_steps(X)] / [U_hard(h)/n_hard_steps(h)].
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np

DEFAULT_ROOT = Path.home() / "Desktop/Courses/deep-rl/project/babel-export/data/runs"
RUNS = {f"{s[0]}{seed}": f"{s}-s{seed}-r128" for s in ("hard", "unrelated", "related") for seed in (0, 1)}
# short names: h0 h1 u0 u1 r0 r1
ORDER = ["h0", "h1", "u0", "u1", "r0", "r1"]
NROUNDS, SPR, BLOCK = 128, 4, 8
NBLK = NROUNDS // BLOCK
RANGES = {"1-48": (1, 48), "49-128": (49, 128), "1-128": (1, 128)}
B2 = 0.999


def load_rounds(run_dir: Path):
    recs = [json.loads(l) for l in (run_dir / "rounds.jsonl").read_text().splitlines() if l.strip()]
    rounds = [r["round"] for r in recs]
    check = {"n_records": len(recs), "rounds_1_to_128_once": sorted(rounds) == list(range(1, NROUNDS + 1))
             and len(set(rounds)) == len(rounds),
             "steps_per_round": sorted({len(r["steps"]) for r in recs})}
    recs.sort(key=lambda r: r["round"])
    return recs, check


def step_arrays(recs):
    """Per-step arrays (length 512, in training order)."""
    f = {k: [] for k in ("round", "hard_att", "comp_att", "n_h", "n_c", "n_tot", "gnorm", "coef", "has_u",
                         "u", "u_h", "u_c", "cos_uc_uh", "coef_logged", "du", "du_c", "du_h", "du_cf",
                         "sgd_c", "sgd_h", "cos_u_H", "cos_c_H", "cos_h_H", "comp_m_reset")}
    nan = float("nan")
    for r in recs:
        for s in r["steps"]:
            g = s["grad_norm_preclip"]
            u = s.get("update") or {}
            ok = bool(u) and "error" not in u
            num = lambda k: (u.get(k) if ok and u.get(k) is not None else nan)
            f["round"].append(r["round"])
            f["hard_att"].append(s["hard"]["attempts"])
            f["comp_att"].append(s["comp"]["attempts"])
            f["n_h"].append(s["norm_hard"])
            f["n_c"].append(s["norm_comp"])
            f["n_tot"].append(s["norm_total"])
            f["gnorm"].append(g)
            f["coef"].append(min(1.0, 1.0 / (g + 1e-6)))
            f["has_u"].append(ok)
            f["u"].append(num("norm_u"))
            f["u_h"].append(num("norm_u_hard"))
            f["u_c"].append(num("norm_u_comp"))
            f["cos_uc_uh"].append(num("cos_u_comp_hard"))
            f["coef_logged"].append(num("clip_coef"))
            f["du"].append(num("d_dot_u"))
            f["du_c"].append(num("d_dot_u_comp"))
            f["du_h"].append(num("d_dot_u_hard"))
            f["du_cf"].append(num("d_dot_u_comp_fresh"))
            f["sgd_c"].append(num("sgd_d_dot_comp"))
            f["sgd_h"].append(num("sgd_d_dot_hard"))
            f["cos_u_H"].append(num("cos_u_H"))
            f["cos_c_H"].append(s["cos_comp_H"] if s.get("cos_comp_H") is not None else nan)
            f["cos_h_H"].append(s["cos_hard_H"] if s.get("cos_hard_H") is not None else nan)
            f["comp_m_reset"].append(bool(u.get("comp_m_reset")) if ok else False)
    return {k: np.array(v) for k, v in f.items()}


def shares(a):
    xh = (a["coef"] * a["n_h"]) ** 2
    xc = (a["coef"] * a["n_c"]) ** 2
    ch, cc = np.cumsum(xh), np.cumsum(xc)
    cum = np.where(ch + cc > 0, ch / np.maximum(ch + cc, 1e-300), np.nan)
    eh = ec = 0.0
    b2 = np.empty_like(xh)
    for t in range(len(xh)):
        eh, ec = B2 * eh + (1 - B2) * xh[t], B2 * ec + (1 - B2) * xc[t]
        bc = 1 - B2 ** (t + 1)
        h, c = eh / bc, ec / bc
        b2[t] = h / (h + c) if h + c > 0 else np.nan
    return cum, b2


def sample_stats(run_dir: Path):
    """Per round: hard attempts' mean tokens, truncation rate, share without '\\boxed{', success; and
    companion success (from the samples, as a cross-check of rounds.jsonl)."""
    out = {}
    for r in range(1, NROUNDS + 1):
        p = run_dir / "samples" / f"r{r:03d}.jsonl.gz"
        if not p.exists():
            out[r] = None
            continue
        tok = trunc = nobox = corr = n = cn = cc = 0
        with gzip.open(p, "rt") as fh:
            for line in fh:
                x = json.loads(line)
                if x["key"].startswith("h"):
                    n += 1
                    tok += x["tokens"]
                    trunc += bool(x["truncated"])
                    nobox += "\\boxed{" not in x["text"]
                    corr += bool(x["correct"])
                else:
                    cn += 1
                    cc += bool(x["correct"])
        out[r] = {"n": n, "tokens": tok / n, "trunc": trunc / n, "nobox": nobox / n, "success": corr / n,
                  "comp_success": cc / cn if cn else None}
    return out


def blk_steps(b):           # step index slice of block b (0-based)
    return slice(b * BLOCK * SPR, (b + 1) * BLOCK * SPR)


def rng_steps(lo, hi):
    return slice((lo - 1) * SPR, hi * SPR)


def r6(x):
    if x is None:
        return None
    x = float(x)
    return None if math.isnan(x) else float(f"{x:.6g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root", nargs="?", default=str(DEFAULT_ROOT))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "old_runs"))
    a = ap.parse_args()
    root, out = Path(a.data_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    recs, arr, checks, smp, cum, b2s = {}, {}, {}, {}, {}, {}
    for k in ORDER:
        recs[k], checks[k] = load_rounds(root / RUNS[k])
        arr[k] = step_arrays(recs[k])
        cum[k], b2s[k] = shares(arr[k])
        smp[k] = sample_stats(root / RUNS[k])

    # segments: 16 blocks + 3 ranges
    segs = [(f"B{b + 1:02d}", 8 * b + 1, 8 * b + 8) for b in range(NBLK)] + [(n, lo, hi) for n, (lo, hi) in RANGES.items()]

    def uhard(k, sl):
        x = arr[k]
        v = (x["u"] if k.startswith("h") else x["u_h"])[sl]
        return float(np.sum(v)) if x["has_u"][sl].all() else None

    res = {"meta": {"data_root": str(root), "runs": RUNS, "blocks": "B01 = rounds 1-8, ..., B16 = rounds 121-128",
                    "beta2": B2},
           "checks": checks, "segments": {}}
    for name, lo, hi in segs:
        sl = rng_steps(lo, hi)
        last = hi * SPR - 1
        seg = {"rounds": [lo, hi], "runs": {}}
        for k in ORDER:
            x = arr[k]
            hs = x["hard_att"][sl] > 0
            cs = x["comp_att"][sl] > 0
            d = {"frac_hard_grad_steps": float(hs.mean()), "n_hard_grad_steps": int(hs.sum()),
                 "frac_comp_grad_steps": float(cs.mean()) if not k.startswith("h") else None,
                 "U_hard": uhard(k, sl),
                 "U_hard_excl_round1": (float(np.sum((x["u"] if k.startswith("h") else x["u_h"])[sl][x["round"][sl] > 1]))
                                        if x["has_u"][sl].all() else None),
                 "U_hard_on_hard_grad_steps": (float(np.sum((x["u"] if k.startswith("h") else x["u_h"])[sl][hs]))
                                               if x["has_u"][sl].all() else None),
                 "mean_norm_hard_preclip_on_hard_steps": float(x["n_h"][sl][hs].mean()) if hs.any() else None,
                 "mean_norm_comp_preclip_on_comp_steps": float(x["n_c"][sl][cs].mean()) if cs.any() else None,
                 "median_norm_hard_preclip_on_hard_steps": float(np.median(x["n_h"][sl][hs])) if hs.any() else None,
                 "median_norm_comp_preclip_on_comp_steps": float(np.median(x["n_c"][sl][cs])) if cs.any() else None,
                 "mean_grad_norm_preclip": float(x["gnorm"][sl].mean()),
                 "clip_rate": float((x["gnorm"][sl] > 1).mean()),
                 "mean_clip_coef": float(x["coef"][sl].mean())}
            if not k.startswith("h"):
                d["share_cum_end"] = float(cum[k][last])
                d["share_b2_end"] = float(b2s[k][last])
                d["S_cum"] = math.sqrt(cum[k][last])
                d["S_b2"] = math.sqrt(b2s[k][last])
                d["S_b2_mean_over_steps"] = float(np.nanmean(np.sqrt(b2s[k][sl])))
                # within-segment (non-cumulative) share
                xh = np.sum((x["coef"][sl] * x["n_h"][sl]) ** 2)
                xc = np.sum((x["coef"][sl] * x["n_c"][sl]) ** 2)
                d["share_within"] = float(xh / (xh + xc))
                # first-order projections on the hard direction d_H (raw: d_H not normalised)
                if x["has_u"][sl].all():
                    for f_, key in (("du_c", "sum_d_dot_u_comp"), ("du_h", "sum_d_dot_u_hard"), ("du", "sum_d_dot_u"),
                                    ("du_cf", "sum_d_dot_u_comp_fresh"), ("sgd_c", "sum_sgd_d_dot_comp"),
                                    ("sgd_h", "sum_sgd_d_dot_hard")):
                        d[key] = float(np.nansum(x[f_][sl]))
                    dn = x["du"][sl] / (x["cos_u_H"][sl] * x["u"][sl])    # |d_H| from cos_u_H
                    d["mean_norm_dH"] = float(np.nanmean(dn))
                    d["sum_dhat_dot_u_comp"] = float(np.nansum(x["du_c"][sl] / dn))
                    d["sum_dhat_dot_u_hard"] = float(np.nansum(x["du_h"][sl] / dn))
                else:
                    d["update_split_steps"] = int(x["has_u"][sl].sum())
                # SGD analogue for every run (no update split needed): projection of the clipped
                # companion gradient step on the unit hard direction, in units of lr:
                # d_hat . (-c g_c) = -c |g_c| cos(g_c, d_H)
                d["sum_sgd_unit_comp_per_lr"] = float(np.nansum(-x["coef"][sl] * x["n_c"][sl] * x["cos_c_H"][sl]))
            else:
                if x["has_u"][sl].all():
                    d["sum_d_dot_u_hard"] = float(np.nansum(x["du_h"][sl]))
                    d["sum_sgd_d_dot_hard"] = float(np.nansum(x["sgd_h"][sl]))
                    dn = x["du"][sl] / (x["cos_u_H"][sl] * x["u"][sl])
                    d["mean_norm_dH"] = float(np.nanmean(dn))
                    d["sum_dhat_dot_u_hard"] = float(np.nansum(x["du_h"][sl] / dn))
            d["sum_sgd_unit_hard_per_lr"] = float(np.nansum(-x["coef"][sl] * x["n_h"][sl] * x["cos_h_H"][sl]))
            # success (rounds.jsonl) and hard-answer behaviour (samples)
            rr = [r for r in recs[k] if lo <= r["round"] <= hi]
            d["hard_success"] = float(np.mean([r["hard_success"] for r in rr]))
            cs_ = [r["comp_success"] for r in rr if r["comp_success"] is not None]
            d["comp_success"] = float(np.mean(cs_)) if cs_ else None
            ss = [smp[k][r] for r in range(lo, hi + 1) if smp[k][r]]
            for f_ in ("tokens", "trunc", "nobox", "success"):
                d[f"hard_{f_}_samples"] = float(np.mean([s[f_] for s in ss])) if ss else None
            # truncation from rounds.jsonl groups (cross-check)
            d["hard_trunc_groups"] = float(np.mean([sum(g["truncated"] for g in r["groups"] if g["kind"] == "hard") /
                                                    sum(g["n"] for g in r["groups"] if g["kind"] == "hard") for r in rr]))
            seg["runs"][k] = d
        for s in ("0", "1"):
            h = seg["runs"]["h" + s]
            for j in ("u", "r"):
                d = seg["runs"][j + s]
                if h["U_hard"] and d["U_hard"] is not None:
                    d["R"] = d["U_hard"] / h["U_hard"]
                    d["R_arr"] = ((d["U_hard"] / d["n_hard_grad_steps"]) / (h["U_hard"] / h["n_hard_grad_steps"])
                                  if d["n_hard_grad_steps"] and h["n_hard_grad_steps"] else None)
                    d["R_excl_round1"] = (d["U_hard_excl_round1"] / h["U_hard_excl_round1"]) if lo == 1 else d["R"]
                    d["R_hardsteps_only"] = (d["U_hard_on_hard_grad_steps"] / h["U_hard_on_hard_grad_steps"])
                    d["R_over_S"] = d["R"] / d["S_cum"]
                    d["arrival_ratio"] = (d["n_hard_grad_steps"] / h["n_hard_grad_steps"]) if h["n_hard_grad_steps"] else None
        res["segments"][name] = seg

    # ---------------- sanity checks ----------------
    san = {}
    for k in ORDER:
        x = arr[k]
        m = x["has_u"] & (np.nan_to_num(x["u"]) > 0)
        c = {"rounds_check": checks[k], "update_split_steps": int(x["has_u"].sum()),
             "zero_update_steps": int((x["has_u"] & (np.nan_to_num(x["u"]) == 0)).sum()),
             "grad_spikes_gt10": [[int(x["round"][i]), int(i % SPR) + 1, r6(x["gnorm"][i]), r6(x["n_h"][i]), r6(x["n_c"][i])]
                                  for i in np.where(x["gnorm"] > 10)[0]]}
        if m.any():
            # |u|^2 = |u_c|^2 + |u_h|^2 + 2 cos(u_c,u_h)|u_c||u_h|  (u_h := u - u_c by construction)
            cosv = np.nan_to_num(x["cos_uc_uh"][m])
            pred = np.sqrt(x["u_c"][m] ** 2 + x["u_h"][m] ** 2 + 2 * cosv * x["u_c"][m] * x["u_h"][m])
            rel = np.abs(pred - x["u"][m]) / x["u"][m]
            c["norm_u_vs_parts_max_rel_err"] = float(rel.max())
            tri = (x["u"][m] <= x["u_c"][m] + x["u_h"][m] + 1e-12) & (x["u_h"][m] <= x["u"][m] + x["u_c"][m] + 1e-12)
            c["triangle_inequality_holds_frac"] = float(tri.mean())
            c["mean_cos_u_comp_hard"] = r6(np.nanmean(x["cos_uc_uh"][m])) if not k.startswith("h") else None
            c["clip_coef_logged_vs_recomputed_max_abs"] = float(np.nanmax(np.abs(x["coef_logged"][m] - x["coef"][m])))
            c["d_dot_u_eq_parts_max_abs"] = float(np.nanmax(np.abs(x["du"][m] - (np.nan_to_num(x["du_c"][m]) + x["du_h"][m]))))
            if k.startswith("h"):
                c["max_norm_u_comp_in_hard_run"] = float(np.nanmax(x["u_c"][m]))
            # u_h on steps with no hard gradient (momentum carry-over)
            nh = m & (x["hard_att"] == 0)
            c["mean_u_hard_on_no_hard_grad_steps"] = r6(np.mean((x["u"] if k.startswith("h") else x["u_h"])[nh])) if nh.any() else None
            c["mean_u_hard_on_hard_grad_steps"] = r6(np.mean((x["u"] if k.startswith("h") else x["u_h"])[m & (x["hard_att"] > 0)]))
            bad = m & (np.nan_to_num(x["cos_uc_uh"]) < -0.3)
            c["split_cancellation_steps_cos_lt_-0.3"] = [[int(x["round"][i]), int(i % SPR) + 1, r6(x["u"][i]), r6(x["u_h"][i]),
                                                          r6(x["u_c"][i]), r6(x["cos_uc_uh"][i])] for i in np.where(bad)[0]]
            c["comp_m_reset_rounds"] = sorted({int(r) for r in x["round"][x["comp_m_reset"]]})
            c["update_split_rounds"] = [int(x["round"][m].min()), int(x["round"][m].max())]
        # |g| reported vs norms of parts: norm_total vs grad_norm_preclip
        c["norm_total_vs_grad_norm_preclip_max_rel"] = float(np.max(np.abs(x["n_tot"] - x["gnorm"]) / np.maximum(x["gnorm"], 1e-12)))
        # norm_hard is 0 exactly when hard.attempts == 0
        c["norm_hard_zero_iff_no_hard_attempts"] = bool(np.all((x["n_h"] == 0) == (x["hard_att"] == 0)))
        # samples vs rounds.jsonl success
        dif = [abs(smp[k][r["round"]]["success"] - r["hard_success"]) for r in recs[k] if smp[k][r["round"]]]
        c["samples_rounds_missing"] = [r for r in range(1, NROUNDS + 1) if not smp[k][r]]
        c["samples_vs_rounds_hard_success_max_abs"] = float(max(dif)) if dif else None
        c["samples_hard_attempts_per_round"] = sorted({smp[k][r]["n"] for r in range(1, NROUNDS + 1) if smp[k][r]})
        san[k] = c
    # independent recomputation of R for unrelated seed 1, block 1 (plain loops over the raw file)
    def raw_U(run, lo, hi, field):
        tot = 0.0
        with open(root / RUNS[run] / "rounds.jsonl") as fh:
            for line in fh:
                rec = json.loads(line)
                if lo <= rec["round"] <= hi:
                    tot += sum(st["update"][field] for st in rec["steps"])
        return tot
    for run, (lo, hi) in (("u1", (1, 8)), ("r1", (49, 56))):
        Rind = raw_U(run, lo, hi, "norm_u_hard") / raw_U("h1", lo, hi, "norm_u")
        seg = res["segments"][f"B{(lo - 1) // 8 + 1:02d}"]["runs"][run]
        san[f"independent_R_{run}_rounds_{lo}_{hi}"] = {"independent": Rind, "pipeline": seg["R"], "abs_diff": abs(Rind - seg["R"])}
    res["sanity"] = san
    summ = {}
    for k in ("u1", "r1"):
        bl = [res["segments"][f"B{b + 1:02d}"]["runs"][k] for b in range(NBLK)]
        R_ = np.array([d["R"] for d in bl]); S_ = np.array([d["S_cum"] for d in bl]); A_ = np.array([d["arrival_ratio"] for d in bl])
        Rx = np.array([d["R_excl_round1"] for d in bl])
        summ[k] = {"R_over_S_per_block": (R_ / S_).tolist(), "R_excl_r1_over_S_per_block": (Rx / S_).tolist(),
                   "blocks_R_within_half_to_twice_S": int(np.sum((R_ >= 0.5 * S_) & (R_ <= 2 * S_))),
                   "blocks_1_6_R_le_0.5": int(np.sum(R_[:6] <= 0.5)),
                   "corr_R_S_blocks": float(np.corrcoef(R_, S_)[0, 1]), "corr_R_arrival_ratio_blocks": float(np.corrcoef(R_, A_)[0, 1]),
                   "corr_R_S_blocks_2_16": float(np.corrcoef(R_[1:], S_[1:])[0, 1]),
                   "corr_R_arrival_ratio_blocks_2_16": float(np.corrcoef(R_[1:], A_[1:])[0, 1])}
    res["summary"] = summ

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return r6(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o

    (out / "old_runs.json").write_text(json.dumps(clean(res), indent=1) + "\n")
    (out / "old_runs.md").write_text(markdown(res, segs))
    print(f"wrote {out / 'old_runs.json'} and {out / 'old_runs.md'}")


def fmt(x, p=2, sci=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.{p}e}" if sci else f"{x:.{p}f}"


def markdown(res, segs):
    S = res["segments"]
    L = ["# Previous phase, 128-round runs: update split, hard share, hard answers",
         "",
         f"Built by `reports/build/old_runs.py` from `{res['meta']['data_root']}` "
         "(runs `<setup>-s<seed>-r128`). Short names: h = Hard only, u = Unrelated, r = Related; digit = seed. "
         "Blocks B01..B16 = rounds 1–8 … 121–128 (32 optimizer steps each). Rows `1-48`, `49-128`, `1-128` "
         "aggregate the same quantities over those rounds (R: ratio of sums; S: at the range's last step). "
         "All numbers are in `old_runs.json`.",
         ""]

    def table(title, cols, rowfn, note):
        L.append(f"## {title}")
        L.append("")
        L.append("| " + " | ".join(["rounds"] + cols) + " |")
        L.append("|" + "---|" * (len(cols) + 1))
        for name, lo, hi in segs:
            lab = f"{lo}–{hi}" if name.startswith("B") else f"**{lo}–{hi}**"
            L.append("| " + " | ".join([lab] + rowfn(S[name]["runs"])) + " |")
        L.append("")
        L.append(note)
        L.append("")

    table("(a) R against S, seed 1 (the only seed with the update split from round 1)",
          ["U_hard h1", "R u1", "S u1", "S_b2 u1", "R/S u1", "R_arr u1", "R r1", "R* r1", "S r1", "S_b2 r1", "R_arr r1"],
          lambda r: [fmt(r["h1"]["U_hard"], 3), fmt(r["u1"].get("R")), fmt(r["u1"]["S_cum"]), fmt(r["u1"]["S_b2"]),
                     fmt(r["u1"].get("R_over_S")), fmt(r["u1"].get("R_arr")),
                     fmt(r["r1"].get("R")), fmt(r["r1"].get("R_excl_round1")), fmt(r["r1"]["S_cum"]), fmt(r["r1"]["S_b2"]),
                     fmt(r["r1"].get("R_arr"))],
          "U_hard = Σ over the block's steps of `update.norm_u_hard` (h1: `update.norm_u`); R = U_hard(X)/U_hard(h1); "
          "S = √(cumulative clipped hard share at the block's last step), S_b2 = √(β2=0.999 EMA share, bias-corrected); "
          "R_arr = R divided by (steps with a hard gradient in X / in h1). R* = R without round 1, whose first Adam step "
          "(t=1) splits into huge cancelling parts in r1 (|u|=0.074, |u_h|=|u_c|=0.78, cos −0.996); differs from R only in rows "
          "starting at round 1. Block correlations and R/S per block: `summary` in the JSON.")
    table("(a2) Fraction of optimizer steps with a hard gradient (hard.attempts > 0)",
          ORDER, lambda r: [fmt(r[k]["frac_hard_grad_steps"]) for k in ORDER],
          "Fraction of the segment's steps whose hard group had any nonzero-advantage attempt (32 steps per block). "
          "U_hard also counts momentum-carried hard updates on the other steps.")
    table("(b) Hard share of the clipped squared gradient norm (cumulative / β2-weighted)",
          ["u0", "u1", "r0", "r1", "within u1", "within r1"],
          lambda r: [f"{fmt(r[k]['share_cum_end'], 3)} / {fmt(r[k]['share_b2_end'], 3)}" for k in ("u0", "u1", "r0", "r1")]
          + [fmt(r[k]["share_within"], 3) for k in ("u1", "r1")],
          "Share = Σ(c·|g_h|)² / Σ[(c·|g_h|)² + (c·|g_c|)²] from step 1 to the segment's last step (cumulative) and its "
          "β2=0.999 EMA form, c = min(1, 1/(grad_norm_preclip+1e-6)); 'within' = the same sum restricted to the segment.")
    table("(b2) Mean pre-clip gradient norms and clip rate: |g_h| / |g_c| / clip rate",
          ORDER,
          lambda r: [f"{fmt(r[k]['median_norm_hard_preclip_on_hard_steps'])} / {fmt(r[k]['median_norm_comp_preclip_on_comp_steps'])}"
                     f" / {fmt(r[k]['clip_rate'])}" for k in ORDER],
          "|g_h| = median `norm_hard` over steps with a hard gradient; |g_c| = median `norm_comp` over steps with a companion "
          "gradient (medians, because single spikes up to 2.2e10 make means meaningless; means and the spike list are in the JSON); "
          "clip rate = fraction of all steps with `grad_norm_preclip` > 1.")
    table("(c) Projections on the unit hard direction d_H/|d_H|, summed per segment (×1e-4)",
          ["d̂·u_comp r1", "d̂·u_comp u1", "d̂·u_hard r1", "d̂·u_hard u1", "d̂·u_hard h1", "sgd d·comp r1 (×1e-6)",
           "sgd d·comp u1 (×1e-6)", "‖d_H‖ r1", "‖d_H‖ u1"],
          lambda r: [fmt(r["r1"].get("sum_dhat_dot_u_comp", float("nan")) * 1e4), fmt(r["u1"].get("sum_dhat_dot_u_comp", float("nan")) * 1e4),
                     fmt(r["r1"].get("sum_dhat_dot_u_hard", float("nan")) * 1e4), fmt(r["u1"].get("sum_dhat_dot_u_hard", float("nan")) * 1e4),
                     fmt(r["h1"].get("sum_dhat_dot_u_hard", float("nan")) * 1e4),
                     fmt(r["r1"].get("sum_sgd_d_dot_comp", float("nan")) * 1e6), fmt(r["u1"].get("sum_sgd_d_dot_comp", float("nan")) * 1e6),
                     fmt(r["r1"].get("mean_norm_dH")), fmt(r["u1"].get("mean_norm_dH"))],
          "Σ `update.d_dot_u_comp`/|d_H|, Σ `update.d_dot_u_hard`/|d_H| per step (raw sums without the division are in the JSON; d_H = ascent direction of the correct-solution log-likelihood, "
          "recomputed every 5 rounds; positive = toward the hard solutions), Σ `update.sgd_d_dot_comp` (plain-SGD step, same lr); "
          "|d_H| = d·u/(cos_u_H·|u|), segment mean (it grows ~70x in r1, so raw sums are dominated by late blocks). "
          "Seed 0 has no update split (r0 only from round 116, after a companion-momentum reset; its block-16 sums are in the JSON); see (c2).")
    table("(c2) SGD analogue for all joint runs: Σ −c·|g_c|·cos(g_c, d_H) / Σ −c·|g_h|·cos(g_h, d_H)",
          ["u0", "u1", "r0", "r1", "h0 (hard)", "h1 (hard)"],
          lambda r: [f"{fmt(r[k]['sum_sgd_unit_comp_per_lr'], 3)} / {fmt(r[k]['sum_sgd_unit_hard_per_lr'], 3)}"
                     for k in ("u0", "u1", "r0", "r1")] + [fmt(r[k]["sum_sgd_unit_hard_per_lr"], 3) for k in ("h0", "h1")],
          "Projection of the clipped companion (resp. hard) gradient step on the unit hard direction, per unit lr, "
          "from `cos_comp_H`, `cos_hard_H`, `norm_comp`, `norm_hard` (available for both seeds); positive = toward the hard solutions.")
    table("(d) Hard answers: mean tokens / truncated / no `\\boxed{` / success",
          ORDER,
          lambda r: [f"{fmt(r[k]['hard_tokens_samples'], 0)} / {fmt(r[k]['hard_trunc_samples'], 3)} / "
                     f"{fmt(r[k]['hard_nobox_samples'], 3)} / {fmt(r[k]['hard_success_samples'], 3)}" for k in ORDER],
          "From `samples/rNNN.jsonl.gz`, keys `h*` (64 hard attempts per round), averaged over the segment's rounds: "
          "mean `tokens`, fraction `truncated`, fraction whose text lacks `\\boxed{`, fraction `correct`.")
    table("(e) Training success per segment: hard / companion",
          ORDER,
          lambda r: [fmt(r[k]["hard_success"], 3) + ("" if r[k]["comp_success"] is None else f" / {fmt(r[k]['comp_success'], 3)}")
                     for k in ORDER],
          "Mean over the segment's rounds of `hard_success` (64 hard attempts) and `comp_success` (64 companion attempts) "
          "from rounds.jsonl.")
    # sanity
    L.append("## Sanity checks")
    L.append("")
    san = res["sanity"]
    for k in ORDER:
        c = san[k]
        s = (f"- {k}: rounds 1..128 once = {c['rounds_check']['rounds_1_to_128_once']}, steps/round {c['rounds_check']['steps_per_round']}; "
             f"update split on {c['update_split_steps']} steps")
        if c["update_split_steps"]:
            s += (f" (rounds {c['update_split_rounds'][0]}–{c['update_split_rounds'][1]}); "
                  f"max rel. error of |u| from parts and cos(u_c,u_h) {c['norm_u_vs_parts_max_rel_err']:.1e}; "
                  f"logged vs recomputed clip coef max diff {c['clip_coef_logged_vs_recomputed_max_abs']:.1e}; "
                  f"mean |u_h| on steps without / with a hard gradient {c['mean_u_hard_on_no_hard_grad_steps']} / "
                  f"{c['mean_u_hard_on_hard_grad_steps']}")
            if c["comp_m_reset_rounds"]:
                s += f"; companion momentum reset at round(s) {c['comp_m_reset_rounds']}"
        s += (f"; |norm_total − grad_norm_preclip|/norm max {c['norm_total_vs_grad_norm_preclip_max_rel']:.1e}; "
              f"samples vs rounds.jsonl hard success max diff {c['samples_vs_rounds_hard_success_max_abs']}; "
              f"missing sample rounds {c['samples_rounds_missing'] or 'none'}.")
        L.append(s)
    for key in [k for k in san if k.startswith("independent_R")]:
        v = san[key]
        L.append(f"- {key}: independent {v['independent']:.6f} vs pipeline {v['pipeline']:.6f}.")
    L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
