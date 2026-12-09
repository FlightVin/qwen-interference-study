"""Computations for the intermediate Phase A report. Pure functions on plain lists/dicts (the run dicts built by
data.py). Pre-registered definitions are imported from code/boi/analysis.py (as `preg`) and not changed.

Missing values are None and stay None: nothing missing is ever counted as 0.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_STUDY = Path(__file__).resolve().parents[3]
if str(_STUDY / "code") not in sys.path:
    sys.path.insert(0, str(_STUDY / "code"))
from boi import analysis as preg  # noqa: E402  (pre-registered helpers: paired_effect, blocks, stalls, reach, ...)

BLOCK = preg.BLOCK            # 8 rounds
STEPS_PER_ROUND = 4
BOOT_SEED = 20261209
BOOT_B = 2000
BOOT_BLOCK = 8
MIN_R = 16                    # an effect needs >= 2 bootstrap blocks of shared rounds
CONTRASTS = [  # name, condition, reference
    ("interference", "HR", "H"),
    ("intervention", "HRsep", "HR"),
    ("residual", "HRsep", "H"),
]
CONTRAST_LABEL = {"interference": "interference (HR - H)", "intervention": "intervention (HRsep - HR)",
                  "residual": "residual (HRsep - H)", "replicate": "replicate noise (H rep - H)"}


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# ---------------------------------------------------------------------------------------------- series
def series(run, task="math", field="success"):
    """Per-round values for rounds 1..last_valid (index 0 = round 1). None where the task has no record."""
    if run is None:
        return []
    out = []
    for r in run["rounds"]:
        rec = r.get(task)
        out.append(rec.get(field) if rec else None)
    return out


def n_valid(run):
    return run["last_valid_round"] if run is not None else 0


# ---------------------------------------------------------------------------------------------- contrasts
def paired_diffs(x, ref, R):
    """Per-round paired difference x[r] - ref[r] for r = 1..R in percentage points; None if not computable."""
    if R is None or R <= 0 or len(x) < R or len(ref) < R:
        return None
    if any(v is None for v in x[:R]) or any(v is None for v in ref[:R]):
        return None
    return [100.0 * (x[i] - ref[i]) for i in range(R)]


def effect(x, ref, R):
    """Primary endpoint over rounds 1..R: mean(x - ref) in points, via the pre-registered paired_effect."""
    if paired_diffs(x, ref, R) is None:
        return None
    return preg.paired_effect(ref[:R], x[:R])   # paired_effect(h, hr) = 100 * mean(hr - h)


def mbb_means(d, block=BOOT_BLOCK, B=BOOT_B, seed=BOOT_SEED):
    """Moving-block bootstrap of the mean of a series d: B resampled means. Blocks of `block` consecutive
    values, start uniform on 0..n-block, concatenated and cut to length n. Deterministic for a given seed."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    L = min(block, n)
    nb = math.ceil(n / L)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - L + 1, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(B, nb * L)[:, :n]
    return d[idx].mean(axis=1)


def ci_from(means, level=0.95):
    a = (1 - level) / 2
    lo, hi = np.percentile(means, [100 * a, 100 * (1 - a)])
    return float(lo), float(hi)


def contrast_at(x_run, ref_run, R, seed=BOOT_SEED, task="math"):
    """One paired contrast at horizon R. Returns dict with effect, 95% moving-block interval, or reason."""
    nx, nr = n_valid(x_run), n_valid(ref_run)
    out = {"R": R, "n_valid_x": nx, "n_valid_ref": nr}
    if x_run is None or ref_run is None:
        which = [w for w, r in (("condition run", x_run), ("reference run", ref_run)) if r is None]
        out.update(effect=None, reason=" and ".join(which) + " absent from export (no data yet)")
        return out
    if nx == 0 or nr == 0:
        out.update(effect=None, reason=f"no valid rounds (valid: {nx} and {nr})")
        return out
    if R is None or R <= 0:
        out.update(effect=None, reason="no common valid rounds")
        return out
    if nx < R or nr < R:
        out.update(effect=None, reason=f"needs {R} valid rounds; have {nx} and {nr}")
        return out
    if R < MIN_R:
        out.update(effect=None, reason=f"only {R} shared rounds (< {MIN_R}); no effect reported")
        return out
    d = paired_diffs(series(x_run, task), series(ref_run, task), R)
    if d is None:
        out.update(effect=None, reason="missing per-round values")
        return out
    e = effect(series(x_run, task), series(ref_run, task), R)
    bm = mbb_means(d, seed=seed)
    lo, hi = ci_from(bm)
    out.update(effect=e, ci95=[lo, hi], boot_sd=float(np.std(bm, ddof=1)), reason=None,
               _boot=bm)
    return out


def item_pairing(x_run, ref_run, R):
    """Check that paired runs sampled the same math items in rounds 1..R (same seed schedule)."""
    bad = []
    for a, b in zip(x_run["rounds"][:R], ref_run["rounds"][:R]):
        if (a.get("math") or {}).get("items") != (b.get("math") or {}).get("items"):
            bad.append(a["round"])
    return bad


def contrast_table(runs, optimizers, seeds, horizons=(64, 96)):
    """All contrasts per optimizer and seed at fixed horizons and at the common max; plus seed means."""
    rows = []
    for opt in optimizers:
        for name, cx, cr in CONTRASTS:
            per_h = {}
            for s in seeds:
                xr = runs.get(f"A-{opt}-{cx}-s{s}")
                rr = runs.get(f"A-{opt}-{cr}-s{s}")
                cm = min(n_valid(xr), n_valid(rr)) if xr is not None and rr is not None else 0
                for hz in list(horizons) + ["common_max"]:
                    R = cm if hz == "common_max" else hz
                    c = contrast_at(xr, rr, R, seed=BOOT_SEED + 10 * s)
                    c["pairing_mismatch_rounds"] = item_pairing(xr, rr, R) if c.get("effect") is not None else []
                    per_h.setdefault(hz, {})[s] = c
            for hz, by_s in per_h.items():
                for s, c in by_s.items():
                    rows.append({"optimizer": opt, "contrast": name, "horizon": hz, "seed": s,
                                 **{k: v for k, v in c.items() if not k.startswith("_")}})
                avail = [c for c in by_s.values() if c.get("effect") is not None]
                Rs = {c["R"] for c in avail}
                mean_row = {"optimizer": opt, "contrast": name, "horizon": hz, "seed": "mean",
                            "n_seeds": len(avail)}
                if len(avail) == len(seeds) and len(Rs) == 1:
                    bm = np.mean([c["_boot"] for c in avail], axis=0)
                    lo, hi = ci_from(bm)
                    mean_row.update(R=avail[0]["R"], effect=float(np.mean([c["effect"] for c in avail])),
                                    ci95=[lo, hi], reason=None,
                                    seed_effects=[float(c["effect"]) for c in avail])
                elif len(avail) == len(seeds):
                    # seeds reach different common maxima: recompute both seeds at the smaller one
                    Rm = min(Rs)
                    cs = [contrast_at(runs.get(f"A-{opt}-{cx}-s{s}"), runs.get(f"A-{opt}-{cr}-s{s}"), Rm,
                                      seed=BOOT_SEED + 10 * s) for s in seeds]
                    bm = np.mean([c["_boot"] for c in cs], axis=0)
                    lo, hi = ci_from(bm)
                    mean_row.update(R=Rm, effect=float(np.mean([c["effect"] for c in cs])), ci95=[lo, hi],
                                    seed_effects=[float(c["effect"]) for c in cs],
                                    reason=f"seeds recomputed at the smaller common horizon R={Rm}")
                else:
                    mean_row.update(R=None, effect=None,
                                    reason=f"{len(avail)} of {len(seeds)} seeds available; no seed mean")
                rows.append(mean_row)
    return rows


def replicate_contrast(runs):
    a, b = runs.get("A-adam-H-s0-rep"), runs.get("A-adam-H-s0")
    out = []
    if a is None or b is None:
        return [{"contrast": "replicate", "available": False,
                 "reason": "A-adam-H-s0 and/or A-adam-H-s0-rep absent from export"}]
    cm = min(n_valid(a), n_valid(b))
    for hz in (64, 96, "common_max"):
        R = cm if hz == "common_max" else hz
        c = contrast_at(a, b, R)
        out.append({"contrast": "replicate", "available": c.get("effect") is not None, "horizon": hz,
                    **{k: v for k, v in c.items() if not k.startswith("_")}})
    return out


# ---------------------------------------------------------------------------------------------- stalls, reach
def episodes(flag_pairs):
    """Flagged block pairs (1-based first block) -> sorted maximal runs of consecutive flagged blocks."""
    blocks_ = sorted({b for p in flag_pairs for b in (p, p + 1)})
    eps, cur = [], []
    for b in blocks_:
        if cur and b == cur[-1] + 1:
            cur.append(b)
        else:
            if cur:
                eps.append(cur)
            cur = [b]
    if cur:
        eps.append(cur)
    return eps


def stall_summary(h, x, rise_pts, gap_pts):
    """Stall rule (pre-registered) on full 8-round blocks of the common horizon. Onset = first flagged block,
    duration = blocks in the first episode, depth = largest gap H - X (points) in any episode, recovery = first
    block after the first episode with gap below gap_pts (None = not observed within the horizon)."""
    n = min(len(h), len(x))
    n -= n % BLOCK
    if n < 2 * BLOCK:
        return {"n_blocks": n // BLOCK, "pairs": [], "episodes": [], "onset": None, "duration_blocks": None,
                "depth_pts": None, "recovery_block": None, "note": "fewer than two full blocks"}
    hh, xx = h[:n], x[:n]
    pairs = preg.stalls(hh, xx, rise_pts=rise_pts, gap_pts=gap_pts)
    eps = episodes(pairs)
    bh = [100 * v for v in preg.blocks(hh)]
    bx = [100 * v for v in preg.blocks(xx)]
    gaps = [a - b for a, b in zip(bh, bx)]
    out = {"n_blocks": n // BLOCK, "pairs": pairs, "episodes": eps, "gap_by_block_pts": gaps}
    if eps:
        first = eps[0]
        rec = None
        for b in range(first[-1] + 1, len(gaps) + 1):
            if gaps[b - 1] < gap_pts:
                rec = b
                break
        out.update(onset=first[0], duration_blocks=len(first),
                   depth_pts=max(gaps[b - 1] for e in eps for b in e), recovery_block=rec)
    else:
        out.update(onset=None, duration_blocks=None, depth_pts=None, recovery_block=None)
    return out


def reach_summary(x, thr):
    """First block b with blocks b and b+1 both >= thr (pre-registered `reach`), censored at the observed
    number of full blocks."""
    n = len(x) - len(x) % BLOCK
    if n < 2 * BLOCK or any(v is None for v in x[:n]):
        return {"block": None, "censored_at_block": n // BLOCK, "computable": n >= 2 * BLOCK}
    b = preg.reach(x[:n], thr)
    return {"block": b, "censored_at_block": None if b is not None else n // BLOCK, "computable": True}


# ---------------------------------------------------------------------------------------------- held-out
HO_BOOT_B = 2000


def pass1_ci(per_item, draws, seed=BOOT_SEED, B=HO_BOOT_B, level=0.95):
    """95% percentile interval of pass@1 from a bootstrap over items (per_item = successes out of `draws`).
    Reflects item sampling only, not seed-to-seed or draw noise beyond the items' own counts."""
    if not per_item or not draws:
        return None
    k = np.array([v for v in per_item.values() if v is not None], dtype=float) / float(draws)
    if k.size == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k.size, size=(B, k.size))
    m = k[idx].mean(axis=1)
    a = (1 - level) / 2
    return [float(np.quantile(m, a)), float(np.quantile(m, 1 - a))]


def heldout_paired(x_run, ref_run, set_name, rnd, seed=BOOT_SEED, B=HO_BOOT_B, level=0.95):
    """Paired-by-item held-out difference (x - ref) at one eval round: mean over the shared items of the per-item
    success-rate difference, with a 95% bootstrap over items. None when either eval is missing."""
    ex = next((e for e in (x_run or {}).get("evals", []) if e["round"] == rnd), None)
    er = next((e for e in (ref_run or {}).get("evals", []) if e["round"] == rnd), None)
    if ex is None or er is None:
        return None
    sx, sr = ex["sets"].get(set_name) or {}, er["sets"].get(set_name) or {}
    px, pr = sx.get("per_item") or {}, sr.get("per_item") or {}
    keys = sorted(k for k in px if k in pr and px[k] is not None and pr[k] is not None)
    if not keys or not sx.get("draws") or not sr.get("draws"):
        return None
    d = np.array([px[k] / sx["draws"] - pr[k] / sr["draws"] for k in keys], dtype=float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, d.size, size=(B, d.size))].mean(axis=1)
    a = (1 - level) / 2
    return {"diff": float(d.mean()), "ci95": [float(np.quantile(m, a)), float(np.quantile(m, 1 - a))],
            "n_items": int(d.size)}


def heldout_rows(run, baseline):
    rows = []
    for e in ([{"round": 0, "sets": baseline.get("sets", {})}] if baseline else []) + list(run["evals"] if run else []):
        row = {"round": e["round"]}
        for name, st in e["sets"].items():
            row[f"{name}.pass1"] = st.get("pass1")
            row[f"{name}.truncation"] = st.get("truncation")
            row[f"{name}.mean_tokens"] = st.get("mean_tokens")
            row[f"{name}.ci95"] = pass1_ci(st.get("per_item"), st.get("draws"))
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------- signal
def zero_math_steps(steps):
    """Steps with no math gradient: math 'nonzero' (answers with nonzero advantage) == 0."""
    return [s for s in steps if (s.get("math") or {}).get("nonzero") == 0]


def signal_blocks(run, item_base=None, size_rounds=16):
    """Per block of `size_rounds` rounds: zero-math-gradient step fraction, mixed-group fractions, expected
    mixed fraction from baseline draws (math), mean u_norm on zero-math vs other steps (post hoc)."""
    out = []
    R = n_valid(run)
    for b0 in range(0, R, size_rounds):
        rlo, rhi = b0 + 1, min(b0 + size_rounds, R)
        rs = [r for r in run["rounds"] if rlo <= r["round"] <= rhi]
        st = [s for s in run["steps"] if rlo <= s["round"] <= rhi]
        z = zero_math_steps(st)
        nz = [s for s in st if (s.get("math") or {}).get("nonzero") not in (0, None)]
        row = {"block": b0 // size_rounds + 1, "rounds": [rlo, rhi], "n_rounds": len(rs), "n_steps": len(st),
               "complete_block": len(rs) == size_rounds and len(st) == size_rounds * STEPS_PER_ROUND,
               "zero_math_frac": len(z) / len(st) if st else None,
               "u_norm_zero_math": _mean([s.get("u_norm") for s in z]),
               "u_norm_other": _mean([s.get("u_norm") for s in nz]),
               "n_zero_math": len(z)}
        for task in ("math", "puzzle"):
            recs = [r[task] for r in rs if r.get(task)]
            row[f"{task}_mixed_frac"] = (sum(x["mixed"] for x in recs) / sum(len(x["k"]) for x in recs)) if recs else None
            row[f"{task}_success"] = _mean([x["success"] for x in recs]) if recs else None
        if run.get("cond") in ("HR", "HRsep"):
            row["zero_math_with_puzzle_grad_frac"] = (
                sum(1 for s in z if (s.get("puzzle") or {}).get("nonzero", 0) > 0) / len(z)) if z else None
            row["zero_puzzle_frac"] = (sum(1 for s in st if (s.get("puzzle") or {}).get("nonzero") == 0) / len(st)) if st else None
        if item_base is not None:
            exp, miss = [], 0
            for r in rs:
                for it in (r.get("math") or {}).get("items", []):
                    b = item_base["math"].get(it)
                    if b is None:
                        miss += 1
                    else:
                        exp.append(preg.mixed_expected(b["k"] / b["n"]))
            row["math_mixed_expected_baseline"] = _mean(exp)
            row["math_items_without_baseline"] = miss
        out.append(row)
    return out


# ---------------------------------------------------------------------------------------------- mechanism
MECH_MEAN_KEYS = ["cos_HR", "pre_cos", "cos_uH_uR", "mom_cos_HR", "m_cos_HR", "abs_overlap_HR", "neg_coord_frac",
                  "share_norm_H", "share_sq_H", "share_norm_H_clipped", "s_coord", "ema_share_H", "mom_share_H",
                  "clip_coef", "clip_coef_H", "clip_coef_R", "clip_coef_shared_cf", "clip_coef_H_alone",
                  "gH_norm", "gR_norm", "g_norm_preclip", "u_norm", "uH_norm_attr", "uR_norm_attr", "rel_motion",
                  "attr_coverage"]
MECH_FRAC_KEYS = ["clipped", "clipped_H", "clipped_R"]


def _present(steps, key):
    return [s[key] for s in steps if s.get(key) is not None]


def mech_blocks(run, size_rounds=BLOCK):
    """Per 8-round block (32 steps): mean of each logged diagnostic over the steps where it is not null (n given),
    and frequencies of boolean clip flags; counterfactual shared-clip frequency for HRsep."""
    out = []
    R = n_valid(run)
    for b0 in range(0, R - R % size_rounds, size_rounds):
        st = [s for s in run["steps"] if b0 < s["round"] <= b0 + size_rounds]
        row = {"block": b0 // size_rounds + 1, "rounds": [b0 + 1, b0 + size_rounds], "n_steps": len(st)}
        for k in MECH_MEAN_KEYS:
            v = _present(st, k)
            if v:
                row[k] = sum(v) / len(v)
                row[f"n_{k}"] = len(v)
        for k in MECH_FRAC_KEYS:
            v = _present(st, k)
            if v:
                row[f"{k}_freq"] = sum(bool(x) for x in v) / len(v)
        v = _present(st, "clip_coef_shared_cf")
        if v:
            row["shared_cf_clip_freq"] = sum(1 for x in v if x < 1.0) / len(v)
        v = _present(st, "clip_coef_H_alone")
        if v:
            row["H_alone_clip_freq"] = sum(1 for x in v if x < 1.0) / len(v)
        out.append(row)
    return out


def mech_pooled(run_list):
    """Pooled over all valid steps of the given runs: mean of each diagnostic (non-null), n."""
    st = [s for r in run_list for s in r["steps"]]
    row = {"n_steps": len(st)}
    for k in MECH_MEAN_KEYS:
        v = _present(st, k)
        row[k] = sum(v) / len(v) if v else None
        row[f"n_{k}"] = len(v)
    for k in MECH_FRAC_KEYS:
        v = _present(st, k)
        row[f"{k}_freq"] = sum(bool(x) for x in v) / len(v) if v else None
    v = _present(st, "clip_coef_shared_cf")
    row["shared_cf_clip_freq"] = sum(1 for x in v if x < 1.0) / len(v) if v else None
    return row


def norm_ratio_blocks(steps_ref, steps_x, num_key="uH_norm_attr", den_key="u_norm", share_key=None,
                      size_steps=32):
    """Per block of 32 steps (8 rounds), paired by step index t: sum ||u_H|| (x run) / sum ||u|| (reference H run),
    silence included. Steps where either value is missing are excluded from BOTH sums and counted
    (never treated as 0). Mirrors preg.sqrt_test, which treats a missing u_H as 0."""
    H = {s["t"]: s for s in steps_ref}
    X = {s["t"]: s for s in steps_x}
    T = sorted(set(H) & set(X))
    out = []
    for b in range(0, len(T) - size_steps + 1, size_steps):
        ts = T[b:b + size_steps]
        ok = [t for t in ts if X[t].get(num_key) is not None and H[t].get(den_key) is not None]
        num = sum(X[t][num_key] for t in ok)
        den = sum(H[t][den_key] for t in ok)
        row = {"block": b // size_steps + 1, "t": [ts[0], ts[-1]], "n_steps_used": len(ok),
               "n_steps_missing": len(ts) - len(ok), "ratio": num / den if den > 0 else None}
        if share_key:
            ss = [X[t][share_key] for t in ts if X[t].get(share_key) is not None]
            s = sum(ss) / len(ss) if ss else None
            row.update(s=s, sqrt_s=math.sqrt(s) if s is not None else None, n_s=len(ss))
        out.append(row)
    return out


# ---------------------------------------------------------------------------------------------- cost
def cost_summary(run):
    rs = run["rounds"]
    sec = [r.get("seconds") for r in rs]
    tok = [r.get("gen_tokens") for r in rs]
    ev = [e.get("seconds") for e in run["evals"]]
    return {"valid_rounds": n_valid(run),
            "mean_gen_tokens_per_round": _mean(tok),
            "mean_seconds_per_round": _mean(sec),
            "gpu_hours_valid_rounds": (sum(x for x in sec if x is not None) + sum(x for x in ev if x is not None)) / 3600,
            "gpu_hours_logged_incl_dropped": (run["logged_round_seconds"] + run["logged_eval_seconds"]) / 3600,
            "rounds_missing_seconds": sum(1 for x in sec if x is None),
            "eval_hours_valid": sum(x for x in ev if x is not None) / 3600,
            "mean_math_tokens_per_answer": _mean([(r.get("math") or {}).get("mean_tokens") for r in rs]),
            "mean_puzzle_tokens_per_answer": _mean([(r.get("puzzle") or {}).get("mean_tokens") for r in rs])}


def cumulative_tokens_before(run):
    """Generated tokens (all tasks) consumed before round r's samples, r = 1..n (round 1 -> 0)."""
    out, c = [], 0
    for r in run["rounds"]:
        out.append(c)
        g = r.get("gen_tokens")
        if g is None:
            return out          # stop: never guess a missing count
        c += g
    return out
