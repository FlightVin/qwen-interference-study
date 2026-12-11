"""Regenerate every table (build/out/) and figure (build/figures/) of the intermediate Phase A report.

Run from the study folder:
  ~/.venvs/qis-analysis/bin/python reports/intermediate/build/make_all.py --export artifacts/results/boi-A-export1/export
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

BUILD = Path(__file__).resolve().parent
sys.path.insert(0, str(BUILD))

import analysis as A  # noqa: E402
import data as D  # noqa: E402
import figures as F  # noqa: E402

OUT = BUILD / "out"
FIG = BUILD / "figures"
THRESHOLDS = [(2.0, 5.0, "pre-registered"), (1.0, 3.0, "sensitivity"), (3.0, 7.0, "sensitivity")]


# ---------------------------------------------------------------------------------------------- io helpers
def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o


def write_json(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(_clean(obj), indent=1) + "\n")


def write_md(name, text):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(text.rstrip() + "\n")


def f(v, nd=2, pct=False):
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int,)) and not pct:
        return str(v)
    x = 100 * v if pct else v
    return f"{x:.{nd}f}"


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------- sections
def expected_ids():
    ids = [D.run_id(o, c, s) for o in D.OPTIMIZERS for c in D.CONDS for s in D.SEEDS]
    return ids + ["A-adam-H-s0-rep"]


def status_of(r):
    if r is None:
        return "not started (absent from export)"
    if r["last_valid_round"] == 0:
        return "no valid rounds"
    return "DONE" if r["done"] else "incomplete"


def coverage(runs, exp, validity):
    rows = []
    for rid in expected_ids():
        r = runs.get(rid)
        meta = D.parse_run_id(rid)
        rows.append({"run": rid, "optimizer": meta["opt"], "condition": meta["cond"], "seed": meta["seed"],
                     "replicate": meta["rep"], "status": status_of(r),
                     "logged_rounds": r["logged_last_round"] if r else 0,
                     "valid_rounds": r["last_valid_round"] if r else 0,
                     "validity_rule_applied": bool(r and r["validity_listed"]),
                     "rounds_dropped": r["dropped_rounds"] if r else 0,
                     "last_heldout_eval_round": (r["eval_rounds"][-1] if r and r["eval_rounds"] else None),
                     "valid_steps": len(r["steps"]) if r else 0,
                     "done": bool(r and r["done"])})
    extra = sorted(set(runs) - set(expected_ids()))
    md = [f"# Coverage (export {exp['manifest_time']})", "",
          "Valid rounds = last round of the contiguous logged prefix, capped by build/validity.json "
          "(rounds after a run's last committed checkpoint are dropped; they will be recomputed). "
          "Only valid rounds, steps, groups and evals are used anywhere in this build.", "",
          table(["run", "optimizer", "condition", "seed", "status", "logged rounds", "valid rounds", "dropped",
                 "last held-out eval", "valid steps"],
                [[r["run"], r["optimizer"], r["condition"], r["seed"], r["status"], r["logged_rounds"],
                  r["valid_rounds"], r["rounds_dropped"], f(r["last_heldout_eval_round"]), r["valid_steps"]]
                 for r in rows])]
    if extra:
        md += ["", "Runs in the export outside the planned Phase A set (not analysed): " + ", ".join(extra)]
    for rid, sub in sorted((exp.get("substitutes") or {}).items()):
        md += ["", f"{rid}: analysed from an archived earlier attempt ({sub['valid_rounds']} valid rounds). That attempt "
               f"ended when a checkpoint write failed after its last logged round; the run then resumed from an earlier "
               f"committed checkpoint (or restarted from round 1 if it had none). The new attempt "
               f"(now at round {sub['live_attempt_rounds']}) is not used in this build."]
    unknown = sorted(set(validity) - set(runs))
    if unknown:
        md += ["", "validity.json lists runs absent from this export: " + ", ".join(unknown)]
    write_json("coverage.json", {"export": exp["export_dir"], "export_time": exp["manifest_time"], "runs": rows,
                                 "substitutes": exp.get("substitutes") or {}})
    write_md("coverage.md", "\n".join(md))
    return rows


def contrasts(runs):
    rows = A.contrast_table(runs, D.OPTIMIZERS, D.SEEDS)
    rep = A.replicate_contrast(runs)
    write_json("contrasts.json", {
        "definition": "mean over rounds 1..R of (success_condition - success_reference) in percentage points, "
                      "paired by optimizer and seed; computed only when both runs have >= R valid rounds",
        "uncertainty": f"95% percentile interval of a moving-block bootstrap over rounds (block {A.BOOT_BLOCK}, "
                       f"{A.BOOT_B} resamples, numpy default_rng seed {A.BOOT_SEED} + 10*seed) of the per-round "
                       "paired difference within one seed. It reflects only round-to-round sampling noise within "
                       "a run pair, not seed-to-seed variation; only two seeds exist. Seed-mean interval: mean of "
                       "the two seeds' bootstrap draws (independent resampling).",
        "rows": rows, "replicate": rep})
    hz_name = {64: "1-64 (pre-registered)", 96: "1-96 (common horizon, A3)", "common_max": "common max"}
    md = ["# Paired contrasts on math success per round (percentage points)", "",
          "Effect = mean over rounds 1..R of (condition - reference). Negative = condition lower. Interval = 95% "
          "moving-block bootstrap over rounds (block 8, 2000 resamples, fixed seed) within one run pair: it "
          "reflects only within-run round-to-round noise, not seed-to-seed variation. Only two seeds exist. "
          "n/a = not computable (reason given).", ""]
    for hz in (64, 96, "common_max"):
        md += [f"## Rounds {hz_name[hz]}", ""]
        trs = []
        for r in rows:
            if r["horizon"] != hz:
                continue
            ci = f"[{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]" if r.get("ci95") else ""
            mm = r.get("pairing_mismatch_rounds") or []
            se = ", ".join(f"{v:.2f}" for v in r["seed_effects"]) if r.get("seed_effects") else ""
            trs.append([r["optimizer"], A.CONTRAST_LABEL[r["contrast"]], r["seed"], f(r.get("R")),
                        f(r.get("effect")), ci, se,
                        (r.get("reason") or "") + (f" ITEM MISMATCH rounds {mm}" if mm else "")])
        md += [table(["optimizer", "contrast", "seed", "R", "effect (pts)", "95% interval",
                      "seed 0, seed 1 at this R (mean rows)", "note"], trs), ""]
    md += ["## Replicate (same seed, GPU nondeterminism reference)", ""]
    for r in rep:
        if not r.get("available"):
            md.append(f"- not available{' at ' + str(r['horizon']) if r.get('horizon') else ''}: {r.get('reason')}")
        else:
            md.append(f"- R={r['R']}: {r['effect']:.2f} pts [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]")
    write_md("contrasts.md", "\n".join(md))
    return rows, rep


def stalls_reach(runs):
    st_rows, rc_rows = [], []
    for opt in D.OPTIMIZERS:
        for s in D.SEEDS:
            h = runs.get(D.run_id(opt, "H", s))
            for c in ("HR", "HRsep"):
                x = runs.get(D.run_id(opt, c, s))
                base = {"optimizer": opt, "seed": s, "comparison": f"{c} vs H"}
                if h is None or x is None or A.n_valid(h) == 0 or A.n_valid(x) == 0:
                    st_rows.append({**base, "computable": False, "reason": "run absent or no valid rounds"})
                    continue
                R = min(A.n_valid(h), A.n_valid(x))
                for rise, gap, kind in THRESHOLDS:
                    ss = A.stall_summary(A.series(h)[:R], A.series(x)[:R], rise, gap)
                    st_rows.append({**base, "computable": ss["n_blocks"] >= 2, "rounds_used": R,
                                    "rise_pts": rise, "gap_pts": gap, "rule": kind, **ss})
    for rid in expected_ids():
        r = runs.get(rid)
        for task in ("math", "puzzle"):
            if task == "puzzle" and D.parse_run_id(rid)["cond"] == "H":
                continue
            for thr in (0.10, 0.20):
                row = {"run": rid, "task": task, "threshold": thr, "valid_rounds": A.n_valid(r)}
                if r is None or A.n_valid(r) == 0:
                    row.update(block=None, computable=False, censored_at_block=None)
                else:
                    row.update(A.reach_summary(A.series(r, task), thr))
                rc_rows.append(row)
    write_json("stalls_reach.json", {
        "stall_rule": "8-round blocks on the common valid horizon of the pair (full blocks only); flag blocks b,b+1 "
                      "when the mixed run rises by <= rise pts from b to b+1 and trails H by >= gap pts in both. "
                      "Onset = first flagged block; duration = blocks in the first episode of consecutive flagged "
                      "blocks; depth = largest gap in any episode; recovery = first later block with gap < gap pts "
                      "(None = not observed within the horizon).",
        "reach_rule": "first block b with blocks b and b+1 both >= threshold; censored at the last full block observed",
        "stalls": st_rows, "reach": rc_rows})
    md = ["# Stalls and threshold reach", "",
          "Stall rule (pre-registered): 8-round blocks; blocks b, b+1 flagged when the mixed run rises by at most "
          "2 points from b to b+1 and trails math only by at least 5 points in both. Sensitivity: 1/3 and 3/7 points. "
          "Computed on the common valid horizon of each pair. Blocks are 1-based (block 1 = rounds 1-8).", "",
          table(["optimizer", "seed", "comparison", "rule (rise/gap)", "rounds used", "flagged pairs (first block)",
                 "onset block", "duration (blocks)", "depth (pts)", "recovery block"],
                [[r["optimizer"], r["seed"], r["comparison"],
                  f"{r['rise_pts']:.0f}/{r['gap_pts']:.0f}" if r.get("computable") is not None and "rise_pts" in r else "n/a",
                  r.get("rounds_used", "n/a"), (r.get("pairs") or "none") if "pairs" in r else r.get("reason"),
                  f(r.get("onset")), f(r.get("duration_blocks")), f(r.get("depth_pts"), 1),
                  ("not observed" if r.get("onset") and r.get("recovery_block") is None else f(r.get("recovery_block")))]
                 for r in st_rows]), "",
          "## Threshold reach (first two consecutive 8-round blocks at or above the threshold)", "",
          table(["run", "task", "threshold", "valid rounds", "first block", "censored at block"],
                [[r["run"], r["task"], f"{int(100 * r['threshold'])}%", r["valid_rounds"],
                  f(r.get("block")), f(r.get("censored_at_block"))] for r in rc_rows])]
    write_md("stalls_reach.md", "\n".join(md))


def heldout(runs, baseline):
    out = {"baseline_round0": A.heldout_rows(None, baseline), "runs": {}}
    md = ["# Held-out evaluation", "",
          "pass1 = mean success over 64 items x 16 draws (field `pass1`). Round 0 = shared pre-training baseline "
          "(boi-A-phase-eval). Values in %. Only evals at or before a run's last valid round are used.", ""]
    b = out["baseline_round0"][0] if out["baseline_round0"] else {}
    md.append(f"Baseline (round 0): math pass1 {f(b.get('math_heldout.pass1'), 2, True)}, truncation "
              f"{f(b.get('math_heldout.truncation'), 2, True)}; puzzle pass1 {f(b.get('puzzle_heldout.pass1'), 2, True)}, "
              f"truncation {f(b.get('puzzle_heldout.truncation'), 2, True)}; panel math "
              f"{f(b.get('math_panel.pass1'), 2, True)}, panel puzzle {f(b.get('puzzle_panel.pass1'), 2, True)}.")
    md += ["", "## Held-out sets by eval round", ""]
    trs, prs = [], []
    for rid in expected_ids():
        r = runs.get(rid)
        if r is None or not r["evals"]:
            continue
        rows = A.heldout_rows(r, None)
        out["runs"][rid] = {"status": status_of(r), "valid_rounds": r["last_valid_round"], "evals": rows}
        for e in rows:
            trs.append([rid, e["round"], f(e.get("math_heldout.pass1"), 2, True), _ci(e.get("math_heldout.ci95")),
                        f(e.get("math_heldout.truncation"), 2, True),
                        f(e.get("puzzle_heldout.pass1"), 2, True), _ci(e.get("puzzle_heldout.ci95")),
                        f(e.get("puzzle_heldout.truncation"), 2, True)])
            if "math_panel.pass1" in e:
                prs.append([rid, e["round"], f(e.get("math_panel.pass1"), 2, True), f(e.get("puzzle_panel.pass1"), 2, True)])
    md += [table(["run", "round", "math pass1 %", "math 95% item interval", "math truncated %", "puzzle pass1 %",
                  "puzzle 95% item interval", "puzzle truncated %"], trs), "",
           "Item interval: 95% percentile bootstrap over the 64 items (2000 resamples, fixed seed). It reflects which "
           "items were drawn, not seed-to-seed variation.", "",
           "## Common panel (64 math + 62 puzzle items, unscreened) at baseline, round 64, round 128", "",
           table(["run", "round", "panel math pass1 %", "panel puzzle pass1 %"],
                 [["baseline", 0, f(b.get("math_panel.pass1"), 2, True), f(b.get("puzzle_panel.pass1"), 2, True)]] + prs)]
    write_json("heldout.json", out)
    write_md("heldout.md", "\n".join(md))
    heldout_matched(out)
    heldout_paired_table(runs)


def heldout_paired_table(runs):
    """Paired-by-item held-out differences (condition - math-only) per optimizer, seed and eval round."""
    rows, trs = [], []
    for opt in D.OPTIMIZERS:
        for s in D.SEEDS:
            ref = runs.get(f"A-{opt}-H-s{s}")
            for cond in ("HR", "HRsep"):
                x = runs.get(f"A-{opt}-{cond}-s{s}")
                if x is None or ref is None:
                    continue
                for rnd in [16, 32, 48, 64, 80, 96, 112, 128]:
                    m = A.heldout_paired(x, ref, "math_heldout", rnd)
                    p = A.heldout_paired(x, ref, "puzzle_heldout", rnd)
                    if m is None:
                        continue
                    rows.append({"optimizer": opt, "seed": s, "condition": cond, "round": rnd, "math": m, "puzzle": p})
                    trs.append([opt, s, f"{cond} - H", rnd, f"{100 * m['diff']:+.1f}", _ci(m["ci95"]),
                                f"{100 * p['diff']:+.1f}" if p else "n/a", _ci(p["ci95"]) if p else ""])
    write_json("heldout_paired.json", {"definition": "mean over held-out items of (condition success rate - math-only "
                                       "success rate), same items, same eval round; 95% bootstrap over items "
                                       "(2000 resamples)", "rows": rows})
    write_md("heldout_paired.md", "\n".join([
        "# Held-out pass@1: paired-by-item differences against math-only (points)", "",
        "Mean over the 64 held-out items of the per-item success-rate difference at the same eval round. Interval: "
        "95% bootstrap over items. It does not include seed-to-seed variation.", "",
        table(["optimizer", "seed", "contrast", "round", "math diff", "math 95% interval", "puzzle diff",
               "puzzle 95% interval"], trs)]))


def _ci(c):
    return f"[{100 * c[0]:.1f}, {100 * c[1]:.1f}]" if c else ""


def heldout_matched(out):
    """One row per optimizer x condition x seed; one column per eval round: 'math / puzzle (math truncated %)'."""
    rounds = [16, 32, 48, 64, 80, 96, 112, 128]
    trs = []
    for rid in expected_ids():
        ent = out["runs"].get(rid)
        if not ent:
            continue
        by = {e["round"]: e for e in ent["evals"]}
        cells = []
        for rr in rounds:
            e = by.get(rr)
            cells.append("" if e is None else
                         f"{100 * e['math_heldout.pass1']:.1f} / {100 * e['puzzle_heldout.pass1']:.1f} "
                         f"({100 * e['math_heldout.truncation']:.0f})")
        trs.append([rid] + cells)
    md = ["# Held-out pass@1 at matched eval rounds", "",
          "Cell = math pass@1 % / puzzle pass@1 % (math truncated %). Blank = no valid eval at that round.", "",
          table(["run"] + [f"r{r}" for r in rounds], trs)]
    write_md("heldout_matched.md", "\n".join(md))


def blocks(runs, size=16):
    """Training success (math, puzzle) and math truncation, mean per 16-round block, per run."""
    out, trs = {}, []
    for rid in expected_ids():
        r = runs.get(rid)
        if r is None or A.n_valid(r) == 0:
            continue
        n = A.n_valid(r)
        rows = []
        for b0 in range(0, n, size):
            rr = r["rounds"][b0:min(b0 + size, n)]
            def m(task, fld):
                v = [x[task][fld] for x in rr if x.get(task) and x[task].get(fld) is not None]
                return (sum(v) / len(v)) if v else None
            row = {"block": b0 // size + 1, "rounds": f"{b0 + 1}-{b0 + len(rr)}", "n_rounds": len(rr),
                   "math": m("math", "success"), "puzzle": m("puzzle", "success"),
                   "math_trunc": m("math", "truncation")}
            rows.append(row)
            trs.append([rid, row["rounds"], f(row["math"], 1, True), f(row["puzzle"], 1, True),
                        f(row["math_trunc"], 1, True), "partial" if len(rr) < size else ""])
        out[rid] = rows
    rep = replicate_gap(runs, size)
    write_json("blocks.json", {**out, "_replicate_gap": rep})
    rtrs = [[g["rounds"], f(g["original"], 1, True), f(g["replicate"], 1, True), ("n/a" if g["gap"] is None else f"{100 * g['gap']:+.1f}"),
             "partial" if g["partial"] else ""] for g in rep]
    write_md("blocks.md", "\n".join([
        "# Training success per 16-round block (%)", "",
        "Mean over the block's valid rounds of per-round success on the round's training answers (math: 128 "
        "answers; puzzle: 128 answers in mixed runs). Math truncated = share of math training answers at the "
        "token limit.", "",
        table(["run", "rounds", "math success %", "puzzle success %", "math truncated %", "note"], trs), "",
        "## Noise reference: same-seed replicate (Adam, math-only, seed 0)", "",
        "The replicate repeats A-adam-H-s0 with the same seed, items, code and GPU type. Only GPU run-to-run "
        "nondeterminism differs. The gap is replicate minus original, over the rounds both runs have in the block. "
        "A one-seed difference between conditions that is not larger than this gap cannot be told apart from noise.", "",
        table(["rounds", "original math %", "replicate math %", "gap (points)", "note"], rtrs) if rtrs
        else "(replicate has no valid rounds yet)"]))
    return out


def replicate_gap(runs, size=16, orig="A-adam-H-s0", rep="A-adam-H-s0-rep"):
    """Per block: math success of the same-seed replicate minus the original, over the rounds both runs have
    (a partial block is matched round for round)."""
    ro, rr = runs.get(orig), runs.get(rep)
    if ro is None or rr is None:
        return []
    n = min(A.n_valid(ro), A.n_valid(rr))
    res = []
    for b0 in range(0, n, size):
        b1 = min(b0 + size, n)
        def mean(r):
            v = [x["math"]["success"] for x in r["rounds"][b0:b1] if x.get("math") and x["math"].get("success") is not None]
            return sum(v) / len(v) if v else None
        o, p = mean(ro), mean(rr)
        res.append({"rounds": f"{b0 + 1}-{b1}", "n_rounds": b1 - b0, "original": o, "replicate": p,
                    "gap": (p - o) if (o is not None and p is not None) else None, "partial": (b1 - b0) < size})
    return res


def signal(runs, item_base):
    sig = {}
    for rid in expected_ids():
        r = runs.get(rid)
        if r is None or A.n_valid(r) == 0:
            continue
        sig[rid] = A.signal_blocks(r, item_base, 16)
    write_json("signal.json", {
        "definitions": {
            "zero_math_frac": "fraction of steps with math 'nonzero' == 0 (no math answer with nonzero advantage)",
            "math_mixed_frac / puzzle_mixed_frac": "groups with 0 < k < 16 over all groups (rounds.jsonl)",
            "math_mixed_expected_baseline": "mean over the block's math items of 1 - p^16 - (1-p)^16, p from 128 "
                                            "pre-training draws (boi-A-base-math-*)",
            "u_norm_zero_math / u_norm_other": "POST HOC, exploratory: mean update norm ||u|| on zero-math-gradient "
                                               "steps vs other steps. In HR/HRsep the puzzle gradient can still be "
                                               "nonzero on zero-math steps (zero_math_with_puzzle_grad_frac).",
        }, "runs": sig})
    md = ["# Learning signal by 16-round block", "",
          "Zero-math step = update with no math answer of nonzero advantage. Mixed = groups with 0 < k < 16. "
          "Expected mixed = from the items' pre-training success (128 draws). The update-norm comparison is post hoc "
          "and exploratory. In mixed conditions the puzzle gradient can be nonzero on zero-math steps.", "",
          table(["run", "rounds", "steps", "zero-math %", "math mixed %", "expected mixed %", "puzzle mixed %",
                 "zero-math steps with puzzle grad %", "||u|| zero-math", "||u|| other"],
                [[rid, f"{b['rounds'][0]}-{b['rounds'][1]}" + ("" if b["complete_block"] else " (partial)"), b["n_steps"],
                  f(b["zero_math_frac"], 1, True), f(b["math_mixed_frac"], 1, True),
                  f(b.get("math_mixed_expected_baseline"), 1, True), f(b.get("puzzle_mixed_frac"), 1, True),
                  f(b.get("zero_math_with_puzzle_grad_frac"), 1, True),
                  f(b["u_norm_zero_math"], 4), f(b["u_norm_other"], 4)]
                 for rid, bl in sig.items() for b in bl])]
    write_md("signal.md", "\n".join(md))
    return sig


def mechanism(runs):
    mech = {rid: A.mech_blocks(r) for rid, r in runs.items() if r and A.n_valid(r) >= A.BLOCK}
    pooled = {}
    for opt in D.OPTIMIZERS:
        for c in D.CONDS:
            rl = [runs[D.run_id(opt, c, s)] for s in D.SEEDS
                  if D.run_id(opt, c, s) in runs and A.n_valid(runs[D.run_id(opt, c, s)]) > 0]
            if rl:
                pooled[f"{opt}|{c}"] = {"runs": [r["id"] for r in rl],
                                        "rounds_used": {r["id"]: r["last_valid_round"] for r in rl},
                                        **A.mech_pooled(rl)}
    ratios = {}
    for opt in D.OPTIMIZERS:
        for c in ("HR", "HRsep"):
            for s in D.SEEDS:
                key = f"{opt}|{c}|s{s}"
                h, x = runs.get(D.run_id(opt, "H", s)), runs.get(D.run_id(opt, c, s))
                if h is None or x is None or A.n_valid(h) == 0 or A.n_valid(x) == 0:
                    ratios[key] = {"computable": False, "reason": "paired math-only or mixed run absent or no valid rounds"}
                    continue
                cov = [st.get("attr_coverage") for st in x["steps"] if st.get("attr_coverage") is not None]
                if cov and min(cov) < 0.999:
                    ratios[key] = {"computable": False, "reason": f"u_H attributed on a fraction {min(cov):.3f} of weights "
                                   "only (Muon: AdamW fallback tensors); not comparable with ||u|| of the H run"}
                    continue
                share = "s_coord" if (opt == "adam" and c == "HR") else None
                bl = A.norm_ratio_blocks(h["steps"], x["steps"], share_key=share)
                rec = {"computable": bool(bl), "rounds_used": min(A.n_valid(h), A.n_valid(x)), "blocks": bl}
                if share:
                    rec["preregistered_sqrt_test"] = A.preg.sqrt_test(h["steps"], x["steps"])
                ratios[key] = rec
    write_json("mechanism.json", {
        "note": "Block = 8 rounds = 32 steps. Means over steps where a field is non-null (n given). Cosines are null "
                "when a task gradient is zero, so their means cover only steps where both tasks have a gradient. "
                "Norm ratio = sum ||u_H|| (mixed run) / sum ||u|| (paired H run) per block, silence included; steps "
                "with a missing value are excluded from both sums. sqrt(s): s = block mean of s_coord (Adam shared HR).",
        "blocks": mech, "pooled": pooled, "norm_ratio": ratios})
    keys = [("cos_HR", "raw cos(g_H,g_R)"), ("pre_cos", "corrected cos"), ("cos_uH_uR", "cos(u_H,u_R)"),
            ("clipped_freq", "joint clip %"), ("clip_coef", "mean clip coef"), ("clipped_H_freq", "math clip % (sep)"),
            ("clipped_R_freq", "puzzle clip % (sep)"), ("shared_cf_clip_freq", "counterfactual joint clip % (sep)"),
            ("s_coord", "s_coord"), ("ema_share_H", "scalar EMA share"), ("mom_share_H", "momentum share")]
    md = ["# Mechanism diagnostics", "",
          "Pooled over all valid steps of the listed runs (both seeds where available). Cosine means cover only "
          "steps where both task gradients are nonzero (n given). Per-block values are in mechanism.json. "
          "Corrected cosine: SGD = identity (equals raw); Muon = AdamW fallback tensors only. Momentum share is "
          "logged for SGD and Muon (matrices); s_coord for Adam and Muon (fallback tensors).", "",
          table(["optimizer", "condition", "runs (valid rounds)", "steps"] + [k[1] for k in keys],
                [[k.split("|")[0], k.split("|")[1], ", ".join(f"{rid} ({n})" for rid, n in v["rounds_used"].items()),
                  v["n_steps"]] +
                 [(f(v.get(kk), 1, True) if kk.endswith("_freq") else f(v.get(kk), 4)) +
                  (f" (n={v.get('n_' + kk)})" if kk in ("cos_HR", "pre_cos") and v.get(kk) is not None else "")
                  for kk, _ in keys]
                 for k, v in pooled.items()]), "",
          "## Math update size relative to the paired math-only run (per 8-round block)", ""]
    for key, rec in ratios.items():
        if not rec.get("computable"):
            md.append(f"- {key}: not computed ({rec.get('reason', 'no full common block')})")
            continue
        parts = []
        for b in rec["blocks"]:
            s = f"b{b['block']}: {f(b['ratio'], 3)}"
            if b.get("sqrt_s") is not None:
                s += f" (sqrt s {b['sqrt_s']:.3f})"
            if b["n_steps_missing"]:
                s += f" [{b['n_steps_missing']} steps missing]"
            parts.append(s)
        md.append(f"- {key} (rounds 1-{rec['rounds_used']}): " + "; ".join(parts))
    write_md("mechanism.md", "\n".join(md))
    return mech, pooled, ratios


MIX = ("HR", "HRsep")
ALL = ("H", "HR", "HRsep")


def _k(keys, conds=ALL, h_keys=None):
    """Planned keys per condition; h_keys overrides the keys for H (task-R fields are not planned there)."""
    return {c: (h_keys if (c == "H" and h_keys is not None) else keys) for c in conds}


PLANNED = [
    # (diagnostic, {condition: step keys}); a dotted key reads inside a sub-record (e.g. math.k3_sum)
    ("gradient norms of g_H, g_R", _k(["gH_norm", "gR_norm"], h_keys=["gH_norm"])),
    ("dot product and signed cosine of g_H, g_R", _k(["dot_HR", "cos_HR"], MIX)),
    ("absolute overlap, negative-coordinate fraction", _k(["abs_overlap_HR", "neg_coord_frac"], MIX)),
    ("cross term 2 g_H.g_R", _k(["cross_term"], MIX)),
    ("norm share and energy share", _k(["share_norm_H", "share_sq_H"], MIX)),
    ("geometry per layer (L00..Lnn, embed, norm)", _k(["layers"])),
    ("within-task cancellation g1.g2", _k(["math_cancel", "puzzle_cancel"], h_keys=["math_cancel"])),
    ("pre-clip norm, joint clip coefficient, post-clip norm, clipped flag",
     _k(["g_norm_preclip", "clip_coef", "g_norm_postclip", "clipped"], ("H", "HR"))),
    ("math-alone clip coefficient (local comparison)", _k(["clip_coef_H_alone"])),
    ("separate clip coefficients c_H, c_R, counterfactual shared coefficient",
     _k(["clip_coef_H", "clip_coef_R", "clip_coef_shared_cf"], ("HRsep",))),
    ("clipped task norms and shares after clipping",
     _k(["gH_norm_clipped", "gR_norm_clipped", "share_norm_H_clipped", "share_sq_H_clipped"], ("HRsep",))),
    ("optimizer-corrected cosine (frozen pre-step transform)", _k(["pre_cos"], MIX)),
    ("cosine of attributable updates u_H, u_R", _k(["cos_uH_uR"], MIX)),
    ("update norm, relative motion", _k(["u_norm", "rel_motion"])),
    ("attributable update norms of u_H, u_R", _k(["uH_norm_attr", "uR_norm_attr"], MIX)),
    ("g.u cross terms", _k(["gH_dot_u", "gH_dot_uH", "gH_dot_uR", "gR_dot_uR", "gR_dot_uH"], h_keys=["gH_dot_u"])),
    ("update energy by rule group", _k(["groups"])),
    ("momentum share and momentum cosine (SGD, Muon)", _k(["mom_share_H", "mom_cos_HR"], MIX)),
    ("finite-change check (replay steps)", _k(["finite"])),
    ("nonlinear attribution U(0), U(H), U(R), U(HR) (replay steps)", _k(["replay"])),
    ("Adam second-moment sums v_H, v_R, s_coord", _k(["vH_sum", "vR_sum", "s_coord"], MIX)),
    ("v = v_H + v_R + 2 v_X check on the tensor subset", _k(["v_sum", "vX_derived_sum", "vid_resid_abs_sub"], MIX)),
    ("scalar EMA energy share", _k(["ema_share_H", "ema_cross"], MIX)),
    ("per-layer share s", _k(["layers"], MIX)),
    ("per-task state norms (m, v)", _k(["stateH_m_norm", "stateR_m_norm", "stateH_v_norm", "stateR_v_norm"], ("HRsep",))),
    ("first-moment cosine m_H, m_R", _k(["m_cos_HR"], ("HRsep",))),
    ("signed cross projections", _k(["proj_uH_on_gR", "proj_uR_on_gH"], ("HRsep",))),
    ("displacement residual of dtheta vs u_H + u_R", _k(["disp_resid_rel"], ("HRsep",))),
    ("counterfactual replay SS/SI/PS/PI", _k(["cf"], ("HRsep",))),
    ("policy drift per step (k3, abs log ratio, ratio > 2, rho outside 1 +- 0.2, clip active)",
     _k(["math.k3_sum", "math.logratio_abs_sum", "math.ratio_gt2", "math.clip_frac_ratio", "math.clip_active"])),
    ("answer entropy in signal groups", _k(["math.ent_sum"])),
]


def _get(s, k):
    if "." in k:
        a, b = k.split(".", 1)
        return (s.get(a) or {}).get(b)
    v = s.get(k)
    if k == "replay" and not isinstance(v, dict):
        return None
    return v


def fields(runs):
    by_cond = {c: [r for r in runs.values() if r.get("cond") == c and A.n_valid(r) > 0] for c in D.CONDS}

    def status(keys, rs):
        if not rs:
            return "no valid runs yet"
        st = [s for r in rs for s in r["steps"]]
        if not st:
            return "no valid steps"
        hit = {k: sum(1 for s in st if _get(s, k) is not None) for k in keys}
        if all(v == 0 for v in hit.values()):
            have = sorted({r["opt"] for r in rs}, key=D.OPTIMIZERS.index)
            return f"ABSENT (valid runs so far: {', '.join(have)})"
        opts = sorted({r["opt"] for r in rs if any(_get(s, k) is not None for s in r["steps"] for k in keys)},
                      key=D.OPTIMIZERS.index)
        nopt = sorted({r["opt"] for r in rs} - set(opts), key=D.OPTIMIZERS.index)
        txt = f"present, {min(hit.values())}-{max(hit.values())} of {len(st)} steps non-null"
        if min(hit.values()) == 0:
            txt = ("partial: " + ", ".join(k for k, v in hit.items() if v) + " present; "
                   + ", ".join(k for k, v in hit.items() if not v) + " absent")
        if nopt:
            txt += f" (none for {', '.join(nopt)})"
        return txt

    rows = []
    for name, per in PLANNED:
        rows.append([name] + [status(per[c], by_cond[c]) if c in per else "not planned" for c in D.CONDS])
    muon_cov = [s.get("attr_coverage") for r in runs.values() if r.get("opt") == "muon" and r.get("cond") != "H"
                for s in r["steps"] if s.get("attr_coverage") is not None]
    md = ["# Field inventory of exported steps.jsonl (valid steps only)", "",
          "Status per condition over all valid steps of runs with that condition. `present, a-b of N` gives the "
          "smallest and largest non-null count among the planned keys; `(none for X)` lists optimizers whose runs "
          "have no non-null value. Cosines are null by design when a task gradient "
          "is zero. Per-layer detail (`layers`) is removed by the export (boi.export), so per-layer diagnostics are "
          "absent here. Policy drift and entropy are inside the `math`/`puzzle` step records (k3_sum, ratio_max, "
          "ratio_min, logratio_abs_sum, ratio_gt2, clip_frac_ratio, clip_active, ent_sum).", "",
          table(["planned diagnostic", "H", "HR", "HRsep"], rows), "",
          "## Notes", "",
          f"- Muon mixed runs: attr_coverage (fraction of weights with an attributed u_H) ranges "
          f"{f(min(muon_cov), 3) if muon_cov else 'n/a'}-{f(max(muon_cov), 3) if muon_cov else 'n/a'}; u_H for Muon is "
          "attributed only on the AdamW fallback tensors, so math update norm ratios are not computed for Muon. The Muon "
          "analogue is the momentum share mom_share_H (matrices).",
          "- s_coord / v sums are logged for Adam and Muon (fallback tensors) in HR, and Adam in HRsep; not for SGD "
          "or SOAP. The square-root test is pre-registered for Adam only.",
          "- Square-root test (Adam, ratio vs sqrt(s)): needs a valid Adam math-only run; see mechanism.md for "
          "whether it could be computed with this export.",
          "- Optimizer-corrected cosine (pre_cos) for Muon covers only the AdamW fallback tensors (embedding/LM head, "
          "1-D): the trainer applies no frozen pre-step transform to Muon matrices, so they contribute nothing to it. "
          "For SGD the transform is the identity, so pre_cos equals cos_HR.",
          "- HRsep: cross_term is not logged, but dot_HR is (cross term = 2 dot_HR). Momentum share is planned for "
          "SGD and Muon only; an ABSENT entry lists the optimizers that have valid runs in that condition.",
          "- HRsep runs log no joint clip_coef/clipped (null by design); they log clip_coef_H/R and the counterfactual "
          "shared coefficient."]
    write_md("fields.md", "\n".join(md))


def cost(runs, rep_opt):
    rows = {}
    for rid in expected_ids():
        r = runs.get(rid)
        if r is None:
            continue
        rows[rid] = {"status": status_of(r), **A.cost_summary(r), "run_starts": r["run_starts"]}
    write_json("cost.json", {"note": "GPU-hours = (sum of round seconds + held-out eval seconds) / 3600 on one GPU per "
                                     "run. Excludes job start-up, model loading and checkpoint time between rounds "
                                     "(not logged per round). 'logged incl. dropped' also counts rounds discarded by "
                                     "the validity rule.", "representative_optimizer": rep_opt, "runs": rows})
    md = ["# Cost per run", "",
          "GPU-hours = (round seconds + held-out eval seconds) / 3600, one GPU per run; start-up and checkpoint "
          "time are not included. Valid = rounds kept by the validity rule; logged = all rounds run so far, including "
          "dropped ones.", "",
          table(["run", "status", "valid rounds", "gen tokens / round", "seconds / round", "math tokens / answer",
                 "puzzle tokens / answer", "GPU-h (valid)", "GPU-h (logged incl. dropped)", "job starts"],
                [[rid, v["status"], v["valid_rounds"], f(v["mean_gen_tokens_per_round"], 0), f(v["mean_seconds_per_round"], 0),
                  f(v["mean_math_tokens_per_answer"], 0), f(v["mean_puzzle_tokens_per_answer"], 0),
                  f(v["gpu_hours_valid_rounds"], 2), f(v["gpu_hours_logged_incl_dropped"], 2), v["run_starts"]]
                 for rid, v in rows.items()]), "",
          f"Total GPU-hours (valid): {sum(v['gpu_hours_valid_rounds'] for v in rows.values()):.1f}; "
          f"logged incl. dropped: {sum(v['gpu_hours_logged_incl_dropped'] for v in rows.values()):.1f}.",
          f"Representative optimizer for the tokens figure: {rep_opt}."]
    write_md("cost.md", "\n".join(md))


def checks(runs, validity, contrast_rows):
    issues = []
    for rid, r in sorted(runs.items()):
        if r["dropped_rounds"]:
            issues.append(f"{rid}: {r['dropped_rounds']} logged rounds after round {r['last_valid_round']} dropped "
                          f"({'validity rule' if r['validity_listed'] else 'gap in logged rounds'}).")
        late_ck = [c for c in r["ckpt_rounds"] if c is not None and c > r["last_valid_round"]]
        if r["validity_listed"] and late_ck:
            issues.append(f"{rid}: ckpt_log.jsonl records checkpoint writes at rounds {late_ck}, after the valid round "
                          f"{r['last_valid_round']} given in validity.json (validity value applied as given).")
        partial = r["raw_steps_count"] - 4 * r["logged_last_round"]
        if partial > 0 and not r["validity_listed"]:
            issues.append(f"{rid}: {partial} steps logged for a round without a round record (live partial round); dropped.")
        for x in r["rounds"]:
            if x.get("t") != 4 * x["round"]:
                issues.append(f"{rid}: round {x['round']} has t={x.get('t')} (expected {4 * x['round']}).")
            if (x.get("math") or {}).get("n") != 128:
                issues.append(f"{rid}: round {x['round']} has {(x.get('math') or {}).get('n')} math answers.")
        per = {}
        for s in r["steps"]:
            per[s["round"]] = per.get(s["round"], 0) + 1
            if s["t"] != 4 * (s["round"] - 1) + s["step"]:
                issues.append(f"{rid}: step t={s['t']} inconsistent with round {s['round']} step {s['step']}.")
        bad = [k for k in range(1, r["last_valid_round"] + 1) if per.get(k) != 4]
        if bad:
            issues.append(f"{rid}: rounds without exactly 4 valid steps: {bad[:10]}")
        if r["done_flag_file"] and r["last_valid_round"] != 128:
            issues.append(f"{rid}: DONE flag present but {r['last_valid_round']} valid rounds.")
    for rid in validity:
        if rid not in runs:
            issues.append(f"validity.json lists {rid}, which is absent from the export.")
    for r in contrast_rows:
        if r.get("pairing_mismatch_rounds"):
            issues.append(f"{r['optimizer']} {r['contrast']} seed {r['seed']}: paired runs sampled different math items "
                          f"in rounds {r['pairing_mismatch_rounds'][:10]}.")
    write_json("checks.json", {"issues": issues})
    write_md("checks.md", "# Data checks\n\n" + ("\n".join(f"- {i}" for i in issues) if issues else "No issues found."))
    return issues


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True, help="export directory (contains MANIFEST.json and <run-id>/)")
    ap.add_argument("--validity", default=str(BUILD / "validity.json"))
    ap.add_argument("--cost-optimizer", default=None,
                    help="optimizer for the success-vs-tokens figure (default: most valid rounds across its runs)")
    a = ap.parse_args()
    validity = D.load_validity(Path(a.validity))
    exp = D.load_export(Path(a.export), validity, D.load_substitutes(Path(a.validity)))
    runs = exp["runs"]
    baseline = D.load_eval_baseline()
    item_base = D.load_item_baselines()

    cov = coverage(runs, exp, validity)
    crow, rep = contrasts(runs)
    stalls_reach(runs)
    heldout(runs, baseline)
    blocks(runs)
    sig = signal(runs, item_base)
    mech, pooled, ratios = mechanism(runs)
    fields(runs)
    tot = {o: sum(A.n_valid(r) for r in runs.values() if r.get("opt") == o) for o in D.OPTIMIZERS}
    rep_opt = a.cost_optimizer or max(D.OPTIMIZERS, key=lambda o: (tot[o], -D.OPTIMIZERS.index(o)))
    cost(runs, rep_opt)
    issues = checks(runs, validity, crow)

    figs = []
    for opt in D.OPTIMIZERS:
        figs += F.fig_curves(runs, opt, FIG)
    core = [o for o in D.OPTIMIZERS if o != "sgd"]   # SGD descoped 9 Dec: per-optimizer curves only
    figs += F.fig_effects(crow, core, FIG)
    figs += F.fig_heldout(runs, baseline, core, FIG)
    figs += F.fig_signal(sig, runs, core, FIG)
    figs += F.fig_mechanism(mech, runs, core, FIG)
    figs += F.fig_norm_ratio(ratios, [o for o in core if o != "muon"], FIG)
    figs += F.fig_cost(runs, rep_opt, FIG)

    idx = [f"# Build index (export {exp['manifest_time']})", "",
           f"Export: `{a.export}`. Validity: `{Path(a.validity).name}`. Runs in export: {len(runs)}; "
           f"DONE: {sum(1 for c in cov if c['done'])}; incomplete with valid rounds: "
           f"{sum(1 for c in cov if c['status'] == 'incomplete')}; no valid rounds: "
           f"{sum(1 for c in cov if c['status'] == 'no valid rounds')}; not started: "
           f"{sum(1 for c in cov if c['status'].startswith('not started'))}.", "",
           "Tables: coverage.md, contrasts.md, blocks.md, heldout_matched.md, heldout_paired.md, stalls_reach.md, heldout.md, signal.md, mechanism.md, fields.md, "
           "cost.md, checks.md (JSON twins alongside).", "", "Figures (build/figures/): " + ", ".join(figs), "",
           f"Data checks raised {len(issues)} item(s); see checks.md."]
    write_md("INDEX.md", "\n".join(idx))
    print("\n".join(idx))


if __name__ == "__main__":
    main()
