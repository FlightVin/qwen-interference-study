"""Prepare the W&B upload of the analysis layer (owner instruction 2026-11-23 §14). Laptop side; the Modal job
src/scripts/wb_analysis.py does the upload.

  ~/.venvs/qis-analysis/bin/python reports/build/wb_prepare.py OUT_DIR

Writes OUT_DIR/{files/, tables.json, summary_updates.json, meta.json}. Then:
  modal volume put --force qis-data OUT_DIR <study>/wbupload ; bin/mx submit s01-wbup-NN"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import blocks_of, load_runs  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ART, REP = ROOT / "artifacts", ROOT / "reports"
RECORDS = ["PROJECT.md", "FAMILIES.md", "FINDINGS.md", "DECISIONS.md", "IMPLEMENTATION-LOG.md", "STATE.md",
           "CHECKLIST.md", "project-instructions.md", "study.toml", "log/reviews.md", "log/2026-11.md"]


def clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def main():
    out = Path(sys.argv[1])
    if out.exists():
        shutil.rmtree(out)
    files = out / "files"
    # files: reports (all), study records, audits, recipes, harvested evaluation files and run configs
    shutil.copytree(REP, files / "reports", ignore=shutil.ignore_patterns("__pycache__"))
    for r in RECORDS:
        if (ART / r).exists():
            (files / "artifacts" / r).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ART / r, files / "artifacts" / r)
    for d in ("audits", "exp", "backup"):
        if (ART / d).exists():
            shutil.copytree(ART / d, files / "artifacts" / d)
    for p in (ART / "results").glob("*/"):
        for f in list(p.glob("eval_r*.json")) + list(p.glob("*/eval_r*.json")) + list(p.glob("run.json")) + \
                list(p.glob("job.sh")) + list(p.glob("mx-run.json")):
            dst = files / "artifacts" / "results" / f.relative_to(ART / "results")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, dst)
    # W&B ids of the training runs
    wb = {}
    for c in (ART / "wandb").glob("*/config.json"):
        x = json.loads(c.read_text())
        wb.setdefault(x["expid"], []).append(x["wandb_id"])
    tables = {}
    # 1. law rows
    law = json.loads((REP / "tables" / "law.json").read_text())
    cols = ["arm", "seed", "block", "rounds", "R", "R_ex1", "S", "S_b2", "S_L", "share", "src"]
    tables["law_blocks"] = {"columns": cols, "rows": [[clean(x.get(k)) for k in cols] for x in law["rows"]]}
    cols2 = ["run", "arm", "seed", "n", "S_min", "S_max", "ratio_min", "ratio_max", "ratio_median", "within2", "above1", "corr"]
    tables["law_per_run_ex1"] = {"columns": cols2, "rows": [[k] + [clean(v.get(c)) for c in cols2[1:]]
                                                            for k, v in law["per_run_ex1"].items()]}
    # 2. blocks of every run (from harvested rounds)
    runs = load_runs()
    bcols = ["run", "block", "U_hard", "U_hard_ex_t1", "U_comp", "U_total", "hard_arrivals", "S", "share_cum", "share_b2",
             "hard_success", "comp_success", "hard_tok_mean", "hard_trunc_rate", "clip_rate", "hard_norm_pre",
             "comp_norm_pre", "dist_base"]
    rows = []
    for (a, s), r in sorted(runs.items()):
        for x in blocks_of(r):
            rows.append([f"{a}-s{s}"] + [clean(x.get(c)) for c in bcols[1:]])
    tables["blocks_all_runs"] = {"columns": bcols, "rows": rows}
    # 3. core success per seed and window (F30)
    def w(a, s, lo, hi):
        rs = runs[(a, s)]["rounds"]
        xs = [rs[k]["hard"]["success"] for k in rs if lo <= k <= hi]
        return 100 * sum(xs) / len(xs) if xs and max(rs) >= hi else None
    crow = []
    for s in range(2, 7):
        for lo, hi in ((33, 48), (49, 64)):
            v = [w(a, s, lo, hi) if (a, s) in runs else None for a in ("h", "u", "usep")]
            if None in v:
                continue
            crow.append([s, f"{lo}-{hi}", *v, v[2] - v[0], v[0] - v[1], (v[2] - v[1]) / (v[0] - v[1])])
    tables["core_hard_success"] = {"columns": ["seed", "rounds", "h", "u", "usep", "usep_minus_h", "h_minus_u",
                                               "recovery"], "rows": crow}
    # 4. held-out re-evaluation (F-heldout, hpz): one row per model and set
    hrows, updates = [], {}
    for f in sorted((ART / "results").glob("s01-hx-*/*/eval_r*.json")):
        tag = f.parent.name
        run, rnd = tag.rsplit("_r", 1)
        e = json.loads(f.read_text())
        for st, v in e["sets"].items():
            p1 = sum(v["per_problem_correct"].values()) / (v["attempts"] * v["n_items"])
            hrows.append([run, int(rnd), st, v["attempts"], v["n_items"], 100 * p1, v["pass@k"].get("8"),
                          v["truncation_rate"], v["mean_tokens"]])
            expid = f"{run}-x64" if int(rnd) == 64 and f"{run}-x64" in wb else run
            for rid in wb.get(expid, []):
                updates.setdefault(rid, {})[f"reeval_final/{st}/pass@1"] = 100 * p1
                updates[rid][f"reeval_final/{st}/attempts"] = v["attempts"]
                updates[rid]["reeval_final/round"] = int(rnd)
    tables["heldout_reeval"] = {"columns": ["run", "round", "set", "attempts", "problems", "pass1_pct", "pass8",
                                            "truncation_rate", "mean_tokens"], "rows": hrows}
    # 5. base evaluation
    be = ART / "results" / "s01-base-eval" / "eval_r000.json"
    if be.exists():
        e = json.loads(be.read_text())
        tables["base_eval"] = {"columns": ["set", "attempts", "pass1", "pass8", "truncation_rate", "mean_tokens"],
                               "rows": [[k, v["attempts"], v["pass@k"]["1"], v["pass@k"].get("8"), v["truncation_rate"],
                                         v["mean_tokens"]] for k, v in e["sets"].items()]}
    # 6. law summary per training run
    for k, v in law["per_run_ex1"].items():
        a, s = k.rsplit("-s", 1)
        if a.startswith("old"):
            continue
        for expid in (f"s01-{a}-s{s}", f"s01-{a}-s{s}-x64"):
            for rid in wb.get(expid, []):
                updates.setdefault(rid, {}).update({"law/median_R_over_S_ex_step1": v["ratio_median"],
                                                    "law/blocks_within_2x": v["within2"], "law/blocks": v["n"]})
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    (out / "tables.json").write_text(json.dumps(tables))
    # offline copy of exactly what goes to W&B (tables and run-summary updates)
    (REP / "tables" / "wandb_upload_tables.json").write_text(json.dumps(tables, indent=0))
    (REP / "tables" / "wandb_summary_updates.json").write_text(json.dumps(updates, indent=1))
    (out / "summary_updates.json").write_text(json.dumps(updates, indent=1))
    (out / "meta.json").write_text(json.dumps({"commit": commit, "study": ROOT.name}))
    n = sum(1 for _ in files.rglob("*") if _.is_file())
    print(f"{out}: {n} files, {len(tables)} tables ({', '.join(f'{k} {len(t['rows'])}' for k, t in tables.items())}), "
          f"{len(updates)} W&B run summaries")


if __name__ == "__main__":
    main()
