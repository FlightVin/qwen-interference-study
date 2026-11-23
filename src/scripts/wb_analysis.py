"""Upload the analysis layer of study s01 to W&B (owner instruction 2026-11-23 §14).

Input: a folder prepared on the laptop (reports/build/wb_prepare.py) and copied to the Volume, default
$PROJ_DATA/$MX_STUDY/wbupload/ with:
  files/...            report, tables, figures, build scripts, study records, harvested evaluation files
  tables.json          {name: {"columns": [...], "rows": [[...], ...]}}
  summary_updates.json {wandb_run_id: {key: value}}
  meta.json            {"commit": ..., "built": ...}
Does three things in project RL-experiments/qis-optimizer-interference:
  1. a run `s01-analysis` (job_type "analysis") logging every table as a wandb.Table and every figure as an image;
  2. an artifact `s01-report` (type "report") holding files/ — versioned, so later uploads add versions;
  3. summary updates of the existing training runs (e.g. the held-out re-evaluation of their final weights).
Env WB_DRY=1: print what would be done without contacting W&B."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ri.wb import ENTITY, PROJECT  # noqa: E402

SRC = Path(os.environ.get("WB_UPLOAD_DIR") or Path(os.environ["PROJ_DATA"]) / os.environ["MX_STUDY"] / "wbupload")
DRY = os.environ.get("WB_DRY") == "1"


def main():
    tables = json.loads((SRC / "tables.json").read_text())
    updates = json.loads((SRC / "summary_updates.json").read_text())
    meta = json.loads((SRC / "meta.json").read_text())
    figs = sorted((SRC / "files").rglob("*.png"))
    files = [p for p in (SRC / "files").rglob("*") if p.is_file()]
    print(f"{len(tables)} tables, {len(figs)} figures, {len(files)} files, {len(updates)} run summaries; meta {meta}", flush=True)
    if DRY:
        for k, t in tables.items():
            print(" table", k, len(t["rows"]), "rows", t["columns"])
        for rid, u in list(updates.items())[:5]:
            print(" update", rid, u)
        return
    import wandb

    run = wandb.init(entity=ENTITY, project=PROJECT, id=f"s01-analysis-{meta['commit'][:7]}", name="s01-analysis",
                     job_type="analysis", group="s01-analysis", tags=["s01", "analysis"], config=meta, resume="allow")
    for name, t in tables.items():
        run.log({f"table/{name}": wandb.Table(columns=t["columns"], data=t["rows"])})
    for p in figs:
        run.log({f"figure/{p.stem}": wandb.Image(str(p), caption=str(p.relative_to(SRC / 'files')))})
    art = wandb.Artifact("s01-report", type="report", description="Report, tables, figures, build scripts, study records "
                         "and harvested evaluation files of study s01", metadata=meta)
    art.add_dir(str(SRC / "files"))
    run.log_artifact(art)
    run.summary.update({"n_tables": len(tables), "n_figures": len(figs), "n_files": len(files)})
    run.finish()
    api = wandb.Api()
    ok = miss = 0
    for rid, u in updates.items():
        try:
            r = api.run(f"{ENTITY}/{PROJECT}/{rid}")
            for k, v in u.items():
                r.summary[k] = v
            r.summary.update()
            ok += 1
        except Exception as e:  # noqa: BLE001
            print("!! summary update failed for", rid, repr(e)[:200], flush=True)
            miss += 1
    print(f"summary updates: {ok} ok, {miss} failed", flush=True)
    if miss:
        sys.exit(1)


if __name__ == "__main__":
    main()
