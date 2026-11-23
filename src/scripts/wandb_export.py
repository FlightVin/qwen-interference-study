"""Export W&B runs of the study (PROJECT.md section 9, "Local copy of W&B") into $MX_RESULTS/wandb/<run>/:
history_step.csv.gz (rows logged against opt_step, last row per step), history_round.csv.gz (rows logged against
round, last row per round), summary.json, config.json. Runs on Modal with the `wandb` secret; the laptop side is
reports/build/wandb_pull.py. Usage: python src/scripts/wandb_export.py <expid> [<expid> ...]   (at most 6 runs)"""

import csv
import gzip
import json
import os
import sys
from pathlib import Path

ENTITY, PROJECT = "RL-experiments", "qis-optimizer-interference"


def write_csv(path, rows):
    keys = sorted({k for r in rows for k in r})
    with gzip.open(path, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    import wandb

    want = sys.argv[1:]
    api = wandb.Api(timeout=120)
    import re

    def mine(name, e):
        """W&B name = <expid>-<sha>-<recipe> (or <expid>-<run>-<sha>-<recipe> for multi-run experiments); an exact
        expid match, so that s01-h-s2 does not also select s01-h-s2-x64."""
        if not name.startswith(e + "-"):
            return False
        rest = name[len(e) + 1:]
        return bool(re.fullmatch(r"[0-9a-f]{7,}-[0-9a-f]{7,}", rest)) or rest.startswith("s01-")

    runs = [r for r in api.runs(f"{ENTITY}/{PROJECT}") if any(mine(r.name, e) for e in want)]
    if len(runs) > 6:
        sys.exit(f"{len(runs)} runs match; export at most 6 per experiment")
    out = Path(os.environ["MX_RESULTS"]) / "wandb"
    for r in runs:
        d = out / r.name
        d.mkdir(parents=True, exist_ok=True)
        step, rnd = {}, {}
        for row in r.scan_history(page_size=2000):
            row = {k: v for k, v in row.items() if not isinstance(v, (dict, list))}
            if row.get("opt_step") is not None:
                step[row["opt_step"]] = row
            elif row.get("round") is not None:
                rnd.setdefault(row["round"], {}).update(row)   # round and eval rows share the round key
        write_csv(d / "history_step.csv.gz", [step[k] for k in sorted(step)])
        write_csv(d / "history_round.csv.gz", [rnd[k] for k in sorted(rnd)])
        json.dump({k: v for k, v in r.summary._json_dict.items() if not isinstance(v, dict)}, open(d / "summary.json", "w"), indent=1, default=str)
        json.dump(dict(r.config), open(d / "config.json", "w"), indent=1, default=str)
        print(f"{r.name}: {len(step)} step rows, {len(rnd)} round rows, state {r.state}", flush=True)


if __name__ == "__main__":
    main()
