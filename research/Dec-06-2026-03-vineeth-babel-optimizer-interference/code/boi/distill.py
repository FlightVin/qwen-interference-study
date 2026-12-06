"""Copy a run's compact logs to the harvest directory: rounds, groups, evals, steps without per-layer detail
(per-layer detail is kept in a gzip file if it fits), and the run-start records."""

import argparse
import gzip
import json
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r, o = Path(a.run), Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    for f in ("rounds.jsonl", "evals.jsonl", "schedule.json", "DONE.json"):
        if (r / f).exists():
            shutil.copy(r / f, o / f)
    for f in r.glob("run_start_*.json"):
        shutil.copy(f, o / f.name)
    if (r / "groups.jsonl").exists():
        with gzip.open(o / "groups.jsonl.gz", "wt") as g:
            g.write((r / "groups.jsonl").read_text())
    if (r / "steps.jsonl").exists():
        lite, lay = [], []
        for l in (r / "steps.jsonl").read_text().splitlines():
            x = json.loads(l)
            lay.append({"round": x["round"], "step": x["step"], "layers": x.pop("layers", None), "groups": x.get("groups")})
            lite.append(x)
        with gzip.open(o / "steps.jsonl.gz", "wt") as g:
            g.write("".join(json.dumps(x) + "\n" for x in lite))
        with gzip.open(o / "layers.jsonl.gz", "wt") as g:
            g.write("".join(json.dumps(x) + "\n" for x in lay))
        if (o / "layers.jsonl.gz").stat().st_size > 1_200_000:
            (o / "layers.jsonl.gz").unlink()      # stays on Babel; too large for the harvest cap


if __name__ == "__main__":
    main()
