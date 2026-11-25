"""Local copy of W&B (study 02; copy of study 01's wandb_pull.py, export folders s02-wbx-*), laptop side.

The export runs on Modal (`src/scripts/wandb_export.py`, recipe `artifacts/exp/s02-wbx-<NN>.sh`), because the
laptop has no W&B key and the pinned code archive does not contain `research/`. This script moves the harvested
export from `artifacts/results/s02-wbx-*/wandb/<run>/` to `artifacts/wandb/<run>/` and unpacks the CSV files.
A later export of the same run replaces the earlier copy. Usage: python3 reports/build/wandb_pull.py
"""

import gzip
import shutil
from pathlib import Path

ART = Path(__file__).resolve().parents[2] / "artifacts"


def main():
    n = 0
    for exp in sorted(ART.glob("results/s02-wbx-*"), key=lambda p: p.stat().st_mtime):
        for run in sorted((exp / "wandb").glob("*")) if (exp / "wandb").is_dir() else []:
            dst = ART / "wandb" / run.name
            dst.mkdir(parents=True, exist_ok=True)
            for f in run.iterdir():
                if f.name.endswith(".gz"):
                    with gzip.open(f, "rb") as src, open(dst / f.name[:-3], "wb") as out:
                        shutil.copyfileobj(src, out)
                else:
                    shutil.copy2(f, dst / f.name)
            n += 1
    print(f"{n} run exports copied to {ART / 'wandb'}")


if __name__ == "__main__":
    main()
