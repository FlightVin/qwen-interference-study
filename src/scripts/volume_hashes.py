"""SHA-256 of every file of the local-backup set, computed on the Modal Volumes (owner 2026-11-23 §14; D30).
Paths are written as `modal volume ls` prints them (relative to the volume root), so the laptop can compare.
Excludes this job's own run and result directories (they change while it runs).
Output: $MX_RESULTS/volume_sha256.jsonl  {volume, path, size, sha256}"""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STUDY = os.environ["MX_STUDY"]
EXP = os.environ["MX_EXPID"]
DATA = Path(os.environ["PROJ_DATA"])
MX = Path(os.environ["MX_RUNDIR"]).parents[3]
CKPT_RUNS = [f"s01-{a}-s{s}" for s in (2, 3) for a in ("h", "u", "usep")]


def files():
    out = []
    for p in sorted((DATA / STUDY / "runs").rglob("*")):
        if not p.is_file():
            continue
        if p.name.endswith(".safetensors"):
            continue
        if p.name == "ckpt.pt" and p.parent.name not in CKPT_RUNS:
            continue
        out.append(("qis-data", DATA, p))
    for sub in ("pools", "wandb", "yoke"):
        out += [("qis-data", DATA, p) for p in sorted((DATA / STUDY / sub).rglob("*")) if p.is_file()]
    for sub in ("out", "results", "run"):
        for p in sorted((MX / sub / STUDY).rglob("*")):
            if p.is_file() and f"/{EXP}/" not in str(p):
                out.append(("qis-mx", MX, p))
    return out


def h(item):
    vol, root, p = item
    d = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            d.update(b)
    return {"volume": vol, "path": str(p.relative_to(root)), "size": p.stat().st_size, "sha256": d.hexdigest()}


def main():
    fs = files()
    print(f"{len(fs)} files, {sum(p.stat().st_size for _, _, p in fs) / 1e9:.2f} GB", flush=True)
    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(h, fs))
    out = Path(os.environ["MX_RESULTS"]) / "volume_sha256.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {out} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
