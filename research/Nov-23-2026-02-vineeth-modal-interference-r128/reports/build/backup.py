"""Local backup of study 02 from the Modal Volume (owner §1: delete Volume checkpoints only after the laptop copies
are hash-verified). Adapted from study 01's reports/build/backup.py.

  python3 reports/build/backup.py fetch                      # every file under /<study>/runs and /<study>/wandb
  python3 reports/build/backup.py verify VOLUME_SHA256.json  # compare local SHA-256 with hashes computed on the Volume

Layout: ~/qis-checkpoints/s02/qis-data/<path on the volume>. A file is downloaded unless a local copy of the listed size
exists; after download the size must match, and the SHA-256 of the local copy is recorded in
~/qis-checkpoints/s02/manifest-runs.jsonl (copied to artifacts/backup/). `ckpt64/` is not fetched: it is a copy of
study 01's round-64 checkpoints, already on the laptop and hash-verified (results/s02-ckpt64-hashes).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STUDY = "Nov-23-2026-02-vineeth-modal-interference-r128"
VOL = "qis-data"
DEST = Path.home() / "qis-checkpoints" / "s02"
ART = Path(__file__).resolve().parents[2] / "artifacts" / "backup"
MF = DEST / "manifest-runs.jsonl"


def ls(path: str) -> list[dict]:
    r = subprocess.run(["modal", "volume", "ls", "--json", VOL, path], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ls {VOL}:{path}: {r.stderr[-300:]}")
    return json.loads(r.stdout or "[]")


def walk(path: str) -> list[dict]:
    out = []
    for f in ls(path):
        if f["type"] == "file":
            out.append({"volume": VOL, "path": f["filename"], "size": f["size"]})
        elif f["type"] == "link":  # W&B symlinks (debug logs, latest-run): recorded, not fetched
            out.append({"volume": VOL, "path": f["filename"], "size": f["size"], "link": True})
        else:
            out += walk(f["filename"])
    return out


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def fetch(item: dict) -> dict:
    local = DEST / item["volume"] / item["path"]
    local.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    for _ in range(3):
        if local.exists() and local.stat().st_size == item["size"]:
            break
        if local.exists():
            local.unlink()
        subprocess.run(["modal", "volume", "get", "--force", item["volume"], item["path"], str(local)],
                       capture_output=True, text=True)
    ok = local.exists() and local.stat().st_size == item["size"]
    rec = dict(item, ok=ok, seconds=round(time.time() - t, 1), sha256_local=sha256(local) if ok else None)
    if not ok and local.exists():
        local.unlink()  # never leave a partial file behind
    return rec


def main():
    which = sys.argv[1]
    if which == "verify":
        remote = json.load(open(sys.argv[2]))  # {path relative to /<study>: {size, sha256}}
        rows = [json.loads(l) for l in open(MF)]
        bad = 0
        links = {r["path"].removeprefix(STUDY + "/") for r in rows if r.get("link")}
        for r in rows:
            if r.get("link"):
                continue
            rr = remote.get(r["path"].removeprefix(STUDY + "/"))
            r["sha256_volume"] = rr["sha256"] if rr else None
            r["match"] = bool(rr) and rr["sha256"] == r["sha256_local"] and rr["size"] == r["size"]
            bad += not r["match"]
        missing = sorted(set(remote) - {r["path"].removeprefix(STUDY + "/") for r in rows} - links
                         - {k for k in remote if any(k.startswith(l + "/") for l in links)})
        MF.write_text("".join(json.dumps(r) + "\n" for r in rows))
        ART.mkdir(parents=True, exist_ok=True)
        (ART / MF.name).write_text(MF.read_text())
        files = [r for r in rows if not r.get("link")]
        print(f"{sum(r['match'] for r in files)}/{len(files)} files match ({len(links)} links skipped); mismatches {bad}; on the Volume but not local "
              f"{len(missing)} {missing[:5]}")
        return
    its = walk(f"{STUDY}/runs") + walk(f"{STUDY}/wandb")
    print(f"fetch: {len(its)} files, {sum(x['size'] for x in its) / 1e9:.2f} GB", flush=True)
    recs = [dict(x, ok=True) for x in its if x.get("link")]
    its = [x for x in its if not x.get("link")]
    big = [x for x in its if x["size"] > 1e9]
    small = [x for x in its if x["size"] <= 1e9]
    with ThreadPoolExecutor(8) as ex:
        recs += list(ex.map(fetch, small))
    print(f"small files: {sum(r['ok'] for r in recs) - sum(1 for r in recs if r.get('link'))}/{len(small)} ok", flush=True)
    for x in sorted(big, key=lambda x: x["size"]):
        rec = fetch(x)
        recs.append(rec)
        print(("OK  " if rec["ok"] else "BAD ") + f"{rec['path']} {rec['size'] / 1e9:.2f} GB {rec['seconds']} s",
              flush=True)
    MF.write_text("".join(json.dumps(r) + "\n" for r in recs))
    ART.mkdir(parents=True, exist_ok=True)
    (ART / MF.name).write_text(MF.read_text())
    print(f"DONE: {sum(r['ok'] for r in recs)}/{len(recs)} ok; manifest {MF}", flush=True)


if __name__ == "__main__":
    main()
