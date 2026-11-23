"""Local backup of study s01 from Modal Volumes (owner instruction 2026-11-23 §14; DECISIONS D30).

  python3 reports/build/backup.py ckpt     # six full checkpoints (h, u, usep seeds 2-3, round 64)
  python3 reports/build/backup.py bundle   # traceability bundle + job working directories (after the last GPU job)
  python3 reports/build/backup.py verify REMOTE_MANIFEST.jsonl   # compare local SHA-256 with hashes computed on the Volume

Layout: ~/qis-checkpoints/s01/<volume>/<path on the volume>. Every file is listed on the Volume first; a file is
downloaded unless a local copy of the listed size exists; after download the size must match, and the SHA-256 of the
local copy is recorded. Manifest: ~/qis-checkpoints/s01/manifest-<set>.jsonl (volume, path, size, sha256_local), copied
to artifacts/backup/. Needs the `modal` CLI (conda base)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STUDY = "Nov-22-2026-01-vineeth-modal-optimizer-interference"
DEST = Path.home() / "qis-checkpoints" / "s01"
ART = Path(__file__).resolve().parents[2] / "artifacts" / "backup"
CKPT_RUNS = [f"s01-{a}-s{s}" for s in (2, 3) for a in ("h", "u", "usep")]


def ls(vol: str, path: str) -> list[dict]:
    r = subprocess.run(["modal", "volume", "ls", "--json", vol, path], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ls {vol}:{path}: {r.stderr[-300:]}")
    return json.loads(r.stdout or "[]")


def walk(vol: str, path: str) -> list[dict]:
    out = []
    for f in ls(vol, path):
        if f["type"] == "file":
            out.append({"volume": vol, "path": f["filename"], "size": f["size"]})
        else:
            out += walk(vol, f["filename"])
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
    for attempt in range(3):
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


def items_for(which: str) -> list[dict]:
    if which == "ckpt":
        return [x for r in CKPT_RUNS for x in walk("qis-data", f"{STUDY}/runs/{r}") if x["path"].endswith("/ckpt.pt")]
    remote = Path(__file__).resolve().parents[2] / "artifacts" / "results" / "s01-hashes" / "volume_sha256.jsonl"
    if remote.exists():  # the Volume hash list is the authoritative file list (it also covers symlinked files,
        # which `modal volume ls` cannot descend)
        rows = [json.loads(l) for l in open(remote)]
        return [{"volume": r["volume"], "path": r["path"], "size": r["size"]} for r in rows
                if not (r["volume"] == "qis-data" and r["path"].endswith("/ckpt.pt"))]  # the six real ckpts: set "ckpt"
    its = []
    for run in [e["filename"] for e in ls("qis-data", f"{STUDY}/runs")]:
        its += [x for x in walk("qis-data", run) if not x["path"].endswith((".safetensors", "/ckpt.pt"))]
    for sub in ("pools", "wandb", "yoke"):
        its += walk("qis-data", f"{STUDY}/{sub}")
    for sub in ("out", "results", "run"):
        its += walk("qis-mx", f"{sub}/{STUDY}")
    return its


def main():
    which = sys.argv[1]
    if which == "verify":
        remote = {(r["volume"], r["path"]): r for r in map(json.loads, open(sys.argv[2]))}
        bad = 0
        for mf in sorted(DEST.glob("manifest-*.jsonl")):
            rows = [json.loads(l) for l in open(mf)]
            for r in rows:
                rr = remote.get((r["volume"], r["path"]))
                r["sha256_volume"] = rr["sha256"] if rr else None
                r["match"] = bool(rr) and rr["sha256"] == r["sha256_local"] and rr["size"] == r["size"]
                bad += not r["match"]
            mf.write_text("".join(json.dumps(r) + "\n" for r in rows))
            print(f"{mf.name}: {sum(r['match'] for r in rows)}/{len(rows)} match")
        ART.mkdir(parents=True, exist_ok=True)
        for mf in DEST.glob("manifest-*.jsonl"):
            (ART / mf.name).write_text(mf.read_text())
        print("mismatches:", bad)
        return
    its = items_for(which)
    print(f"{which}: {len(its)} files, {sum(x['size'] for x in its) / 1e9:.2f} GB", flush=True)
    workers = 1 if which == "ckpt" else 8
    recs = []
    with ThreadPoolExecutor(workers) as ex:
        for rec in ex.map(fetch, sorted(its, key=lambda x: x["size"])):
            recs.append(rec)
            if which == "ckpt" or not rec["ok"]:
                print(("OK  " if rec["ok"] else "BAD ") + f"{rec['volume']}:{rec['path']} {rec['size'] / 1e9:.2f} GB "
                      f"{rec['seconds']} s", flush=True)
    mf = DEST / f"manifest-{which}.jsonl"
    mf.write_text("".join(json.dumps(r) + "\n" for r in recs))
    ART.mkdir(parents=True, exist_ok=True)
    (ART / mf.name).write_text(mf.read_text())
    print(f"DONE {which}: {sum(r['ok'] for r in recs)}/{len(recs)} ok; manifest {mf}", flush=True)


if __name__ == "__main__":
    main()
