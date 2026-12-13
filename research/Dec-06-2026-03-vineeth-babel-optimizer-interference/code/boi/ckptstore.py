"""Local-first checkpoint storage (owner amendment A5, 13 Dec 2026: no more NFS space).

A checkpoint folder is exactly what run.save_ckpt writes (weights.pt, opt.pt, diag.pt [, optR.pt, cf.pt], meta.json):
full fp32 weights and optimizer state. This module never changes its content; it only decides WHERE copies live:

- local: <local_root>/<run_id>/ckpt on the node's NVMe disk (fast; survives job end, but only on that node);
- NFS:   <run_dir>/ckpt on the shared study volume (500 GB for the whole study).

NFS policies: 'direct' (Phase A behaviour, no local copy), 'every' (local save, then a copy to NFS after every save)
and 'handover' (local save; NFS copy only at a planned stop, deleted once the run has a newer local checkpoint).
A resume takes the complete checkpoint with the highest round among local and NFS (tie: local). Copies are atomic
(tmp folder, fsync, rename), so a reader never sees a partial checkpoint.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

BASE_FILES = ("weights.pt", "opt.pt", "diag.pt", "meta.json")
SEP_FILES = ("optR.pt", "cf.pt")


def ckpt_files(separate: bool) -> tuple[str, ...]:
    return BASE_FILES + (SEP_FILES if separate else ())


def ckpt_round(base: Path, separate: bool) -> int | None:
    """Round of the committed checkpoint base/ckpt, or None if it is absent or incomplete."""
    d = base / "ckpt"
    if not all((d / f).is_file() and (d / f).stat().st_size > 0 for f in ckpt_files(separate)):
        return None
    try:
        return int(json.loads((d / "meta.json").read_text())["round"])
    except Exception:
        return None


def choose_resume(local_base: Path | None, nfs_base: Path, separate: bool) -> tuple[Path | None, int, dict]:
    """Pick the base folder to resume from. Returns (base or None, round, record of all candidates)."""
    cands = {}
    if local_base is not None:
        cands["local"] = (local_base, ckpt_round(local_base, separate))
    cands["nfs"] = (nfs_base, ckpt_round(nfs_base, separate))
    rec = {k: v[1] for k, v in cands.items()}
    best = None
    for k in ("local", "nfs"):                       # order = tie-break: local first
        if k in cands and cands[k][1] is not None and (best is None or cands[k][1] > best[1]):
            best = (cands[k][0], cands[k][1], k)
    if best is None:
        return None, 0, rec
    rec["chosen"] = best[2]
    return best[0], best[1], rec


def dir_gb(d: Path) -> float:
    return sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e9 if d.exists() else 0.0


def _fsync_dir(d: Path):
    try:
        fd = os.open(d, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def copy_ckpt(src_base: Path, dst_base: Path, separate: bool) -> float:
    """Atomic copy of src_base/ckpt to dst_base/ckpt. The old dst copy is replaced only after the new one is complete.
    Raises on any error (the caller keeps the source and logs the failure). Returns seconds."""
    t0 = time.time()
    src = src_base / "ckpt"
    r = ckpt_round(src_base, separate)
    if r is None:
        raise RuntimeError(f"source checkpoint incomplete: {src}")
    dst_base.mkdir(parents=True, exist_ok=True)
    tmp = dst_base / f"ckpt.copy{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        for f in ckpt_files(separate):              # meta.json last: a folder without meta is never a checkpoint
            if f == "meta.json":
                continue
            shutil.copyfile(src / f, tmp / f)
            with open(tmp / f, "rb+") as fh:
                os.fsync(fh.fileno())
        for f in ckpt_files(separate):
            if f != "meta.json" and (tmp / f).stat().st_size != (src / f).stat().st_size:
                raise RuntimeError(f"size mismatch after copy: {f}")
        shutil.copyfile(src / "meta.json", tmp / "meta.json")
        _fsync_dir(tmp)
        final, old = dst_base / "ckpt", dst_base / "ckpt.old"
        shutil.rmtree(old, ignore_errors=True)
        if final.exists():
            os.replace(final, old)
        os.replace(tmp, final)
        _fsync_dir(dst_base)
        shutil.rmtree(old, ignore_errors=True)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        final, old = dst_base / "ckpt", dst_base / "ckpt.old"
        if not final.exists() and (old / "meta.json").exists():
            os.replace(old, final)
        raise
    return time.time() - t0


# ---------------------------------------------------------------- NFS space reservations (shared by all runs)

def _reservations(res_dir: Path, exclude: str, max_age_s: float = 6 * 3600) -> float:
    tot = 0.0
    if not res_dir.exists():
        return 0.0
    now = time.time()
    for f in res_dir.glob("*.json"):
        if f.stem == exclude:
            continue
        try:
            rec = json.loads(f.read_text())
            if now - rec.get("time", 0) < max_age_s:
                tot += float(rec.get("gb", 0))
        except Exception:
            continue
    return tot


def reserve_nfs(res_dir: Path, run_id: str, need_gb: float, free_gb: float, existing_gb: float,
                reserve_gb: float) -> tuple[bool, float]:
    """Claim need_gb on NFS for an atomic copy. The new copy sits beside the run's existing copy until the rename,
    so the claim is the full size; other runs' live claims are subtracted from free space. Returns (granted, others)."""
    others = _reservations(res_dir, run_id)
    if free_gb - others < need_gb + reserve_gb:
        return False, others
    res_dir.mkdir(parents=True, exist_ok=True)
    tmp = res_dir / f".{run_id}.{os.getpid()}"
    tmp.write_text(json.dumps({"run_id": run_id, "gb": need_gb, "time": time.time(), "host": os.uname().nodename}))
    os.replace(tmp, res_dir / f"{run_id}.json")
    return True, others


def release_nfs(res_dir: Path, run_id: str):
    try:
        (res_dir / f"{run_id}.json").unlink()
    except FileNotFoundError:
        pass


# ---------------------------------------------------------------- Slurm job end time (for the planned stop)

def job_end_epoch(job_id: str | None) -> float | None:
    """EndTime of this Slurm job as a Unix time (scontrol prints the cluster's local time; the node shares it)."""
    if not job_id:
        return None
    try:
        out = subprocess.run(["scontrol", "show", "job", job_id], capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return None
    for tok in out.split():
        if tok.startswith("EndTime="):
            v = tok.split("=", 1)[1]
            try:
                return datetime.strptime(v, "%Y-%m-%dT%H:%M:%S").timestamp()
            except ValueError:
                return None
    return None


def stop_needed(now: float, end: float | None, round_s: float, eval_s: float, copy_s: float, margin_s: float) -> bool:
    """True if the next round (plus its evaluation, the handover copy and a margin) may not finish before the job end."""
    if end is None:
        return False
    return end - now < 1.5 * round_s + 1.5 * eval_s + copy_s + margin_s
