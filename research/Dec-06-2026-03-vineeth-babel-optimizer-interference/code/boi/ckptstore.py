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
    return _dir_round(base / "ckpt", separate)


def _dir_round(d: Path, separate: bool) -> int | None:
    if not all((d / f).is_file() and (d / f).stat().st_size > 0 for f in ckpt_files(separate)):
        return None
    try:
        return int(json.loads((d / "meta.json").read_text())["round"])
    except Exception:
        return None


def ckpt_uuid(base: Path) -> str | None:
    try:
        return json.loads((base / "ckpt" / "meta.json").read_text()).get("uuid")
    except Exception:
        return None


def recover_old(base: Path, separate: bool) -> bool:
    """A kill between the two renames of an atomic replace can leave only ckpt.old: restore it."""
    old = base / "ckpt.old"
    if ckpt_round(base, separate) is not None or _dir_round(old, separate) is None:
        return False
    shutil.rmtree(base / "ckpt", ignore_errors=True)
    os.replace(old, base / "ckpt")
    return True


def clean_partials(base: Path) -> list[str]:
    """Remove partial checkpoint folders left by a killed process (ckpt.tmp<pid>, ckpt.copy<pid>). Call only at start-up,
    when no other process of this run is alive (Slurm runs one job per run)."""
    gone = []
    if base.exists():
        for d in list(base.glob("ckpt.tmp*")) + list(base.glob("ckpt.copy*")):
            shutil.rmtree(d, ignore_errors=True)
            gone.append(d.name)
    return gone


# ---------------------------------------------------------------- lineage (which checkpoints belong to the live trajectory)
# Every committed save appends {uuid, parent, round, host} to <run_dir>/ckpt_lineage.jsonl on NFS. The live trajectory is
# the parent chain of the LAST record (the newest process). A checkpoint whose uuid is not on that chain belongs to an
# abandoned branch (e.g. a local copy left on a node before the run moved and resumed from an older NFS copy).

def lineage_append(run_dir: Path, rec: dict):
    with open(run_dir / "ckpt_lineage.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def lineage_chain(run_dir: Path) -> list[str]:
    """uuids of the live trajectory, newest first ([] if no lineage yet)."""
    f = run_dir / "ckpt_lineage.jsonl"
    if not f.exists():
        return []
    recs = []
    for l in f.read_text().splitlines():
        try:
            recs.append(json.loads(l))
        except Exception:
            continue
    if not recs:
        return []
    by = {r["uuid"]: r for r in recs if "uuid" in r}
    chain, u = [], recs[-1].get("uuid")
    while u and u in by and u not in chain:
        chain.append(u)
        u = by[u].get("parent")
    return chain


def lineage_saved_round(run_dir: Path, chain: list[str]) -> int:
    """Highest checkpoint round on the live chain (0 if the chain holds only a fresh start, or is empty).
    A 'fresh' record (round 0) is not a save: losing it loses no work."""
    f = run_dir / "ckpt_lineage.jsonl"
    if not chain or not f.exists():
        return 0
    live, best = set(chain), 0
    for l in f.read_text().splitlines():
        try:
            r = json.loads(l)
        except Exception:
            continue
        if r.get("uuid") in live:
            best = max(best, int(r.get("round", 0) or 0))
    return best


def choose_resume(local_base: Path | None, nfs_base: Path, separate: bool,
                  chain: list[str] | None = None) -> tuple[Path | None, int, dict]:
    """Pick the base folder to resume from: the complete checkpoint with the highest round, among those on the live
    lineage chain (if a chain exists). Tie: local. Returns (base or None, round, record of all candidates)."""
    cands = {}
    if local_base is not None:
        cands["local"] = (local_base, ckpt_round(local_base, separate), ckpt_uuid(local_base))
    cands["nfs"] = (nfs_base, ckpt_round(nfs_base, separate), ckpt_uuid(nfs_base))
    rec = {k: v[1] for k, v in cands.items()}
    best = None
    for k in ("local", "nfs"):                       # order = tie-break: local first
        if k not in cands or cands[k][1] is None:
            continue
        if chain and cands[k][2] not in chain:
            rec[k + "_off_lineage"] = True
            continue
        if best is None or cands[k][1] > best[1]:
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


EINTR_TRIES = 5


def _copy_file_eintr(a: Path, b: Path, tries: int = EINTR_TRIES) -> None:
    """Copy one file and fsync it. An interrupted system call (EINTR) restarts that file's copy, up to `tries` times.
    Python does not retry close() on EINTR, and a close() on NFS flushes dirty pages, so a signal in another thread
    (vLLM/torch helpers) can fail a long background copy (seen in the Phase B GPU test, 13 Dec). Other errors raise."""
    for k in range(tries):
        try:
            shutil.copyfile(a, b)
            with open(b, "rb+") as fh:
                os.fsync(fh.fileno())
            return
        except InterruptedError:
            if k == tries - 1:
                raise
            time.sleep(1.0)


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
            _copy_file_eintr(src / f, tmp / f)
        for f in ckpt_files(separate):
            if f != "meta.json" and (tmp / f).stat().st_size != (src / f).stat().st_size:
                raise RuntimeError(f"size mismatch after copy: {f}")
        _copy_file_eintr(src / "meta.json", tmp / "meta.json")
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


class _Lock:
    """Exclusive lock file on NFS (O_CREAT|O_EXCL); a lock older than stale_s is broken (its holder died)."""

    def __init__(self, path: Path, wait_s: float = 120, stale_s: float = 600):
        self.path, self.wait_s, self.stale_s = path, wait_s, stale_s

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.uname().nodename} {os.getpid()} {time.time()}".encode())
                os.close(fd)
                return self
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > self.stale_s:
                        self.path.unlink()
                        continue
                except FileNotFoundError:
                    continue
                if time.time() - t0 > self.wait_s:
                    raise TimeoutError(f"lock busy: {self.path}")
                time.sleep(2)

    def __exit__(self, *exc):
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass


def reserve_nfs(res_dir: Path, run_id: str, need_gb: float, free_gb: float, existing_gb: float,
                reserve_gb: float) -> tuple[bool, float]:
    """Claim need_gb on NFS for an atomic copy. The new copy sits beside the run's existing copy until the rename,
    so the claim is the full size; other runs' live claims are subtracted from free space. Check and claim happen
    under one lock, so two runs cannot both be granted the same space. Returns (granted, others)."""
    try:
        with _Lock(res_dir / ".lock"):
            others = _reservations(res_dir, run_id)
            if free_gb - others < need_gb + reserve_gb:
                return False, others
            tmp = res_dir / f".{run_id}.{os.getpid()}"
            tmp.write_text(json.dumps({"run_id": run_id, "gb": need_gb, "time": time.time(),
                                       "host": os.uname().nodename}))
            os.replace(tmp, res_dir / f"{run_id}.json")
            return True, others
    except TimeoutError:
        return False, float("nan")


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
    return parse_end_time(out)


def parse_end_time(scontrol_out: str) -> float | None:
    for tok in scontrol_out.split():
        if tok.startswith("EndTime="):
            v = tok.split("=", 1)[1]
            try:
                return datetime.strptime(v, "%Y-%m-%dT%H:%M:%S").timestamp()
            except ValueError:          # "Unknown", "None" or a bad value: no planned stop
                return None
    return None


def stop_needed(now: float, end: float | None, round_s: float, eval_s: float, copy_s: float, margin_s: float) -> bool:
    """True if the next round (plus its evaluation, the handover copy and a margin) may not finish before the job end."""
    if end is None:
        return False
    return end - now < 1.5 * round_s + 1.5 * eval_s + copy_s + margin_s
