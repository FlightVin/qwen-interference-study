"""Offline core of the harness: configuration, studies, recipes, job scripts, ledger, cost.

Nothing in this module talks to Modal, so the unit tests run without network access.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

HARNESS = Path(__file__).resolve().parent.parent          # <repo>/harness
REPO = Path(os.environ.get("MX_REPO") or HARNESS.parent)  # MX_REPO: tests point at a scratch repo
TEMPLATES = HARNESS / "templates"

# Paths that are never part of the pinned code. Records change all the time and must not block
# a submission; the recipe is pinned separately by its own hash (expsha).
UNPINNED = ("research", "previous-phases", "context", ".claude")

# Modal GPU name -> key in `modal billing rates --json` (checked 2026-11-21, client 1.6.4).
GPU_RATE_KEY = {
    "T4": "gpu_hour_cost_t4", "L4": "gpu_hour_cost_l4", "A10": "gpu_hour_cost_a10g",
    "A10G": "gpu_hour_cost_a10g", "L40S": "gpu_hour_cost_l40s", "A100": "gpu_hour_cost_a100_40gb",
    "A100-40GB": "gpu_hour_cost_a100_40gb", "A100-80GB": "gpu_hour_cost_a100_80gb",
    "H100": "gpu_hour_cost_h100", "H200": "gpu_hour_cost_h200", "B200": "gpu_hour_cost_b200",
    "B300": "gpu_hour_cost_b300", "RTX-PRO-6000": "gpu_hour_cost_rtx6000",
}
# Fallback list prices in USD per hour, read from `modal billing rates` on 2026-11-21.
FALLBACK_RATES = {
    "cpu_hour_cost": 0.0473, "mem_gib_hour_cost": 0.008, "gpu_hour_cost_t4": 0.59,
    "gpu_hour_cost_l4": 0.80, "gpu_hour_cost_a10g": 1.10, "gpu_hour_cost_l40s": 1.95,
    "gpu_hour_cost_a100_40gb": 2.10, "gpu_hour_cost_a100_80gb": 2.50, "gpu_hour_cost_h100": 3.95,
    "gpu_hour_cost_h200": 4.54, "gpu_hour_cost_b200": 6.25, "gpu_hour_cost_b300": 7.10,
    "gpu_hour_cost_rtx6000": 3.03,
}
MODAL_MAX_TIMEOUT_S = 24 * 3600   # Modal limit per execution attempt
TERMINAL = ("COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "EXPIRED", "LOST")


class MxError(Exception):
    """A refusal or a user error. The CLI prints the message and exits with status 2."""


# ---------------------------------------------------------------------------------------------
# configuration and studies
# ---------------------------------------------------------------------------------------------
def load_config(repo: Path | None = None) -> dict:
    repo = repo or REPO
    p = repo / "mx.toml"
    if not p.exists():
        raise MxError(f"{p} is missing")
    cfg = tomllib.loads(p.read_text())
    for sec in ("project", "volumes", "defaults"):
        if sec not in cfg:
            raise MxError(f"mx.toml has no [{sec}] section")
    return cfg


@dataclass
class Study:
    id: str
    root: Path                      # research/<ID>
    meta: dict = field(default_factory=dict)

    @property
    def art(self) -> Path:
        return self.root / "artifacts"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def short(self) -> str:
        return self.meta.get("short") or study_short(self.id)

    @property
    def frozen(self) -> bool:
        return self.meta.get("status", "active") != "active"

    @property
    def ledger(self) -> Path:
        return self.art / "LEDGER.jsonl"

    def setting(self, cfg: dict, key: str):
        return self.meta.get(key, cfg["defaults"][key])

    def app_name(self, cfg: dict) -> str:
        return f"{cfg['project']['name']}-{self.short}"


ID_RE = re.compile(r"^[A-Z][a-z]{2}-\d{2}-\d{4}-(\d{2})-[a-z0-9]+-[a-z0-9]+-[a-z0-9-]+$")


def study_short(study_id: str) -> str:
    """`Nov-21-2026-00-vineeth-modal-example` -> `nov21-00` (used in Modal app names)."""
    m = re.match(r"^([A-Za-z]{3})-(\d{2})-\d{4}-(\d{2})-", study_id)
    if not m:
        raise MxError(f"not a study ID: {study_id}")
    return f"{m.group(1).lower()}{m.group(2)}-{m.group(3)}"


def list_studies(repo: Path | None = None) -> list[Study]:
    repo = repo or REPO
    out = []
    for d in sorted((repo / "research").glob("*/artifacts/study.toml")):
        root = d.parent.parent
        out.append(Study(root.name, root, tomllib.loads(d.read_text())))
    return out


def resolve_study(name: str | None = None, repo: Path | None = None, cwd: Path | None = None) -> Study:
    """Order: explicit name, $MX_STUDY, the study folder that contains cwd, the only active study."""
    repo = repo or REPO
    studies = list_studies(repo)
    want = name or os.environ.get("MX_STUDY")
    if want:
        hits = [s for s in studies if s.id == want or s.short == want or s.id.endswith(want)]
        if len(hits) != 1:
            raise MxError(f"study '{want}' matches {len(hits)} studies; have: {[s.id for s in studies]}")
        return hits[0]
    cwd = (cwd or Path.cwd()).resolve()
    for s in studies:
        if cwd == s.root.resolve() or s.root.resolve() in cwd.parents:
            return s
    active = [s for s in studies if not s.frozen]
    if len(active) == 1:
        return active[0]
    raise MxError("cannot tell which study to use: set MX_STUDY=<ID>, pass --study, or cd into "
                  f"research/<ID>. Active studies: {[s.id for s in active] or 'none'}")


def new_study(label: str, repo: Path | None = None, today: dt.date | None = None,
              number: int | None = None, budget: float | None = None) -> Study:
    """Create research/<ID>/ from the templates. Never overwrites."""
    repo = repo or REPO
    cfg = load_config(repo)
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", label):
        raise MxError("label must be lower-case words joined by '-', e.g. clipping-controls")
    today = today or dt.date.today()
    used = [int(m.group(1)) for d in (repo / "research").glob("*") if (m := ID_RE.match(d.name))]
    n = number if number is not None else (max(used) + 1 if used else 0)
    sid = f"{today.strftime('%b-%d-%Y')}-{n:02d}-{cfg['project']['owner']}-modal-{label}"
    root = repo / "research" / sid
    if root.exists():
        raise MxError(f"{root} already exists")
    subs = {"{{ID}}": sid, "{{SHORT}}": study_short(sid), "{{DATE}}": today.isoformat(),
            "{{LABEL}}": label, "{{OWNER}}": cfg["project"]["owner"],
            "{{BUDGET}}": f"{budget if budget is not None else cfg['defaults']['budget_usd']:.2f}",
            "{{MAXGPU}}": str(cfg["defaults"]["max_active_gpu_runs"])}
    src = TEMPLATES / "study"
    for f in sorted(src.rglob("*")):
        rel = f.relative_to(src)
        dst = root / rel
        if f.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        text = f.read_text()
        for k, v in subs.items():
            text = text.replace(k, v)
        dst.write_text(text)
    for d in ("artifacts/exp", "artifacts/results", "artifacts/log", "artifacts/audits",
              "reports/figures"):
        (root / d).mkdir(parents=True, exist_ok=True)
        keep = root / d / ".gitkeep"
        if not any((root / d).iterdir()):
            keep.touch()
    return Study(sid, root, tomllib.loads((root / "artifacts" / "study.toml").read_text()))


def set_status(study: Study, status: str) -> None:
    """Rewrite the `status = "..."` line of study.toml in place (a trailing comment stays)."""
    p = study.art / "study.toml"
    text = p.read_text()
    new, n = re.subn(r'(?m)^status\s*=\s*"[^"]*"', f'status = "{status}"', text)
    if n == 0:
        new = text.rstrip("\n") + f'\nstatus = "{status}"\n'
    tomllib.loads(new)                      # never write a file that mx cannot read back
    p.write_text(new)
    study.meta["status"] = status


# ---------------------------------------------------------------------------------------------
# recipes and job scripts
# ---------------------------------------------------------------------------------------------
def parse_time(s: str) -> int:
    """`HH:MM:SS`, `D-HH:MM:SS` or plain seconds -> seconds."""
    s = str(s).strip()
    if s.isdigit():
        return int(s)
    d = 0
    if "-" in s:
        ds, s = s.split("-", 1)
        d = int(ds)
    try:
        parts = [int(x) for x in s.split(":")]
    except ValueError:
        parts = []
    if len(parts) != 3:
        raise MxError(f"bad time '{s}': use HH:MM:SS or D-HH:MM:SS")
    return d * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]


HEADER_KEYS = {"gpu", "cpu", "mem", "time", "env", "after", "secrets", "attempts"}


def parse_header(text: str, cfg: dict) -> dict:
    """Read the `#EXP key=value ...` lines of a recipe. Returns the resolved resources."""
    kv: dict[str, str] = {}
    for line in text.splitlines():
        if line.startswith("#EXP"):
            for tok in line[4:].split():
                if "=" not in tok:
                    raise MxError(f"bad #EXP token '{tok}' (use key=value)")
                k, v = tok.split("=", 1)
                if k not in HEADER_KEYS:
                    raise MxError(f"unknown #EXP key '{k}'; known: {sorted(HEADER_KEYS)}")
                kv[k] = v
    d = cfg["defaults"]
    gpu = kv.get("gpu", "none")
    gpu_type, gpu_n = None, 0
    if gpu.lower() not in ("none", "0", ""):
        gpu_type, _, n = gpu.partition(":")
        gpu_n = int(n) if n else 1
        if gpu_type.upper() not in GPU_RATE_KEY:
            raise MxError(f"unknown gpu '{gpu_type}'; known: {sorted(GPU_RATE_KEY)}")
        gpu_type = gpu_type.upper()
    mem = kv.get("mem", str(d["memory_mib"]))
    m = re.fullmatch(r"(\d+)([GgMm]?)[Bb]?", mem)
    if not m:
        raise MxError(f"bad mem '{mem}': use MiB (8192) or 8G")
    mem_mib = int(m.group(1)) * (1024 if m.group(2).lower() == "g" else 1)
    return {
        "gpu": gpu_type, "gpu_count": gpu_n,
        "cpu": float(kv.get("cpu", d["cpu"])), "memory_mib": mem_mib,
        "time_s": parse_time(kv.get("time", d["time"])),
        "env": kv.get("env", d["env"]),
        "after": [x for x in kv.get("after", "").split(",") if x],
        "secrets": [x for x in kv.get("secrets", "").split(",") if x],
        "max_attempts": int(kv.get("attempts", d["max_attempts"])),
    }


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def build_job_script(recipe: str) -> str:
    """The self-contained script a run executes: the preamble, then the recipe, verbatim."""
    pre = (HARNESS / "mx" / "preamble.sh").read_text()
    return f"#!/usr/bin/env bash\n{pre}\n# ===== recipe =====\n{recipe}\n"


def hourly_rate(res: dict, rates: dict) -> float:
    """List price in USD per hour of the requested resources."""
    r = {**FALLBACK_RATES, **{k: float(v) for k, v in rates.items() if k in FALLBACK_RATES}}
    usd = res["cpu"] * r["cpu_hour_cost"] + res["memory_mib"] / 1024 * r["mem_gib_hour_cost"]
    if res["gpu"]:
        usd += res["gpu_count"] * r[GPU_RATE_KEY[res["gpu"]]]
    return round(usd, 5)


# ---------------------------------------------------------------------------------------------
# git
# ---------------------------------------------------------------------------------------------
def git(*args: str, repo: Path | None = None, check: bool = True) -> str:
    p = subprocess.run(["git", *args], cwd=repo or REPO, capture_output=True, text=True)
    if check and p.returncode != 0:
        raise MxError(f"git {' '.join(args)} failed: {p.stderr.strip()}")
    return p.stdout.rstrip("\n")       # not strip(): porcelain lines start with a status column


def dirty_paths(repo: Path | None = None) -> list[str]:
    """Uncommitted or untracked paths that belong to the pinned code."""
    out = []
    raw = git("status", "--porcelain", "--untracked-files=all", repo=repo)
    for line in raw.splitlines():
        path = line[3:].split(" -> ")[-1].strip('"')
        if path.split("/", 1)[0] in UNPINNED:
            continue
        out.append(path)
    return out


def code_tarball(sha: str, dest: Path, repo: Path | None = None) -> Path:
    """`git archive` of the pinned code at `sha` (without the UNPINNED paths)."""
    excl = [f":(exclude){p}" for p in UNPINNED]
    p = subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(dest), sha, "--", ".", *excl],
                       cwd=repo or REPO, capture_output=True, text=True)
    if p.returncode != 0:
        raise MxError(f"git archive failed: {p.stderr.strip()}")
    return dest


# ---------------------------------------------------------------------------------------------
# ledger: append-only, one JSON object per line
# ---------------------------------------------------------------------------------------------
def ledger_rows(study: Study) -> list[dict]:
    if not study.ledger.exists():
        return []
    rows = []
    for i, line in enumerate(study.ledger.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            rows.append({"expid": f"BADLEDGER:{i}", "bad": True})
    return rows


def ledger_append(study: Study, row: dict) -> None:
    study.ledger.parent.mkdir(parents=True, exist_ok=True)
    with open(study.ledger, "a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def submissions(study: Study) -> list[dict]:
    """Submission rows with later `event` rows folded in (`resolved`: the job a gate spawned;
    `final`: the terminal state `mx status` saw; `harvested`)."""
    subs: list[dict] = []
    by_seq: dict[int, dict] = {}
    for r in ledger_rows(study):
        if r.get("bad"):
            subs.append(r)
        elif "event" not in r:
            r = dict(r)
            by_seq[r["seq"]] = r
            subs.append(r)
        elif r["seq"] in by_seq:
            by_seq[r["seq"]].update({k: v for k, v in r.items() if k not in ("event", "seq")})
    return subs


def latest(study: Study, expid: str) -> dict:
    hits = [r for r in submissions(study) if r.get("expid") == expid]
    if not hits:
        raise MxError(f"no ledger row for '{expid}' in study {study.id}")
    return hits[-1]


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def committed_usd(study: Study) -> float:
    """Spend the study is already committed to: the measured estimate of finished runs plus the
    worst case (full time limit) of runs that have not reached a terminal state."""
    total = 0.0
    for r in submissions(study):
        if r.get("bad"):
            continue
        if r.get("state") in TERMINAL and r.get("used_s") is not None:
            total += r["used_s"] / 3600 * r["rate_usd_h"]
        else:
            total += r["time_s"] / 3600 * r["rate_usd_h"]
    return round(total, 4)
