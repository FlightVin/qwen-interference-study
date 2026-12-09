"""READ-ONLY export of compact logs for every run under a runs directory, including runs still training
(owner amendment 3: intermediate Phase A report from all verified results available at the data cutoff).

Per run it writes the same files as boi.distill (rounds, evals, schedule, run-start records, groups.gz, steps.gz
without per-layer detail) plus ckpt_log.jsonl, into OUT/<run>/. Live files may end in a half-written line; only
complete JSON lines are kept. Writes MANIFEST.json (rounds present, eval rounds, DONE flag, sha256 per file).
Nothing under the runs directory is modified."""

import argparse
import gzip
import hashlib
import json
import shutil
import time
from pathlib import Path


def complete_lines(p: Path) -> list[str]:
    """Lines of a JSONL file that parse; a trailing partial line (live writer) is dropped."""
    out = []
    if not p.exists():
        return out
    for l in p.read_text(errors="replace").splitlines():
        if not l.strip():
            continue
        try:
            json.loads(l)
        except json.JSONDecodeError:
            continue
        out.append(l)
    return out


def export_run(r: Path, o: Path) -> dict:
    o.mkdir(parents=True, exist_ok=True)
    for f in ("rounds.jsonl", "evals.jsonl", "ckpt_log.jsonl"):
        ls = complete_lines(r / f)
        if ls:
            (o / f).write_text("".join(l + "\n" for l in ls))
    for f in ("schedule.json", "DONE.json"):
        if (r / f).exists():
            shutil.copy(r / f, o / f)
    for f in r.glob("run_start_*.json"):
        shutil.copy(f, o / f.name)
    g = complete_lines(r / "groups.jsonl")
    if g:
        with gzip.open(o / "groups.jsonl.gz", "wt") as fh:
            fh.write("".join(l + "\n" for l in g))
    s = complete_lines(r / "steps.jsonl")
    if s:
        lite = []
        for l in s:
            x = json.loads(l)
            x.pop("layers", None)
            lite.append(json.dumps(x))
        with gzip.open(o / "steps.jsonl.gz", "wt") as fh:
            fh.write("".join(l + "\n" for l in lite))
    rounds = [json.loads(l)["round"] for l in complete_lines(o / "rounds.jsonl")] if (o / "rounds.jsonl").exists() else []
    evals = [json.loads(l)["round"] for l in complete_lines(o / "evals.jsonl")] if (o / "evals.jsonl").exists() else []
    return {"rounds": len(rounds), "last_round": max(rounds) if rounds else 0, "eval_rounds": evals,
            "done": (r / "DONE.json").exists(), "steps": len(s),
            "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(o.iterdir()) if f.is_file()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    man = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runs": {}}
    for r in sorted(Path(a.runs_dir).iterdir()):
        if r.is_dir() and (r / "rounds.jsonl").exists():
            man["runs"][r.name] = export_run(r, tmp / r.name)
    (tmp / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)                               # atomic: a preempted export leaves no half-written OUT


if __name__ == "__main__":
    main()
