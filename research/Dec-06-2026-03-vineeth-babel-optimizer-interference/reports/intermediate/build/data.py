"""Loading and validity for the intermediate Phase A report.

Reads one export directory (layout of boi.export: <run-id>/rounds.jsonl, evals.jsonl, steps.jsonl.gz,
groups.jsonl.gz, schedule.json, run_start_*.json, ckpt_log.jsonl, DONE.json; MANIFEST.json) and the Phase A
baselines. Applies validity.json: rounds, evals, steps and groups after a run's last valid round are dropped.

Valid round of a run = min(validity.json value if listed, last round of the contiguous prefix 1..n present
in rounds.jsonl). Steps and groups are kept only for rounds <= that value, so a partly written live round
(steps or groups logged before its round record) is dropped as well. Evals are kept for rounds <= that value.
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

BUILD = Path(__file__).resolve().parent
STUDY = BUILD.parents[2]
RESULTS = STUDY / "artifacts" / "results"
N_ROUNDS = 128
OPTIMIZERS = ["sgd", "adam", "soap", "muon"]
CONDS = ["H", "HR", "HRsep"]
SEEDS = [0, 1]
RUN_RE = re.compile(r"^A-(?P<opt>sgd|adam|soap|muon)-(?P<cond>H|HR|HRsep)-s(?P<seed>\d+)(?P<rep>-rep)?$")


def run_id(opt: str, cond: str, seed: int, rep: bool = False) -> str:
    return f"A-{opt}-{cond}-s{seed}" + ("-rep" if rep else "")


def parse_run_id(rid: str):
    m = RUN_RE.match(rid)
    if not m:
        return None
    return {"opt": m["opt"], "cond": m["cond"], "seed": int(m["seed"]), "rep": bool(m["rep"])}


def read_jsonl(p: Path) -> list:
    if not p.exists():
        return []
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def load_validity(path: Path = BUILD / "validity.json") -> dict:
    d = json.loads(Path(path).read_text())
    return {k: int(v) for k, v in d["runs"].items()}


def load_substitutes(path: Path = BUILD / "validity.json") -> dict:
    """Optional 'substitute' map in validity.json: run id -> directory (relative to the export directory) holding an
    archived attempt of that run to analyse in its place, e.g. a run whose first attempt crashed with no checkpoint
    after the report horizon and was restarted from round 1 (the restart truncates the live logs)."""
    d = json.loads(Path(path).read_text())
    return dict(d.get("substitute", {}))


def contiguous_last(rounds: list) -> int:
    have = {r["round"] for r in rounds}
    n = 0
    while n + 1 in have:
        n += 1
    return n


def truncate(raw: dict, last_valid: int) -> dict:
    """Pure: keep rounds/evals/steps/groups with round <= last_valid (steps and groups use field 'round')."""
    keep = lambda xs: [x for x in xs if x.get("round") is not None and x["round"] <= last_valid]
    rounds = sorted(keep(raw.get("rounds", [])), key=lambda r: r["round"])
    # one record per round: if a round were logged twice, keep the last record (never observed in export1)
    by_r = {}
    for r in rounds:
        by_r[r["round"]] = r
    return {"rounds": [by_r[k] for k in sorted(by_r)],
            "evals": sorted(keep(raw.get("evals", [])), key=lambda e: e["round"]),
            "steps": sorted(keep(raw.get("steps", [])), key=lambda s: s["t"]),
            "groups": keep(raw.get("groups", []))}


def load_run(d: Path, rid: str, validity: dict, manifest_entry: dict | None) -> dict:
    raw = {"rounds": read_jsonl(d / "rounds.jsonl"), "evals": read_jsonl(d / "evals.jsonl"),
           "steps": read_jsonl(d / "steps.jsonl.gz"), "groups": read_jsonl(d / "groups.jsonl.gz")}
    logged_last = max((r["round"] for r in raw["rounds"]), default=0)
    contig = contiguous_last(raw["rounds"])
    listed = rid in validity
    last_valid = min(contig, validity[rid]) if listed else contig
    run = truncate(raw, last_valid)
    done_flag = (d / "DONE.json").exists() or bool((manifest_entry or {}).get("done"))
    starts = sorted(p.name for p in d.glob("run_start_*.json"))
    rs = json.loads((d / starts[-1]).read_text()) if starts else {}
    ckpt = read_jsonl(d / "ckpt_log.jsonl")
    meta = parse_run_id(rid) or {}
    run.update({
        "id": rid, **meta,
        "dir": str(d),
        "logged_last_round": logged_last,
        "contiguous_last_round": contig,
        "validity_listed": listed,
        "last_valid_round": last_valid,
        "dropped_rounds": logged_last - last_valid,
        "done": bool(done_flag and last_valid == N_ROUNDS),
        "done_flag_file": done_flag,
        "eval_rounds": [e["round"] for e in run["evals"]],
        "lr": (rs.get("opt") or {}).get("lr"),
        "run_starts": len(starts),
        "ckpt_rounds": [c.get("round") for c in ckpt],
        "raw_steps_count": len(raw["steps"]),
        # compute spent, including rounds dropped by the validity rule (they were run and will be rerun)
        "logged_round_seconds": sum(r.get("seconds") or 0.0 for r in raw["rounds"]),
        "logged_eval_seconds": sum(e.get("seconds") or 0.0 for e in raw["evals"]),
        "logged_rounds_with_seconds": sum(1 for r in raw["rounds"] if r.get("seconds") is not None),
    })
    return run


def load_export(export_dir: Path, validity: dict, substitutes: dict | None = None) -> dict:
    export_dir = Path(export_dir)
    man_p = export_dir / "MANIFEST.json"
    manifest = json.loads(man_p.read_text()) if man_p.exists() else {"runs": {}}
    runs = {}
    for d in sorted(p for p in export_dir.iterdir() if p.is_dir()):
        if parse_run_id(d.name) is None:
            continue
        runs[d.name] = load_run(d, d.name, validity, manifest["runs"].get(d.name))
    subs = {}
    for rid, rel in (substitutes or {}).items():
        sd = (export_dir / rel).resolve()
        if parse_run_id(rid) is None or not (sd / "rounds.jsonl").exists():
            raise FileNotFoundError(f"substitute for {rid}: no rounds.jsonl in {sd}")
        live = runs.get(rid)
        runs[rid] = load_run(sd, rid, validity, None)
        runs[rid]["substituted_from"] = str(sd)
        runs[rid]["live_attempt_last_round"] = live["logged_last_round"] if live else 0
        subs[rid] = {"from": str(sd), "valid_rounds": runs[rid]["last_valid_round"],
                     "live_attempt_rounds": runs[rid]["live_attempt_last_round"]}
    return {"manifest_time": manifest.get("time_utc"), "export_dir": str(export_dir), "runs": runs,
            "substitutes": subs}


# ---------------------------------------------------------------------------------------------- baselines
def load_eval_baseline(results: Path = RESULTS) -> dict:
    """Round-0 held-out and panel evaluation (one shared job, same seeds as the in-run evals)."""
    p = results / "boi-A-phase-eval" / "eval_baseline.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text())
    return {"round": d.get("round", 0), "sets": d.get("sets", {})}


def load_item_baselines(results: Path = RESULTS) -> dict:
    """Per selected item: k successes in n=128 fresh baseline draws, role (train/heldout). Keyed by task then id."""
    out = {"math": {}, "puzzle": {}}
    for task, pref in (("math", "boi-A-base-math-"), ("puzzle", "boi-A-base-puzzle-")):
        for d in sorted(results.glob(pref + "*")):
            p = d / "summary.json"
            if not p.exists():
                continue
            for it in json.loads(p.read_text()).get("items", []):
                out[task][it["id"]] = {"k": it["k"], "n": it["n"], "role": it.get("role"), "cens": it.get("cens")}
    return out
