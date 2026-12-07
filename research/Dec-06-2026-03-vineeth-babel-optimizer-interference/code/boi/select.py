"""Eligibility and balanced selection (mandate section 5, "Eligibility"). CPU.

python -m boi.select --phase A [--audit-clear FILE] [--audit-exclude FILE] --results DIR

Rule (identical for the four splits math/puzzle x train/held-out):
  eligible  <=> exactly 64 scored draws and 0 <= k <= 5 (invalid/truncated answers count as failures), the item
                is not flagged as a possible grader defect (unless an audit clears it), and it passed quality rules.
  target    11 items for k = 0, 1, 2, 3 and 10 for k = 4, 5 (64 per split; same histogram for both tasks).
  within a bin: families (math: top-level Omni-MATH domain; puzzle: task) are visited round-robin in a seeded
                order; items within a family in a seeded order. Seed: stream_seed(phase, 'select', task, split).
  scarce bin: first expand the candidate pool (screen more); if still short, give the missing slots to the
                nearest bin with spare items (k-1 first, then k+1), and record the move.
Zero-success items whose extracted answer equals the gold answer under a lenient string/number comparison are
flagged as possible grader defects and listed for audit.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from boi.common import PROJ_DATA, load_json, save_json, sha256_file, stream_seed

TARGET = {0: 11, 1: 11, 2: 11, 3: 11, 4: 10, 5: 10}
SPLITS = {"train": "train", "heldout": "heldout"}


def read_screen(d: Path) -> dict:
    out = {}
    for f in sorted(d.rglob("shard*.jsonl")):
        for l in f.read_text().splitlines():
            try:
                r = json.loads(l)
            except Exception:
                continue
            out[r["id"]] = r
    return out


def _num(s):
    try:
        return float(s.replace(",", "").replace("$", "").strip())
    except Exception:
        return None


def lenient_match(gold: str, ans: str) -> bool:
    if not ans:
        return False
    norm = lambda x: re.sub(r"[\s$\\{}]|\\text|\\mathrm|dfrac|tfrac|frac", "", x.lower())
    if norm(gold) == norm(ans):
        return True
    a, b = _num(gold), _num(ans)
    return a is not None and b is not None and abs(a - b) <= 1e-9 * max(1, abs(a))


def select_split(items: dict, screen: dict, task: str, split: str, phase: str, cleared: set,
                 excluded: set = frozenset()) -> tuple[list, dict]:
    elig, flags, excl = defaultdict(list), [], Counter()
    for iid, r in screen.items():
        it = items.get(iid)
        if it is None or it["role"] != split:
            continue
        if iid in excluded:              # quality rule: the grader audit found the item cannot be graded reliably
            excl["audit_excluded"] += 1
            continue
        if r["n"] != 64:
            excl["censored_or_incomplete" if r.get("censored") else "incomplete"] += 1
            continue
        k = r["k"]
        if k > 5:
            excl["k_gt5"] += 1
            continue
        if k == 0:
            gold = it["answer"] if task == "math" else str(it["answer"])
            if any(lenient_match(gold, d.get("a", "")) for d in r["draws"]) and iid not in cleared:
                flags.append(iid)
                excl["flag_grader_defect"] += 1
                continue
        elig[k].append(iid)
    rng = random.Random(stream_seed(phase, "select", task, split))
    chosen, moves = {}, []
    spare = {k: list(v) for k, v in elig.items()}
    need = dict(TARGET)
    for k in sorted(need):
        lst = spare.get(k, [])
        by_f = defaultdict(list)
        for iid in sorted(lst):
            by_f[items[iid]["family"]].append(iid)
        for f in by_f:
            rng.shuffle(by_f[f])
        fams = sorted(by_f)
        rng.shuffle(fams)
        pick = []
        while len(pick) < need[k] and any(by_f[f] for f in fams):
            for f in fams:
                if by_f[f] and len(pick) < need[k]:
                    pick.append(by_f[f].pop(0))
        chosen[k] = pick
        spare[k] = [i for f in fams for i in by_f[f]]
    for k in sorted(need):              # redistribute only after the pool is exhausted
        short = need[k] - len(chosen[k])
        for nb in (k - 1, k + 1, k - 2, k + 2):
            if short <= 0:
                break
            if nb in spare and spare[nb]:
                take = spare[nb][:short]
                spare[nb] = spare[nb][short:]
                chosen[nb].extend(take)
                moves.append({"from_bin": k, "to_bin": nb, "n": len(take)})
                short -= len(take)
        if short > 0:
            moves.append({"from_bin": k, "unfilled": short})
    sel = [iid for k in sorted(chosen) for iid in chosen[k]]
    report = {"eligible_per_k": {k: len(elig.get(k, [])) for k in range(6)},
              "selected_per_k": {k: len(chosen.get(k, [])) for k in range(6)},
              "target_per_k": TARGET, "moves": moves, "exclusions": dict(excl), "grader_flags": flags,
              "selected": len(sel), "complete": len(sel) == 64,
              "family_counts": dict(Counter(items[i]["family"] for i in sel))}
    return sel, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--audit-clear", default=None, help="JSON list of flagged ids cleared by the grader audit")
    ap.add_argument("--audit-exclude", default=None, help="JSON list of ids the grader audit excludes (quality)")
    ap.add_argument("--results", default=None)
    a = ap.parse_args()
    pdir = PROJ_DATA / f"phase{a.phase}"
    cleared = set(json.loads(Path(a.audit_clear).read_text())) if a.audit_clear else set()
    excluded = set(json.loads(Path(a.audit_exclude).read_text())) if a.audit_exclude else set()
    out = pdir / "selected"
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for task in ("math", "puzzle"):
        cand = {}
        for cf in sorted((PROJ_DATA / "candidates").glob(f"{task}*.jsonl")):   # frozen pool + expansions
            for l in cf.read_text().splitlines():
                if l.strip():
                    x = json.loads(l)
                    cand[x["id"]] = x
        screen = read_screen(pdir / "screen" / task)
        for split in ("train", "heldout"):
            sel, rep = select_split(cand, screen, task, split, a.phase, cleared, excluded)
            items = []
            for iid in sel:
                it = dict(cand[iid])
                r = screen[iid]
                it["screen"] = {"k": r["k"], "n": r["n"], "mean_tokens": sum(d["t"] for d in r["draws"]) / r["n"],
                                "truncated": sum(d["s"] == "truncated" for d in r["draws"]),
                                "status": dict(Counter(d["s"] for d in r["draws"]))}
                items.append(it)
            f = out / f"{task}_{split}.json"
            save_json(f, {"phase": a.phase, "task": task, "split": split, "rule": __doc__.splitlines()[0], "items": items,
                          "report": rep})
            rep["sha256"] = sha256_file(f)
            summary[f"{task}_{split}"] = rep
        # panel: unscreened, identical across phases
        pan = [cand[i] for i in sorted(cand) if cand[i]["role"] == "panel"]
        save_json(out / f"{task}_panel.json", {"task": task, "split": "panel", "items": pan})
        summary[f"{task}_panel"] = {"n": len(pan), "sha256": sha256_file(out / f"{task}_panel.json")}
    summary["audit"] = {"cleared": sorted(cleared), "excluded": sorted(excluded)}
    save_json(out / "selection_report.json", summary)
    if a.results:
        save_json(Path(a.results) / "selection_report.json", summary)
    print(json.dumps({k: {kk: v.get(kk) for kk in ("eligible_per_k", "selected_per_k", "complete", "n")} for k, v in summary.items() if k != "audit"}, indent=1))


if __name__ == "__main__":
    main()
