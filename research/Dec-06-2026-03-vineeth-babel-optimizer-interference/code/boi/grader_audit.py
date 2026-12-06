"""Grader audit (mandate section 5): read-only, CPU.

python -m boi.grader_audit --phase A --results DIR

1. Every zero-success item flagged by select.py (lenient match of an extracted answer to gold): each draw whose
   answer leniently matches gold, with gold, answer, status, the strict regrade, and the response tail.
2. A seeded sample of 24 scored draws per family over the selected train and held-out items (half graded correct,
   half graded wrong where possible), with gold, answer, status and the response tail, for manual reading.
3. The source of Reasoning Gym's score_answer for the puzzle tasks in use.
"""

import argparse
import gzip
import inspect
import json
import random
from collections import defaultdict
from pathlib import Path

from boi.common import PROJ_DATA, save_json, stream_seed
from boi.grading import grade
from boi.select import lenient_match, read_screen

PER_FAMILY = 24
TAIL = 400


def load_cands(task):
    out = {}
    for cf in sorted((PROJ_DATA / "candidates").glob(f"{task}*.jsonl")):
        for l in cf.read_text().splitlines():
            if l.strip():
                x = json.loads(l)
                out[x["id"]] = x
    return out


def texts_for(root: Path, want: dict) -> dict:
    """want: id -> set of draw indices. Returns (id, d) -> text."""
    got = {}
    for gz in sorted(root.rglob("texts/*.jsonl.gz")):
        with gzip.open(gz, "rt") as f:
            for l in f:
                if not any(f'"{i}"' in l[:200] for i in want):
                    continue
                r = json.loads(l)
                for t in r["texts"]:
                    if t["d"] in want.get(r["id"], ()):
                        got[(r["id"], t["d"])] = t["text"]
    return got


def positives_and_latex_space(a):
    """Audit part 2. (a) Every draw graded correct on a selected math item (train + held-out): gold, answer, and
    the full boxed answer, for reading each success. (b) Puzzles, all screened items: draws graded wrong whose
    answer becomes correct when the LaTeX space "\\ " is read as a space; per item, and k after that change."""
    from boi.grading import word_task_correct
    pdir = PROJ_DATA / f"phase{a.phase}"
    out = {"math_positives": [], "latex_space": {}}
    cand = load_cands("math")
    screen = read_screen(pdir / "screen" / "math")
    for split in ("train", "heldout"):
        for x in json.loads((pdir / "selected" / f"math_{split}.json").read_text())["items"]:
            for d in screen[x["id"]]["draws"]:
                if d["c"]:
                    out["math_positives"].append({"id": x["id"], "split": split, "k": x["screen"]["k"], "gold": x["answer"],
                                                  "d": d["d"], "a": d.get("a")})
    pc = load_cands("puzzle")
    ps = read_screen(pdir / "screen" / "puzzle")
    sel = {}
    for split in ("train", "heldout"):
        for x in json.loads((pdir / "selected" / f"puzzle_{split}.json").read_text())["items"]:
            sel[x["id"]] = split
    for iid, r in ps.items():
        it = pc.get(iid)
        if it is None:
            continue
        fix = [d["d"] for d in r["draws"] if not d["c"] and "\\ " in (d.get("a") or "")
               and word_task_correct(it["grader"]["task"], it["grader"]["entry"], d["a"].replace("\\ ", " "))]
        n_ls = sum("\\ " in (d.get("a") or "") for d in r["draws"])
        if n_ls:
            out["latex_space"][iid] = {"role": it["role"], "selected": sel.get(iid), "k": r["k"], "n": r["n"],
                                       "draws_with_latex_space": n_ls, "would_be_correct": len(fix),
                                       "k_after": r["k"] + len(fix)}
    v = out["latex_space"].values()
    out["latex_space_summary"] = {"items_with_any": len(out["latex_space"]),
                                  "draws_would_flip": sum(x["would_be_correct"] for x in v),
                                  "screened_draws": sum(r["n"] for r in ps.values()),
                                  "selected_items_affected": sorted(i for i, x in out["latex_space"].items()
                                                                    if x["selected"] and x["would_be_correct"])}
    save_json(Path(a.results) / "grader_audit2.json", out)
    print(json.dumps(out["latex_space_summary"]), len(out["math_positives"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="A")
    ap.add_argument("--results", required=True)
    ap.add_argument("--part2", action="store_true")
    a = ap.parse_args()
    if a.part2:
        return positives_and_latex_space(a)
    pdir = PROJ_DATA / f"phase{a.phase}"
    rep = json.loads((pdir / "selected" / "selection_report.json").read_text())
    out = {"flagged": [], "sample": {}, "scorers": {}}
    for task in ("math", "puzzle"):
        cand = load_cands(task)
        screen = read_screen(pdir / "screen" / task)
        flagged = rep[f"{task}_train"]["grader_flags"] + rep[f"{task}_heldout"]["grader_flags"]
        want = defaultdict(set)
        fl_rows = []
        for iid in flagged:
            it, r = cand[iid], screen[iid]
            gold = str(it["answer"])
            hits = [d for d in r["draws"] if lenient_match(gold, d.get("a", ""))]
            out.setdefault("flag_counts", {})[iid] = len(hits)
            for d in hits[:6]:                      # first 6 matching draws per flagged item
                want[iid].add(d["d"])
                fl_rows.append((iid, d))
        sel = []
        for split in ("train", "heldout"):
            sel += [x["id"] for x in json.loads((pdir / "selected" / f"{task}_{split}.json").read_text())["items"]]
        by_fam = defaultdict(lambda: {"ok": [], "bad": []})
        for iid in sel:
            for d in screen[iid]["draws"]:
                by_fam[cand[iid]["family"]]["ok" if d["c"] else "bad"].append((iid, d))
        picks = {}
        for fam in sorted(by_fam):
            rng = random.Random(stream_seed(a.phase, "grader-audit", fam))
            ok, bad = sorted(by_fam[fam]["ok"], key=lambda x: (x[0], x[1]["d"])), sorted(by_fam[fam]["bad"], key=lambda x: (x[0], x[1]["d"]))
            n_ok = min(len(ok), PER_FAMILY // 2)
            p = rng.sample(ok, n_ok) + rng.sample(bad, min(len(bad), PER_FAMILY - n_ok))
            picks[fam] = p
            for iid, d in p:
                want[iid].add(d["d"])
        txt = texts_for(pdir / "screen" / task, want)
        for iid, d in fl_rows:
            it = cand[iid]
            t = txt.get((iid, d["d"]))
            rg = grade(it["grader"], t, d["s"] == "truncated") if t is not None else None
            out["flagged"].append({"id": iid, "family": it["family"], "gold": str(it["answer"]), "d": d["d"], "a": d.get("a"),
                                   "s": d["s"], "regrade": rg, "tail": t[-TAIL:] if t else None})
        for fam, p in picks.items():
            out["sample"][fam] = [{"id": iid, "gold": str(cand[iid]["answer"]), "d": d["d"], "a": d.get("a"), "s": d["s"],
                                   "c": d["c"], "tail": (txt.get((iid, d["d"])) or "")[-TAIL:]} for iid, d in p]
    import reasoning_gym as rg
    for name in ("word_sorting", "letter_jumble", "spell_backward", "caesar_cipher"):
        ds = rg.create_dataset(name, size=1, seed=0)
        out["scorers"][name] = inspect.getsource(type(ds).score_answer)
    save_json(Path(a.results) / "grader_audit.json", out)
    print(json.dumps({"flagged_draws": len(out["flagged"]), "families": {k: len(v) for k, v in out["sample"].items()}}))


if __name__ == "__main__":
    main()
