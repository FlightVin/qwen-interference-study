"""Datasets, pools, prompts and probe answers (PROJECT.md section 5).

Phase-2 datasets are read from /data/phase2-main-study/data/final/ and their SHA-256 is checked. The study's
own pools live in /data/<study>/pools/; each is optional, so a run can start before the hard-puzzle pools
exist (PROJECT.md section 7, step 6). Pool files:
  hardpz_train.json, hardpz_heldout.json, easy_heldout.json   {"items": [puzzle items as companion_unrelated]}
  probes_easy.json, probes_hardpz.json                        {"items": [{"id", "task", "question", "answers": [2 texts]}]}
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from ri import config
from ri.prompts import math_prompt, word_task_prompt
from ri.store import load_json

POOL_FILES = ("hardpz_train", "hardpz_heldout", "easy_heldout", "probes_easy", "probes_hardpz",
              "hard_heldout_large")   # the last: study 02 (src/scripts/build_heldout.py)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_datasets(fake: bool = False) -> tuple[dict, dict]:
    """Returns (datasets, hashes). Exits if a phase-2 file is missing or its hash differs."""
    d, hashes = {}, {}
    for k, want in config.DATASET_SHA12.items():
        p = config.FINAL / f"{k}.json"
        if not p.exists():
            sys.exit(f"missing dataset {p}")
        h = sha256(p)
        if not h.startswith(want):
            sys.exit(f"dataset {k}: SHA-256 {h[:12]} != {want}")
        hashes[k] = h
        d[k] = load_json(p)
    return d, hashes


def load_pools(fake: bool = False, d: dict | None = None) -> tuple[dict, dict]:
    """Returns ({name: data or None}, {name: sha256 or None}). With fake=True a missing pool is replaced by
    the easy training pool (CPU tests only)."""
    pools, hashes = {}, {}
    for k in POOL_FILES:
        p = config.POOLS / f"{k}.json"
        if p.exists():
            pools[k], hashes[k] = load_json(p), sha256(p)
        else:
            pools[k], hashes[k] = None, None
    if fake and d is not None:
        easy = d["companion_unrelated"]
        for k in ("hardpz_train", "hardpz_heldout", "easy_heldout"):
            if pools[k] is None:
                pools[k] = easy
        if pools["hard_heldout_large"] is None:
            pools["hard_heldout_large"] = d["hard_heldout"]
        for k in ("probes_easy", "probes_hardpz"):
            if pools[k] is None:
                pools[k] = {"items": [{"id": it["id"], "task": it["task"], "question": it["question"],
                                       "answers": [it["answer"], it["answer"]]} for it in easy["items"][:8]]}
    return pools, hashes


def puzzle_spec(it: dict) -> dict:
    return {"prompt": word_task_prompt(it["question"]),
            "grader": {"type": "word_task", "task": it["task"], "entry": it["entry"]}}


def item_specs(d: dict, pools: dict) -> dict:
    """id -> {prompt, grader} for every item a run can sample."""
    spec = {}
    for k in ("hard_train", "hard_heldout", "math500_check"):
        for it in d[k]["items"]:
            spec[it["id"]] = {"prompt": math_prompt(it["problem"]), "grader": {"type": "math", "gold": it["answer"]}}
    if pools.get("hard_heldout_large"):
        for it in pools["hard_heldout_large"]["items"]:
            spec[it["id"]] = {"prompt": math_prompt(it["problem"]), "grader": {"type": "math", "gold": it["answer"]}}
    for it in d["companion_unrelated"]["items"]:
        spec[it["id"]] = puzzle_spec(it)
    for k in ("hardpz_train", "hardpz_heldout", "easy_heldout"):
        if pools.get(k):
            for it in pools[k]["items"]:
                spec[it["id"]] = puzzle_spec(it)
    return spec


def eval_sets(d: dict, pools: dict) -> dict:
    """Evaluation set name -> items (None when the pool does not exist yet)."""
    g = lambda k: pools[k]["items"] if pools.get(k) else None
    return {"hard_heldout": d["hard_heldout"]["items"], "hard_train": d["hard_train"]["items"],
            "math500": d["math500_check"]["items"], "easy_heldout": g("easy_heldout"),
            "hardpz_heldout": g("hardpz_heldout"), "easy_train": d["companion_unrelated"]["items"],
            "hard_heldout_large": g("hard_heldout_large")}


def _answer_ids(tok, text: str) -> list[int]:
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    return tok(text, add_special_tokens=False)["input_ids"] + [im_end]


def hard_solutions(items: list[dict], chat_ids, tok, per_problem: int | None) -> dict:
    """{id: [(prompt_ids, answer_ids)]}: the stored correct solutions (the first per_problem, or all)."""
    out = {}
    for it in items:
        sols = it["correct_solutions"][:per_problem] if per_problem else it["correct_solutions"]
        pid = chat_ids(math_prompt(it["problem"]))
        out[it["id"]] = [(pid, _answer_ids(tok, s)) for s in sols]
    return out


def probe_solutions(probe: dict | None, chat_ids, tok) -> dict | None:
    if not probe:
        return None
    return {it["id"]: [(chat_ids(word_task_prompt(it["question"])), _answer_ids(tok, a)) for a in it["answers"]]
            for it in probe["items"]}
