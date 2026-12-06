"""Build the candidate universes and freeze split roles (CPU). Run once, before any screening.

python -m boi.build_candidates --out $PROJ_DATA/candidates --results $AE_RESULTS
Writes math.jsonl, puzzle.jsonl (one candidate per line, with role and cluster), roles_manifest.json
(counts, exclusions, settings, SHA-256), and a compact copy of the manifest to --results.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from boi import candidates as C
from boi.common import PROJ_DATA, model_revision, save_json, sha256_file, stream_seed

HIST = Path(__file__).resolve().parents[2] / "data" / "historical" / "historical.json"
N_DEV = {"math": 64, "puzzle": None}      # puzzle dev/panel come from their own generator seeds
N_PANEL = {"math": 64}
PUZZLE_PANEL_PER_TASK = 16                # 4 tasks x 16 = 64 panel puzzles


def load_omni():
    from huggingface_hub import snapshot_download
    pins = json.loads((PROJ_DATA / "models" / "pins.json").read_text())
    rev = pins["datasets"]["KbsdJames/Omni-MATH"]["revision"]
    p = Path(snapshot_download("KbsdJames/Omni-MATH", repo_type="dataset", revision=rev))
    f = sorted(p.rglob("test*.jsonl"))
    assert f, f"no test jsonl under {p}"
    rows = [json.loads(l) for l in f[0].read_text().splitlines() if l.strip()]
    return rows, {"revision": rev, "file": str(f[0].relative_to(p)), "sha256": sha256_file(f[0]), "rows": len(rows)}


def puzzle_key(it):
    return f"{it['task']}::{re.sub(r'[^a-z0-9]+', ' ', str(it['answer']).lower()).strip()}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PROJ_DATA / "candidates"))
    ap.add_argument("--results", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    if (out / "roles_manifest.json").exists():
        print("roles already frozen:", out / "roles_manifest.json")
        return
    hist = json.loads(HIST.read_text())

    # ---------------- math ----------------
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", revision=model_revision("Qwen/Qwen3-1.7B"))
    rows, omni = load_omni()
    math, excl = C.math_universe(rows, lambda s: len(tok(s, add_special_tokens=False)["input_ids"]))
    bad = hist["math_quality_exclusions"]
    math = [m for m in math if m["id"] not in bad]
    excl["quality_review_gold"] = len(bad)
    cl = C.clusters(math, "problem", thresh=0.6)
    roles = C.assign_roles(math, cl, hist["math_roles"], N_DEV["math"], N_PANEL["math"], "math")
    hist_missing = sorted(set(hist["math_roles"]) - {m["id"] for m in math})
    for m in math:
        m["role"], m["cluster"] = roles[m["id"]], cl[m["id"]]
        m["historical_role"] = hist["math_roles"].get(m["id"])

    # ---------------- puzzles ----------------
    pz = []
    for hid, h in hist["puzzles"].items():
        pz.append({"id": hid, "task": h["task"], "family": f"puzzle:{h['task']}", "level": "hist",
                   "config": h["config"], "gen_seed": h["gen_seed"], "question": h["question"],
                   "answer": h["answer"], "prompt": f"{C.PROMPT_PREFIX}\n\n{h['question']}",
                   "grader": {"type": "word_task", "task": h["task"], "entry": h["entry"]},
                   "role": h["role"], "historical_role": h["role"]})
    for role in ("dev", "panel", "train", "heldout"):
        per = PUZZLE_PANEL_PER_TASK if role == "panel" else None
        items = C.puzzle_items(role, per_level=None)
        if role == "panel":   # 16 per task, spread over levels
            by_t = defaultdict(list)
            for it in items:
                by_t[it["task"]].append(it)
            items = []
            for t, lst in by_t.items():
                lv = defaultdict(list)
                for it in lst:
                    lv[it["level"]].append(it)
                k = 0
                while sum(1 for x in items if x["task"] == t) < per:
                    L = sorted(lv)[k % len(lv)]
                    if lv[L]:
                        items.append(lv[L].pop(0))
                    k += 1
        for it in items:
            it["role"], it["historical_role"] = role, None
        pz.extend(items)
    # Near-duplicates: same task and same normalised answer. Keep one role per cluster: historical role, else
    # dev > panel, else a seeded 50/50 choice between train and held-out; drop the members of other roles.
    prio = {"dev": 0, "panel": 1, "heldout": 2, "train": 3}
    by_k = defaultdict(list)
    for it in pz:
        by_k[puzzle_key(it)].append(it)
    keep, pz_excl = [], Counter()
    for k, lst in by_k.items():
        hist_roles = [x["role"] for x in lst if x["historical_role"]]
        roles_here = {x["role"] for x in lst}
        if hist_roles:
            win = hist_roles[0]
        elif roles_here & {"dev", "panel"}:
            win = min(roles_here, key=prio.get)
        elif roles_here == {"train", "heldout"}:    # split a cross-pool duplicate cluster 50/50 (seeded by its key)
            win = "train" if stream_seed(C.ROLE_SEED, "pz-cluster", k) % 2 == 0 else "heldout"
        else:
            win = next(iter(roles_here))
        first = True
        for x in sorted(lst, key=lambda x: (x["historical_role"] is None, x["id"])):
            if x["role"] != win:
                pz_excl[f"dup_cross_role_{x['role']}"] += 1
                continue
            if not first:
                pz_excl[f"dup_within_{x['role']}"] += 1
                continue
            x["cluster"] = k
            keep.append(x)
            first = False
    pz = keep

    out.mkdir(parents=True, exist_ok=True)
    for name, items in (("math", math), ("puzzle", pz)):
        with open(out / f"{name}.jsonl", "w") as f:
            for it in items:
                f.write(json.dumps(it, default=str) + "\n")
    count = lambda items, key: dict(Counter(f"{it['role']}|{it[key]}" for it in items))
    man = {
        "rule": __doc__.strip().splitlines()[0],
        "omni_math": omni,
        "math_exclusions": dict(excl),
        "math_roles": dict(Counter(m["role"] for m in math)),
        "math_role_by_family": count(math, "family"),
        "math_clusters": len(set(cl.values())), "math_candidates": len(math),
        "math_historical_missing_from_universe": hist_missing,
        "puzzle_levels": C.PUZZLE_LEVELS, "puzzle_role_seed_base": C.PUZZLE_ROLE_BASE,
        "puzzle_per_level": C.PUZZLE_PER_LEVEL,
        "puzzle_exclusions": dict(pz_excl), "puzzle_roles": dict(Counter(p["role"] for p in pz)),
        "puzzle_role_by_task": count(pz, "task"),
        "files": {f"{n}.jsonl": sha256_file(out / f"{n}.jsonl") for n in ("math", "puzzle")},
        "historical_file_sha256": sha256_file(HIST),
        "role_seed": C.ROLE_SEED,
    }
    save_json(out / "roles_manifest.json", man)
    ids = {"math": {m["id"]: m["role"] for m in math}, "puzzle": {p["id"]: p["role"] for p in pz}}
    save_json(out / "roles_ids.json", ids, indent=None)
    if a.results:
        save_json(Path(a.results) / "roles_manifest.json", man)
        save_json(Path(a.results) / "roles_ids.json", ids, indent=None)
    print(json.dumps({k: man[k] for k in ("math_roles", "puzzle_roles", "math_exclusions", "puzzle_exclusions")}, indent=1))


if __name__ == "__main__":
    main()
