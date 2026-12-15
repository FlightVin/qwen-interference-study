"""Phase B screening summary from the offline copy (artifacts/babel-export). Writes out/phaseB_screen.{md,json}.

Run from the study folder:  python3 reports/final/build/phaseB_screen.py
Eligible item: 64 draws and k <= 5 successes (k = number of correct draws). Items in partially screened shards are
complete items: the screen saves an item only after all its draws finish.
"""
import collections, glob, json, os

STUDY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ROOT = os.path.join(STUDY, "artifacts", "babel-export", "proj_data")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def load(pattern):
    items = {}
    for f in sorted(glob.glob(os.path.join(ROOT, pattern), recursive=True)):
        for line in open(f):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue          # a partial last line of a cancelled shard
            items[d["id"]] = d
    return items


def summarize(items):
    roles, elig, fam = collections.Counter(), collections.Counter(), collections.Counter()
    draws = collections.Counter()
    for d in items.values():
        roles[d["role"]] += 1
        for x in d["draws"]:
            draws[x["s"]] += 1
        if d["n"] == 64 and d["k"] <= 5:
            elig[(d["role"], d["k"])] += 1
            fam[(d["role"], d.get("family"))] += 1
    total = sum(draws.values())
    return {"items": dict(roles), "draws": total, "status": dict(draws),
            "truncated_frac": draws["truncated"] / total if total else None,
            "eligible": {r: [elig[(r, k)] for k in range(6)] for r in sorted(roles)},
            "eligible_family": {f"{r}|{f}": n for (r, f), n in sorted(fam.items())}}


def candidates(name):
    p = os.path.join(ROOT, "candidates", name)
    return dict(collections.Counter(json.loads(l).get("role") for l in open(p))) if os.path.exists(p) else None


res = {
    "math_main": summarize(load("phaseB/screen/math/shard*.jsonl")),
    "math_expansion": summarize(load("phaseB/screen/math/math_ext1/shard*.jsonl")),
    "puzzle": summarize(load("phaseB/screen/puzzle/**/shard*.jsonl")),
    "math_main_shards_done": len(glob.glob(os.path.join(ROOT, "phaseB/screen/math/shard*.done"))),
    "math_main_shards": len(glob.glob(os.path.join(ROOT, "phaseB/screen/math/config_shard*.json"))),
    "math_expansion_shards_done": len(glob.glob(os.path.join(ROOT, "phaseB/screen/math/math_ext1/*.done"))),
    "candidates_math": candidates("math.jsonl"),
    "candidates_math_ext1": candidates("math_ext1.jsonl"),
    "candidates_puzzle": candidates("puzzle.jsonl"),
    "target_per_split": [11, 11, 11, 11, 10, 10],
}
os.makedirs(OUT, exist_ok=True)
json.dump(res, open(os.path.join(OUT, "phaseB_screen.json"), "w"), indent=1)
L = ["# Phase B screening (eligible items by k = 0..5; target 11/11/11/11/10/10)", ""]
for k in ("math_main", "math_expansion", "puzzle"):
    r = res[k]
    L.append(f"## {k}\n\nitems screened {r['items']}; draws {r['draws']}; truncated {100 * r['truncated_frac']:.2f}%\n")
    for role, v in r["eligible"].items():
        L.append(f"- {role}: {v}")
    L.append("")
L.append(f"math main shards complete: {res['math_main_shards_done']} of {res['math_main_shards']}; "
         f"expansion shards complete: {res['math_expansion_shards_done']} of 16")
L.append(f"candidates: math {res['candidates_math']}; math_ext1 {res['candidates_math_ext1']}; puzzle {res['candidates_puzzle']}")
open(os.path.join(OUT, "phaseB_screen.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
