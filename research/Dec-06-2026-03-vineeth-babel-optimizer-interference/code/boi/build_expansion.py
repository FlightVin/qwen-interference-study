"""Expansion of the math candidate pools with AIME 1983-2024 (mandate: "expand scarce bins before redistributing").

python -m boi.build_expansion --results DIR
Source: HF dataset di-zhang-fdu/AIME_1983_2024 (integer answers 0-999), pinned revision recorded.
Rules: same prompt and grader as Omni-MATH candidates; drop items whose problem is a near-duplicate (Jaccard of 5-char
shingles >= 0.6) of ANY existing math candidate (any role) or of another AIME item; remaining items get role
train/held-out 50/50 by a seeded hash of the id (no dev/panel: those are frozen). Never edits math.jsonl or the frozen
role manifest; writes candidates/math_ext1.jsonl and candidates/expansion1_manifest.json.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from boi import candidates as C
from boi.common import PROJ_DATA, save_json, sha256_file, stream_seed

SRC = "di-zhang-fdu/AIME_1983_2024"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=None)
    a = ap.parse_args()
    out = PROJ_DATA / "candidates" / "math_ext1.jsonl"
    if out.exists():
        print("exists", out)
        return
    from datasets import load_dataset
    from huggingface_hub import HfApi
    rev = HfApi().dataset_info(SRC).sha
    ds = load_dataset(SRC, revision=rev, split="train")
    cols = ds.column_names
    qk = next(c for c in cols if c.lower() in ("question", "problem"))
    ak = next(c for c in cols if c.lower() == "answer")
    old = [json.loads(l) for l in (PROJ_DATA / "candidates" / "math.jsonl").read_text().splitlines() if l.strip()]
    new, excl = [], Counter()
    for r in ds:
        ans = str(r[ak]).strip()
        try:
            v = int(float(ans))
        except Exception:
            excl["non_integer_answer"] += 1
            continue
        if abs(v) <= 2:
            excl["guessable"] += 1
            continue
        y = r.get("Year") or r.get("year")
        n = r.get("Problem Number") or r.get("problem_number") or r.get("ID")
        part = r.get("Part") or ""
        iid = f"aime-{y}-{part or 'x'}-{n}".replace(" ", "")
        prob = r[qk]
        new.append({"id": iid, "task": "math", "family": "math:AIME", "source": "AIME", "source_index": str(r.get("ID", iid)),
                    "difficulty": None, "domain": "AIME", "source_contest": f"AIME {y} {part}".strip(), "problem": prob,
                    "answer": str(v), "prompt": f"{C.PROMPT_PREFIX}\n\n{prob}", "grader": {"type": "math", "gold": str(v)}})
    allit = [{"id": o["id"], "problem": o["problem"]} for o in old] + new
    cl = C.clusters(allit, "problem", thresh=0.6)
    old_cl = {cl[o["id"]] for o in old}
    seen, keep = set(), []
    for it in new:
        c = cl[it["id"]]
        if c in old_cl:
            excl["dup_of_existing_candidate"] += 1
            continue
        if c in seen:
            excl["dup_within_aime"] += 1
            continue
        seen.add(c)
        it["cluster"] = "x" + c
        it["role"] = "train" if stream_seed("expansion1", it["id"]) % 2 == 0 else "heldout"
        it["historical_role"] = None
        keep.append(it)
    with open(out, "w") as f:
        for it in keep:
            f.write(json.dumps(it) + "\n")
    man = {"source": SRC, "revision": rev, "columns": cols, "rows": len(ds), "kept": len(keep),
           "roles": dict(Counter(i["role"] for i in keep)), "exclusions": dict(excl), "sha256": sha256_file(out),
           "rule": __doc__.strip().splitlines()[0]}
    save_json(PROJ_DATA / "candidates" / "expansion1_manifest.json", man)
    if a.results:
        save_json(Path(a.results) / "expansion1_manifest.json", man)
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
