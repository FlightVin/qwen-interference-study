"""Engineering split from DEVELOPMENT items only (canaries, timing, resume tests). Never used for results.

python -m boi.dev_split --out $PROJ_DATA/dev_split
math_train: the 64 dev math items; puzzle_train: 64 dev puzzles (round-robin over tasks/levels);
math_heldout / puzzle_heldout: 16 further dev puzzles and 16 dev math (re-used) for evaluation-path tests.
"""
import argparse
import json
from pathlib import Path

from boi.common import PROJ_DATA, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PROJ_DATA / "dev_split"))
    a = ap.parse_args()
    load = lambda n: [json.loads(l) for l in (PROJ_DATA / "candidates" / f"{n}.jsonl").read_text().splitlines() if l.strip()]
    m = sorted([x for x in load("math") if x["role"] == "dev"], key=lambda x: x["id"])
    p = sorted([x for x in load("puzzle") if x["role"] == "dev"], key=lambda x: (x["task"], str(x["level"]), x["id"]))
    rr, by = [], {}
    for x in p:
        by.setdefault((x["task"], str(x["level"])), []).append(x)
    keys = sorted(by)
    while len(rr) < 80 and any(by.values()):
        for k in keys:
            if by[k] and len(rr) < 80:
                rr.append(by[k].pop(0))
    out = Path(a.out)
    save_json(out / "math_train.json", {"items": m[:64]})
    save_json(out / "puzzle_train.json", {"items": rr[:64]})
    save_json(out / "math_heldout.json", {"items": m[:16]})
    save_json(out / "puzzle_heldout.json", {"items": rr[64:80]})
    print(len(m), len(rr))


if __name__ == "__main__":
    main()
