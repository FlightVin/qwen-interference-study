"""Compact summary of a screening/pilot shard (harvested; <= a few hundred KB)."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from boi.common import PROJ_DATA, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--by-level", action="store_true")
    a = ap.parse_args()
    d = Path(a.dir)
    files = [d / f"shard{a.shard:03d}.jsonl"] if a.shard is not None else sorted(d.glob("shard*.jsonl"))
    recs = [json.loads(l) for f in files for l in f.read_text().splitlines() if l.strip()]
    task = recs[0]["task"] if recs else None
    cand = {}
    if recs:
        name = "math" if recs[0]["task"] == "math" else "puzzle"
        for l in [l for cf in sorted((PROJ_DATA / "candidates").glob(f"{name}*.jsonl")) for l in cf.read_text().splitlines()]:
            x = json.loads(l)
            cand[x["id"]] = {"level": x.get("level"), "family": x.get("family"), "difficulty": x.get("difficulty")}
    items = []
    st, toks, rt = Counter(), [], []
    for r in recs:
        st.update(dd["s"] for dd in r["draws"])
        toks.extend(dd["t"] for dd in r["draws"])
        rt.extend(dd.get("rt", 0) for dd in r["draws"])
        c = cand.get(r["id"], {})
        items.append({"id": r["id"], "k": r["k"], "n": r["n"], "cens": r.get("censored", False), "role": r["role"],
                      "fam": c.get("family"), "lvl": c.get("level"), "diff": c.get("difficulty"),
                      "trunc": sum(dd["s"] == "truncated" for dd in r["draws"]),
                      "nobox": sum(dd["s"] in ("no_box", "no_final") for dd in r["draws"]),
                      "mt": round(sum(dd["t"] for dd in r["draws"]) / max(1, r["n"]), 1)})
    hist = Counter((it["role"], min(it["k"], 6) if it["n"] == 64 else "cens") for it in items)
    out = {"n_items": len(items), "status": dict(st), "draws": len(toks),
           "mean_tokens": sum(toks) / max(1, len(toks)), "max_tokens": max(toks) if toks else None,
           "mean_reasoning_tokens": sum(rt) / max(1, len(rt)),
           "hist_role_k": {f"{k[0]}|{k[1]}": v for k, v in sorted(hist.items(), key=str)}, "items": items}
    if a.by_level:
        g = defaultdict(lambda: [0, 0, 0])
        for it in items:
            key = f"{it['fam']}|L{it['lvl']}"
            g[key][0] += it["k"]
            g[key][1] += it["n"]
            g[key][2] += 1
        out["by_level"] = {k: {"items": v[2], "p": v[0] / max(1, v[1])} for k, v in sorted(g.items())}
    save_json(a.out, out, indent=None)
    print(json.dumps({k: v for k, v in out.items() if k != "items"}, indent=1)[:3000])


if __name__ == "__main__":
    main()
