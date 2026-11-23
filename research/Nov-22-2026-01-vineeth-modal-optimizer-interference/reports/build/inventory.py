"""Run inventory for the report appendix: every job in the ledger with its final state, rounds trained, GPU time and
estimated cost (run time × the list price recorded at submission). Writes reports/tables/inventory.md.
Run: ~/.venvs/qis-analysis/bin/python reports/build/inventory.py"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"


def main():
    sub, fin = {}, {}
    for line in open(ART / "LEDGER.jsonl"):
        r = json.loads(line)
        if "expid" in r and "rate_usd_h" in r:
            sub[r["seq"]] = r
        elif r.get("event") == "final":
            fin[r["seq"]] = r
    rows = {}
    for seq, s in sorted(sub.items()):
        f = fin.get(seq, {})
        used = f.get("used_s") or 0.0
        e = rows.setdefault(s["expid"], dict(jobs=0, states=[], hours=0.0, cost=0.0, gpu=s.get("gpu") or "cpu"))
        e["jobs"] += 1
        e["states"].append(f.get("state", "?"))
        e["hours"] += used / 3600
        e["cost"] += used / 3600 * s["rate_usd_h"]
    L = ["| job | jobs submitted | final states | resource | rounds in the record | hours | estimated cost ($) |",
         "|---|---|---|---|---|---|---|"]
    tot = 0.0
    for k in sorted(rows):
        e = rows[k]
        rj = ART / "results" / k / "rounds.jsonl"
        rounds = sum(1 for _ in open(rj)) if rj.exists() else "–"
        tot += e["cost"]
        L.append(f"| {k} | {e['jobs']} | {', '.join(sorted(set(e['states'])))} | {e['gpu']} | {rounds} | "
                 f"{e['hours']:.2f} | {e['cost']:.2f} |")
    L.append(f"| **total** | | | | | | **{tot:.2f}** |")
    (ROOT / "reports" / "tables" / "inventory.md").write_text("\n".join(L) + "\n")
    print(f"{len(rows)} jobs, estimated ${tot:.2f}")


if __name__ == "__main__":
    main()
