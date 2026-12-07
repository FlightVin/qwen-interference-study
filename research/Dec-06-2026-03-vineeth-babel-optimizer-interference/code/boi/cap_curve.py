"""Thinking-mode cap choice (mandate section 5, Decoding): from a cap pilot run at a long cap, what each shorter cap
would do. A draw longer than the cap would be truncated (and graded wrong); shorter draws are unchanged.

python -m boi.cap_curve --dir PILOT_DIR [--dir ...] --out FILE

Per cap: truncation rate, success rate (correct and within the cap), share of the long-cap success kept, mean
generated tokens (cost), and the share of items whose success count k changes. Development items only.
"""

import argparse
import json
from pathlib import Path

from boi.common import save_json

CAPS = (8192, 12288, 16384, 20480, 24576, 28672, 30720)


def curve(d: Path) -> dict:
    recs = [json.loads(l) for f in sorted(d.glob("shard*.jsonl")) for l in f.read_text().splitlines() if l.strip()]
    draws = [(r["id"], dd["t"], dd["s"]) for r in recs for dd in r["draws"]]
    n = len(draws)
    full_ok = sum(s == "ok" for _, _, s in draws)
    out = {"items": len(recs), "draws": n, "pilot_cap_truncated": sum(s == "truncated" for _, _, s in draws) / max(1, n)}
    for cap in CAPS:
        ok = sum(s == "ok" and t <= cap for _, t, s in draws)
        trunc = sum(t >= cap or s == "truncated" for _, t, s in draws)
        k_full, k_cap = {}, {}
        for i, t, s in draws:
            k_full[i] = k_full.get(i, 0) + (s == "ok")
            k_cap[i] = k_cap.get(i, 0) + (s == "ok" and t <= cap)
        out[str(cap)] = {"trunc": trunc / n, "success": ok / n, "kept": ok / max(1, full_ok),
                         "mean_tokens": sum(min(t, cap) for _, t, _ in draws) / n,
                         "items_k_changed": sum(k_full[i] != k_cap[i] for i in k_full) / max(1, len(k_full))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {Path(d).parent.parent.name + "/" + Path(d).name: curve(Path(d)) for d in a.dir}
    save_json(a.out, res, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
