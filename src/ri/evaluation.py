"""Held-out evaluations (PROJECT.md section 8, "Evaluations"): sampling seed seed_for(id, "eval") per
problem, the same in every run. Per set: pass@1, pass@k for k = 2, 4, 8 (up to the attempts), mean tokens,
truncation rate, rate without a boxed answer, success within 1k/2k/4k/8k tokens, per-problem counts."""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

from ri.metrics import summarize
from ri.seeds import seed_for
from ri.store import save_json


def evaluate(sampler, sets: dict, spec: dict, names: list[str], n_per_set: dict, r: int, run_dir: Path,
             out_dir: Path, limit: int | None = None) -> dict:
    """sets: name -> items (None: skipped and recorded as missing). Writes eval_r<NNN>.json to run_dir and
    out_dir and every sampled answer to run_dir/samples/eval_r<NNN>.jsonl.gz."""
    t0 = time.time()
    items, missing = [], []
    for name in names:
        its = sets.get(name)
        if its is None:
            missing.append(name)
            continue
        for it in its[:limit] if limit else its:
            s = spec[it["id"]]
            items.append({"key": f"{name}|{it['id']}", "prompt": s["prompt"], "grader": s["grader"],
                          "n": n_per_set[name], "seed": seed_for(it["id"], "eval")})
    res = sampler.sample(items) if items else {}
    (run_dir / "samples").mkdir(parents=True, exist_ok=True)
    with gzip.open(run_dir / "samples" / f"eval_r{r:03d}.jsonl.gz.tmp", "wt") as f:
        for key, atts in res.items():
            for i, a in enumerate(atts):
                f.write(json.dumps({"key": key, "attempt": i, "text": a["text"], "correct": a["correct"],
                                    "tokens": a["tokens"], "truncated": a["truncated"],
                                    "answer": a.get("answer")}) + "\n")
    (run_dir / "samples" / f"eval_r{r:03d}.jsonl.gz.tmp").replace(run_dir / "samples" / f"eval_r{r:03d}.jsonl.gz")
    out = {"round": r, "sets": {}, "missing_sets": missing}
    for name in names:
        if name in missing:
            continue
        rows = {k.split("|", 1)[1]: v for k, v in res.items() if k.startswith(name + "|")}
        per = {k: summarize(v) for k, v in rows.items()}
        ms = list(per.values())
        mean = lambda f: sum(f(m) for m in ms) / len(ms)
        unboxed = sum(a.get("answer") is None for v in rows.values() for a in v) / max(1, sum(len(v) for v in rows.values()))
        out["sets"][name] = {
            "n_items": len(ms), "attempts": n_per_set[name],
            "pass@k": {k: mean(lambda m: m["pass@k"][k]) for k in ms[0]["pass@k"] if int(k) <= 8},
            "mean_tokens": mean(lambda m: m["efficiency"]["mean_tokens"]),
            "truncation_rate": mean(lambda m: m["efficiency"]["truncation_rate"]),
            "unboxed_rate": unboxed,
            "success_within_tokens": {b: mean(lambda m: m["efficiency"]["success_within_tokens"][b])
                                      for b in ms[0]["efficiency"]["success_within_tokens"]},
            "per_problem_correct": {k: m["n_correct"] for k, m in per.items()},
        }
    out["seconds"] = round(time.time() - t0, 1)
    save_json(run_dir / f"eval_r{r:03d}.json", out)
    save_json(out_dir / f"eval_r{r:03d}.json", out)
    print(f"== eval r{r}: " + ", ".join(f"{k} pass@1 {v['pass@k']['1']:.3f}" for k, v in out["sets"].items())
          + (f" (missing: {missing})" if missing else "") + f" ({out['seconds']:.0f} s)", flush=True)
    return out
