"""Build the larger hard held-out set of study 02 (owner instruction §1, step 1; DECISIONS of study 02).

Source: Omni-MATH, the source of the 32 training and 32 held-out problems, through the phase-2 candidate list
(difficulty >= 4, single numeric answer, not guessable) and phase 2's screening record of the base model.
Band: 1-8 correct of 128 base attempts (0.8-6.3%), truncation <= 10% of the attempts.

Three groups of problems:
  P0  screened in phase 2 with 128 attempts and in the band (includes the 32 current held-out problems)
  P1  phase-2 candidates never screened (181): new stages A (32), B (32), C (64)
  P2  phase-2 problems stopped after stage A with exactly 2 of 32 correct: new stages B (32) and C (64)
Stopping rules (128 attempts in total): after A, A >= 9 is out (too easy); after A+B, 0 is out (too hard, as in
phase 2) and >= 9 is out; after C, 1-8 of 128 is in the band.
Excluded: the 32 training problems, and near-duplicates of a training or MATH-500 check problem: half or more of
the problem's 8-word sequences occur in that problem (shared contest phrases such as "let ABC be a triangle with"
alone do not exclude).

  python src/scripts/build_heldout.py screen     # GPU; resumable per chunk
  python src/scripts/build_heldout.py select     # CPU; writes pools/hard_heldout_large.json + manifest

Sampling seeds: seed_for(id, "hx-screen/<stage>"); new attempts are independent of phase 2's.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ri import config  # noqa: E402
from ri.prompts import math_prompt  # noqa: E402
from ri.seeds import seed_for  # noqa: E402
from ri.store import load_json, save_json  # noqa: E402

BAND = (1, 8)          # correct of 128
MAX_TRUNC = 0.10
P2_A = 2               # phase-2 stage-A count that qualifies a problem for P2
STAGE_N = {"A": 32, "B": 32, "C": 64}
OUT = config.POOLS / "heldout_screening"
NAME = "hard_heldout_large"


def phase2_paths():
    root = config.PHASE2 / "data"
    return root / "candidates" / "omni_candidates.jsonl", root / "screening" / "hard" / "hard_state.json"


def words(t: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", t.lower())


def grams(t: str, n: int = 8) -> set:
    w = words(t)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def load_sources():
    cpath, spath = phase2_paths()
    cands = {c["id"]: c for c in (json.loads(l) for l in open(cpath) if l.strip())}
    state = load_json(spath)["problems"]
    final = config.FINAL
    train = load_json(final / "hard_train.json")["items"]
    old_ho = load_json(final / "hard_heldout.json")["items"]
    m500 = load_json(final / "math500_check.json")["items"]
    return cands, state, train, old_ho, m500


def groups(cands, state, train):
    train_ids = {x["id"] for x in train}
    p1 = sorted(i for i in cands if i not in state and i not in train_ids)
    p2 = sorted(i for i, p in state.items() if tuple(p["rounds"]) == ("A",) and p["rounds"]["A"]["c"] == P2_A
                and i not in train_ids)
    return p1, p2


def stage_file(stage: str) -> Path:
    return OUT / f"stage{stage}_samples.jsonl.gz"


def read_stage(stage: str) -> dict:
    done = {}
    p = stage_file(stage)
    if p.exists():
        with gzip.open(p, "rt") as f:
            for line in f:
                r = json.loads(line)
                done[r["id"]] = r["attempts"]
    return done


def sample_stage(sampler, cands, ids, stage, chunk=150):
    done = read_stage(stage)
    todo = [i for i in ids if i not in done]
    print(f"== stage {stage}: {len(ids)} problems, {len(todo)} to sample, {STAGE_N[stage]} attempts each", flush=True)
    for s in range(0, len(todo), chunk):
        part = todo[s:s + chunk]
        items = [{"key": i, "prompt": math_prompt(cands[i]["problem"]),
                  "grader": {"type": "math", "gold": cands[i]["answer"]}, "n": STAGE_N[stage],
                  "seed": seed_for(i, f"hx-screen/{stage}")} for i in part]
        res = sampler.sample(items)
        with gzip.open(stage_file(stage), "at") as f:
            for i in part:
                atts = [{k: a[k] for k in ("text", "tokens", "truncated", "correct", "answer")} for a in res[i]]
                f.write(json.dumps({"id": i, "attempts": atts}) + "\n")
                done[i] = atts
        print(f"  [stage {stage}] {min(s + chunk, len(todo))}/{len(todo)} sampled", flush=True)
    return done


def counts(atts: list[dict]) -> tuple[int, int, int]:
    return len(atts), sum(a["correct"] for a in atts), sum(a["truncated"] for a in atts)


def phase2_attempts(p: dict) -> list[dict]:
    return [a for r in ("A", "B", "C") if r in p["rounds"] for a in p["rounds"][r]["attempts"]]


def plan(cands, state, train):
    """Which problems go to which stage, given the stages already sampled. Returns {stage: ids}."""
    p1, p2 = groups(cands, state, train)
    A = read_stage("A")
    B = read_stage("B")
    toB = [i for i in p1 if i in A and counts(A[i])[1] < 9] + p2
    def ab(i):
        a = counts(A[i])[1] if i in A else state[i]["rounds"]["A"]["c"]
        return a + (counts(B[i])[1] if i in B else 0)
    toC = [i for i in toB if i in B and 0 < ab(i) < 9]
    return {"A": p1, "B": toB, "C": toC}


def cmd_screen(a):
    from ri.sampler import VLLMSampler

    OUT.mkdir(parents=True, exist_ok=True)
    cands, state, train, _, _ = load_sources()
    sampler = VLLMSampler(gpu_memory_utilization=0.85, grade_workers=8, max_num_seqs=512)
    for stage in ("A", "B", "C"):
        ids = plan(cands, state, train)[stage]
        sample_stage(sampler, cands, ids, stage)
    sampler.close()
    (OUT / "screen.done").write_text("ok\n")


def cmd_select(a):
    cands, state, train, old_ho, m500 = load_sources()
    train_ids = {x["id"] for x in train}
    old_ids = {x["id"] for x in old_ho}
    block = [grams(x["problem"]) for x in train + m500]

    def near_dup(t):
        g = grams(t)
        return any(len(g & b) >= 0.5 * max(1, min(len(g), len(b))) for b in block)
    p1, p2 = groups(cands, state, train)
    A, B, C = read_stage("A"), read_stage("B"), read_stage("C")
    rows = {}
    # P0: screened in phase 2 with 128 attempts
    for i, p in state.items():
        n, c, t = counts(phase2_attempts(p))
        if n == 128 and i not in train_ids:
            rows[i] = {"group": "P0-old-heldout" if i in old_ids else "P0", "n": n, "c": c, "trunc": t,
                       "phase2_status": p["status"]}
    for i in p1 + p2:
        atts = (A.get(i, []) if i in p1 else [{"truncated": x["truncated"], "correct": x["correct"]}
                                             for x in state[i]["rounds"]["A"]["attempts"]])
        atts = atts + B.get(i, []) + C.get(i, [])
        n, c, t = counts(atts)
        rows[i] = {"group": "P1" if i in p1 else "P2", "n": n, "c": c, "trunc": t}
    items, stats = [], {}
    for i in sorted(rows):
        r = rows[i]
        ok_band = r["n"] == 128 and BAND[0] <= r["c"] <= BAND[1] and r["trunc"] <= MAX_TRUNC * r["n"]
        if r.get("phase2_status") == "length_limited":
            ok_band = False
        overlap = near_dup(cands[i]["problem"]) if i in cands else True
        key = (r["group"], "in" if ok_band and not overlap else ("overlap" if ok_band else "out"))
        stats[f"{key[0]}/{key[1]}"] = stats.get(f"{key[0]}/{key[1]}", 0) + 1
        if ok_band and not overlap:
            c = cands[i]
            items.append({"id": i, "split": "heldout_large", "source": c["source"], "source_index": c["source_index"],
                          "source_contest": c["source_contest"], "difficulty": c["difficulty"], "domain": c["domain"],
                          "problem": c["problem"], "answer": c["answer"], "solution": c.get("solution"),
                          "group": r["group"], "screen": {"n": r["n"], "correct": r["c"], "truncated": r["trunc"]}})
    assert not ({x["id"] for x in items} & train_ids)
    data = {"name": NAME, "created": "2026-11-24", "model": {"id": config.MODEL_ID, "revision": config.MODEL_REVISION},
            "selection_rule": (f"Omni-MATH phase-2 candidates; {BAND[0]}-{BAND[1]} correct of 128 base attempts, "
                               f"truncation <= {int(MAX_TRUNC * 100)}%; groups P0 (phase-2 screening), P1 (new "
                               "screening A/B/C), P2 (phase-2 stage A = 2 of 32, new B/C); no training problem; no "
                               "near-duplicate (>= half of the 8-word sequences) of a training or MATH-500 check problem"),
            "n_items": len(items), "items": items}
    path = config.POOLS / f"{NAME}.json"
    save_json(path, data)
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    man = {"file": path.name, "sha256": h, "n_items": len(items), "counts": stats,
           "by_group": {g: sum(x["group"] == g for x in items) for g in ("P0-old-heldout", "P0", "P1", "P2")},
           "by_correct": {str(k): sum(x["screen"]["correct"] == k for x in items) for k in range(1, 9)},
           "mean_screen_rate": sum(x["screen"]["correct"] for x in items) / (128 * max(1, len(items)))}
    save_json(config.POOLS / f"manifest_{NAME}.json", man)
    res = os.environ.get("MX_RESULTS")
    if res:
        Path(res, "pools").mkdir(parents=True, exist_ok=True)
        save_json(Path(res, "pools", f"manifest_{NAME}.json"), man)
        save_json(Path(res, "pools", f"{NAME}.json"), data)
    print(json.dumps(man, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["screen", "select", "plan"])
    a = ap.parse_args()
    if a.cmd == "plan":
        cands, state, train, _, _ = load_sources()
        print({k: len(v) for k, v in plan(cands, state, train).items()})
        return
    {"screen": cmd_screen, "select": cmd_select}[a.cmd](a)


if __name__ == "__main__":
    main()
