"""Build the study's puzzle pools and probes (PROJECT.md section 5). GPU (vLLM) except where noted.

Subcommands (each writes its output atomically; rerunning a finished one does nothing):
  easy-probes     sample the 64 easy training puzzles 16 times; probes_easy.json = 11, 11, 10 problems by
                  sorted ID (word_sorting, letter_jumble, spell_backward) with >= 2 correct, first 2 correct answers
  hardpz-stage1   generate hard-puzzle candidates (train and held-out seeds), 16 attempts each, keep 0-3 correct
  hardpz-stage2   48 more attempts for the stage-1 survivors
  hardpz-select   (CPU) keep 2-6 correct of 64; per split >= 16 per type, fill to 64 closest to 4/64;
                  hardpz_train.json, hardpz_heldout.json, probes_hardpz.json
  easy-heldout    64 held-out easy puzzles: main-study levels, new seeds, 5-11 correct of 16, quota 22/21/21

Outputs in /data/<study>/pools/ (screening details in pools/screening/), a manifest per pool with generator
settings, seeds, screening counts per problem and SHA-256, and copies of the small files in $MX_RESULTS.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ri import config  # noqa: E402
from ri.data import load_datasets, puzzle_spec  # noqa: E402
from ri.metrics import summarize  # noqa: E402
from ri.seeds import seed_for  # noqa: E402
from ri.store import load_json, save_json  # noqa: E402

TASKS = ("word_sorting", "letter_jumble", "spell_backward")
PROBE_QUOTA = {"word_sorting": 11, "letter_jumble": 11, "spell_backward": 10}
# Harder than the main study's v2 levels (scripts/build_unrelated.py of phase 2), starting from the phase-2 "v1"
# settings, which were too hard for the easy pool (drl-results/collect/unrelated_diag.json).
HARD_LEVELS = {
    "word_sorting": [dict(min_words=4, max_words=5), dict(min_words=5, max_words=6), dict(min_words=6, max_words=8)],
    "letter_jumble": [dict(min_words=1, max_words=2), dict(min_words=2, max_words=3), dict(min_words=3, max_words=4)],
    # reasoning-gym 0.1.25's word list has no word longer than 10 letters (11-14 raises IndexError)
    "spell_backward": [dict(min_word_len=7, max_word_len=9), dict(min_word_len=8, max_word_len=10),
                       dict(min_word_len=10, max_word_len=10)],
}
HARD_PER_LEVEL = 150
HARD_SEEDS = {"train": 5000, "heldout": 6000}      # generator seed = base + level
EASY_LEVELS = {   # phase 2, version 2 (the main study's pool)
    "word_sorting": [dict(min_words=3, max_words=4), dict(min_words=4, max_words=5)],
    "letter_jumble": [dict(min_words=1, max_words=2), dict(min_words=2, max_words=3)],
    "spell_backward": [dict(min_word_len=4, max_word_len=6), dict(min_word_len=5, max_word_len=7)],
}
EASY_PER_LEVEL = 80
EASY_SEED = 7000
EASY_QUOTA = {"word_sorting": 22, "letter_jumble": 21, "spell_backward": 21}

P = config.POOLS
S = P / "screening"


def out_copy(path: Path):
    res = os.environ.get("MX_RESULTS")
    if res and path.stat().st_size < 4 << 20:
        Path(res, "pools").mkdir(parents=True, exist_ok=True)
        Path(res, "pools", path.name).write_bytes(path.read_bytes())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(task, level, params, count, seed, tag):
    import reasoning_gym as rg

    ds = rg.create_dataset(task, size=count, seed=seed, **params)
    out = []
    for i in range(count):
        e = json.loads(json.dumps(ds[i], default=str))
        if re.search(r"gutenberg|ebook|copyright|license", e["answer"], re.I):
            continue   # licence boilerplate of the source text (phase 2)
        out.append({"id": f"{tag}-{task}-L{level}-s{seed}-{i:03d}", "task": task, "level": level, "config": params,
                    "question": e["question"], "answer": e["answer"], "entry": e, "gen_seed": seed})
    return out


def sample_chunked(sampler, cands, n, tag, progress: Path, chunk=300):
    """Sample n attempts per candidate; results appended per chunk to progress (resumable)."""
    done = {}
    if progress.exists():
        with gzip.open(progress, "rt") as f:
            for line in f:
                r = json.loads(line)
                done[r["id"]] = r["attempts"]
    todo = [c for c in cands if c["id"] not in done]
    for s in range(0, len(todo), chunk):
        part = todo[s:s + chunk]
        items = [{"key": c["id"], **puzzle_spec(c), "n": n, "seed": seed_for(c["id"], tag)} for c in part]
        res = sampler.sample(items)
        with gzip.open(progress, "at") as f:
            for c in part:
                atts = [{k: a[k] for k in ("text", "tokens", "truncated", "correct", "answer")} for a in res[c["id"]]]
                f.write(json.dumps({"id": c["id"], "attempts": atts}) + "\n")
                done[c["id"]] = atts
        print(f"  [{tag}] {min(s + chunk, len(todo))}/{len(todo)} sampled", flush=True)
    return done


def make_sampler(a):
    from ri.sampler import VLLMSampler

    return VLLMSampler(gpu_memory_utilization=a.gpu_mem, grade_workers=a.grade_workers, max_num_seqs=512)


def probes_from(items_by_id, attempts, quota):
    """quota problems per task by sorted ID with >= 2 correct; their first 2 correct answers."""
    out, short = [], {}
    for task, q in quota.items():
        ids = sorted(i for i, it in items_by_id.items() if it["task"] == task)
        got = 0
        for i in ids:
            corr = [a["text"] for a in attempts.get(i, []) if a["correct"]]
            if len(corr) >= 2 and got < q:
                it = items_by_id[i]
                out.append({"id": i, "task": task, "question": it["question"], "answers": corr[:2]})
                got += 1
        short[task] = got
    return out, short


def cmd_easy_probes(a):
    path = P / "probes_easy.json"
    if path.exists():
        print("probes_easy.json exists")
        return
    d, _ = load_datasets()
    items = {it["id"]: it for it in d["companion_unrelated"]["items"]}
    sampler = make_sampler(a)
    S.mkdir(parents=True, exist_ok=True)
    att = sample_chunked(sampler, list(items.values()), 16, "probe-easy", S / "easy_train_x16.jsonl.gz")
    probes, got = probes_from(items, att, PROBE_QUOTA)
    counts = {i: sum(x["correct"] for x in v) for i, v in att.items()}
    tok = [x["tokens"] for v in att.values() for x in v if x["correct"]]
    save_json(path, {"name": "probes_easy", "rule": "11/11/10 problems (word_sorting, letter_jumble, spell_backward) "
                     "by sorted ID with >= 2 correct of 16 base attempts (seed_for(id, 'probe-easy')); first 2 correct answers",
                     "per_task": got, "counts_of_16": counts, "mean_tokens_correct": sum(tok) / max(1, len(tok)),
                     "items": probes})
    man = load_json(P / "manifest_easy.json") or {}
    man["probes_easy"] = {"sha256": sha(path), "n_items": len(probes)}
    save_json(P / "manifest_easy.json", man)
    out_copy(path)
    out_copy(P / "manifest_easy.json")
    print(f"probes_easy: {got}; mean success {sum(counts.values()) / (16 * len(counts)):.3f}")


def cmd_stage1(a):
    path = S / "hardpz_stage1.json"
    if path.exists():
        print("stage 1 done")
        return
    S.mkdir(parents=True, exist_ok=True)
    d, _ = load_datasets()
    seen_q = {it["question"] for it in d["companion_unrelated"]["items"]}
    cands = []
    for split, base in HARD_SEEDS.items():
        for task, levels in HARD_LEVELS.items():
            for lv, params in enumerate(levels, start=1):
                for c in generate(task, lv, params, HARD_PER_LEVEL, base + lv, f"hp{split[0]}"):
                    if c["question"] in seen_q:
                        continue
                    seen_q.add(c["question"])
                    c["split"] = split
                    cands.append(c)
    sampler = make_sampler(a)
    att = sample_chunked(sampler, cands, 16, "hardpz-screen1", S / "hardpz_stage1_samples.jsonl.gz")
    for c in cands:
        c["c16"] = sum(x["correct"] for x in att[c["id"]])
        c["tok16"] = sum(x["tokens"] for x in att[c["id"]]) / 16
        c["trunc16"] = sum(x["truncated"] for x in att[c["id"]])
    hist = defaultdict(Counter)
    for c in cands:
        hist[f"{c['split']} {c['task']} L{c['level']}"][c["c16"]] += 1
    save_json(path, {"levels": HARD_LEVELS, "per_level": HARD_PER_LEVEL, "seeds": HARD_SEEDS, "candidates": cands,
                     "hist_c16": {k: dict(sorted(v.items())) for k, v in hist.items()}})
    for k, v in sorted(hist.items()):
        print(k, dict(sorted(v.items())))


def cmd_stage2(a):
    path = S / "hardpz_stage2.json"
    if path.exists():
        print("stage 2 done")
        return
    st1 = load_json(S / "hardpz_stage1.json")
    surv = [c for c in st1["candidates"] if c["c16"] <= 3]
    print(f"stage 2: {len(surv)} of {len(st1['candidates'])} candidates have 0-3 correct of 16")
    sampler = make_sampler(a)
    att = sample_chunked(sampler, surv, 48, "hardpz-screen2", S / "hardpz_stage2_samples.jsonl.gz")
    for c in surv:
        c["c48"] = sum(x["correct"] for x in att[c["id"]])
        c["c64"] = c["c16"] + c["c48"]
        c["tok64"] = (c["tok16"] * 16 + sum(x["tokens"] for x in att[c["id"]])) / 64
        c["trunc64"] = c["trunc16"] + sum(x["truncated"] for x in att[c["id"]])
    save_json(path, {"survivors": surv})


def _attempts(path):
    out = {}
    if path.exists():
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                out[r["id"]] = r["attempts"]
    return out


def pick64(inband):
    """>= 16 per type (closest to 4/64 first, ties by ID); fill to 64 with the rest closest to 4/64."""
    key = lambda c: (abs(c["c64"] - 4), c["id"])
    by = defaultdict(list)
    for c in sorted(inband, key=key):
        by[c["task"]].append(c)
    picked = []
    for t in TASKS:
        picked += by[t][:16]
    rest = sorted([c for t in TASKS for c in by[t][16:]], key=key)
    picked += rest[:64 - len(picked)]
    return picked


def item_out(c):
    return {"id": c["id"], "task": c["task"], "level": c["level"], "config": c["config"], "question": c["question"],
            "answer": c["answer"], "entry": c["entry"], "gen_seed": c["gen_seed"],
            "screening": {"c16": c["c16"], "c48": c["c48"], "c64": c["c64"], "mean_tokens": round(c["tok64"], 1),
                          "truncated": c["trunc64"]}}


def cmd_select(a):
    if (P / "hardpz_train.json").exists():
        print("hard pools exist")
        return
    surv = load_json(S / "hardpz_stage2.json")["survivors"]
    att = _attempts(S / "hardpz_stage1_samples.jsonl.gz")
    for k, v in _attempts(S / "hardpz_stage2_samples.jsonl.gz").items():
        att[k] = att.get(k, []) + v
    report = {}
    for split in ("train", "heldout"):
        inband = [c for c in surv if c["split"] == split and 2 <= c["c64"] <= 6]
        picked = pick64(inband)
        cnt = Counter(c["task"] for c in picked)
        report[split] = {"in_band": len(inband), "in_band_per_type": dict(Counter(c["task"] for c in inband)),
                         "picked": len(picked), "picked_per_type": dict(cnt),
                         "c64_hist": dict(sorted(Counter(c["c64"] for c in picked).items()))}
        name = f"hardpz_{split}"
        path = P / f"{name}.json"
        items = sorted((item_out(c) for c in picked), key=lambda x: x["id"])
        save_json(path, {"name": name, "rule": "reasoning-gym 0.1.25 word_sorting/letter_jumble/spell_backward at "
                         "HARD_LEVELS; stage 1: 16 base attempts (seed_for(id,'hardpz-screen1')), keep 0-3 correct; stage 2: "
                         "48 more (seed_for(id,'hardpz-screen2')), keep 2-6 of 64; >= 16 per type, fill to 64 closest to 4/64",
                         "levels": HARD_LEVELS, "seeds": {split: HARD_SEEDS[split]}, "report": report[split], "items": items})
        print(name, report[split])
    tr = load_json(P / "hardpz_train.json")["items"]
    ho = load_json(P / "hardpz_heldout.json")["items"]
    assert not ({x["question"] for x in tr} & {x["question"] for x in ho}), "train and held-out share a question"
    probes, got = probes_from({x["id"]: x for x in tr}, att, PROBE_QUOTA)
    save_json(P / "probes_hardpz.json", {"name": "probes_hardpz", "rule": "11/11/10 training-pool problems by sorted ID "
                                         "(lowest IDs first); first 2 correct answers of the 64 screening attempts",
                                         "per_task": got, "items": probes})
    corr_tok = [x["tokens"] for i in (y["id"] for y in tr) for x in att.get(i, []) if x["correct"]]
    man = {"pools": {}, "correct_answer_tokens": {"mean": sum(corr_tok) / max(1, len(corr_tok)),
                                                  "max": max(corr_tok) if corr_tok else None}}
    for n in ("hardpz_train", "hardpz_heldout", "probes_hardpz"):
        man["pools"][n] = {"sha256": sha(P / f"{n}.json"), "n_items": len(load_json(P / f"{n}.json")["items"])}
    save_json(P / "manifest_hardpz.json", man)
    for n in ("hardpz_train", "hardpz_heldout", "probes_hardpz", "manifest_hardpz"):
        out_copy(P / f"{n}.json")
    # hand-reading sample: 12 correct and 12 wrong answers per type from the training pool
    rd = {}
    for t in TASKS:
        ids = [x["id"] for x in tr if x["task"] == t]
        cor = [(i, x) for i in ids for x in att.get(i, []) if x["correct"]][:12]
        wrg = [(i, x) for i in ids for x in att.get(i, []) if not x["correct"]][:12]
        gold = {x["id"]: x["answer"] for x in tr}
        rd[t] = [{"id": i, "gold": gold[i], "correct": x["correct"], "extracted": x["answer"], "tokens": x["tokens"],
                  "tail": x["text"][-400:]} for i, x in cor + wrg]
    save_json(P / "screening" / "hardpz_reading_sample.json", rd)
    out_copy(P / "screening" / "hardpz_reading_sample.json")


def cmd_easy_heldout(a):
    path = P / "easy_heldout.json"
    if path.exists():
        print("easy_heldout exists")
        return
    d, _ = load_datasets()
    seen_q = {it["question"] for it in d["companion_unrelated"]["items"]}
    for f in ("hardpz_train.json", "hardpz_heldout.json"):
        if (P / f).exists():
            seen_q |= {x["question"] for x in load_json(P / f)["items"]}
    cands = []
    for task, levels in EASY_LEVELS.items():
        for lv, params in enumerate(levels, start=1):
            for c in generate(task, lv, params, EASY_PER_LEVEL, EASY_SEED + lv, "eh"):
                if c["question"] not in seen_q:
                    seen_q.add(c["question"])
                    cands.append(c)
    S.mkdir(parents=True, exist_ok=True)
    sampler = make_sampler(a)
    att = sample_chunked(sampler, cands, 16, "easy-heldout-screen", S / "easy_heldout_samples.jsonl.gz")
    lo, hi = config.COMPANION_BAND
    picked = []
    for task, q in EASY_QUOTA.items():
        mine = sorted((c for c in cands if c["task"] == task), key=lambda c: c["id"])
        for c in mine:
            c["c16"] = sum(x["correct"] for x in att[c["id"]])
        inb = sorted((c for c in mine if lo <= c["c16"] <= hi), key=lambda c: (abs(c["c16"] - 8), c["id"]))
        picked += inb[:q]
        print(task, "in band", len(inb), "picked", min(q, len(inb)))
    items = [{"id": c["id"], "task": c["task"], "level": c["level"], "config": c["config"], "question": c["question"],
              "answer": c["answer"], "entry": c["entry"], "gen_seed": c["gen_seed"],
              "screening": {"c16": c["c16"], **summarize([{k: x[k] for k in ("tokens", "truncated", "correct")}
                                                         for x in att[c["id"]]])["efficiency"]}}
             for c in sorted(picked, key=lambda c: c["id"])]
    save_json(path, {"name": "easy_heldout", "rule": "main-study levels (phase-2 v2), generator seeds 7001/7002, "
                     "5-11 correct of 16 base attempts (seed_for(id,'easy-heldout-screen')), closest to 8/16 first, "
                     "quota 22/21/21, no question shared with companion_unrelated or the hard pools",
                     "levels": EASY_LEVELS, "per_task": dict(Counter(x["task"] for x in items)), "items": items})
    man = load_json(P / "manifest_easy.json") or {}
    man["easy_heldout"] = {"sha256": sha(path), "n_items": len(items)}
    save_json(P / "manifest_easy.json", man)
    out_copy(path)
    out_copy(P / "manifest_easy.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["easy-probes", "hardpz-stage1", "hardpz-stage2", "hardpz-select", "easy-heldout"])
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--grade-workers", type=int, default=6)
    a = ap.parse_args()
    {"easy-probes": cmd_easy_probes, "hardpz-stage1": cmd_stage1, "hardpz-stage2": cmd_stage2,
     "hardpz-select": cmd_select, "easy-heldout": cmd_easy_heldout}[a.cmd](a)


if __name__ == "__main__":
    main()
