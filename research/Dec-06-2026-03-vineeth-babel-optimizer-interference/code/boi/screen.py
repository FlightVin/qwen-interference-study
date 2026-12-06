"""Screening, baseline and fixed-draw sampling of candidate items (GPU, vLLM).

Modes
  screen    64 draws per item in chunks of 16; an item stops early only once it has >= 6 successes
            (a censored rejection). Draw d always uses seed vllm_seed(phase, 'screen', item, d).
  baseline  128 fresh draws per item (purpose 'baseline'); no early stop.
  pilot     fixed number of draws per item (purpose given by --purpose); used for decoding-cap and level pilots.

Results: one JSON line per finished item in <out>/<shard>.jsonl (k, n, censored, per-draw records) and full
texts in <out>/texts/<shard>.jsonl.gz. A restart skips finished items; an unfinished batch reruns with the same
seeds, so a retry after an infrastructure error repeats identical draw IDs.

python -m boi.screen --phase A --task math --roles train,heldout --mode screen --shard 0 --nshards 8 --out DIR
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from boi.common import PHASES, PROJ_DATA, phase_record, save_json, vllm_seed

STOP_AT = 6           # the sixth success ends screening of an item
SCREEN_DRAWS = 64
CHUNK = 16


def _grade(job):
    from boi.grading import grade
    return grade(*job)


def load_items(task: str, roles: list[str], ids_file: str | None, levels: str | None, cand_file: str | None = None):
    f = PROJ_DATA / "candidates" / f"{cand_file or task}.jsonl"
    items = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    items = [it for it in items if it["role"] in roles]
    if ids_file:
        keep = set(json.loads(Path(ids_file).read_text()))
        items = [it for it in items if it["id"] in keep]
    if levels:   # e.g. "word_sorting:1,2;letter_jumble:2" -- puzzle levels chosen on dev items
        allow = {}
        for part in levels.split(";"):
            t, ls = part.split(":")
            allow[t] = {int(x) for x in ls.split(",")}
        items = [it for it in items if it.get("level") == "hist" or
                 (it["task"] in allow and int(it["level"]) in allow[it["task"]])]
    return sorted(items, key=lambda it: it["id"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--task", required=True, choices=["math", "puzzle"])
    ap.add_argument("--roles", required=True)
    ap.add_argument("--mode", required=True, choices=["screen", "baseline", "pilot"])
    ap.add_argument("--draws", type=int, default=None)
    ap.add_argument("--purpose", default=None)
    ap.add_argument("--ids", default=None, help="JSON list of item ids to restrict to")
    ap.add_argument("--levels", default=None)
    ap.add_argument("--selected", action="store_true", help="restrict to the phase's selected train+held-out items")
    ap.add_argument("--cand-file", default=None, help="candidate file stem, e.g. math_ext1 (default: the task)")
    ap.add_argument("--wave", default=None, help="'1' or '2': seeded half / complement of the candidates")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-items", type=int, default=400)
    ap.add_argument("--max-tokens", type=int, default=None, help="pilot only: override the phase cap")
    ap.add_argument("--grade-workers", type=int, default=8)
    ap.add_argument("--keep-texts", type=int, default=1)
    a = ap.parse_args()

    phase = PHASES[a.phase]
    if a.max_tokens:
        assert a.mode == "pilot", "only pilots may change the cap"
        from dataclasses import replace
        phase = replace(phase, decoding=replace(phase.decoding, max_tokens=a.max_tokens,
                                                max_model_len=a.max_tokens + 2048))
    purpose = {"screen": "screen", "baseline": "baseline"}.get(a.mode, a.purpose)
    assert purpose, "--purpose required for pilot"
    draws = {"screen": SCREEN_DRAWS, "baseline": 128}.get(a.mode, a.draws)
    assert draws, "--draws required for pilot"

    if a.selected:     # baseline draws: the frozen selected items of this phase, from every candidate file
        sel = PROJ_DATA / f"phase{a.phase}" / "selected"
        items = [it for sp in ("train", "heldout") for it in json.loads((sel / f"{a.task}_{sp}.json").read_text())["items"]]
        items = sorted(items, key=lambda it: it["id"])
    else:
        items = load_items(a.task, a.roles.split(","), a.ids, a.levels, a.cand_file)
    if a.wave:   # deterministic halves of the candidate list (screen more only when a bin is short)
        from boi.common import stream_seed
        half = lambda iid: stream_seed("screen-wave", a.task, iid) % 2 == 0
        items = [it for it in items if half(it["id"]) == (a.wave == "1")]
    items = [it for i, it in enumerate(items) if i % a.nshards == a.shard]
    out = Path(a.out)
    (out / "texts").mkdir(parents=True, exist_ok=True)
    res_f = out / f"shard{a.shard:03d}.jsonl"
    done = set()
    if res_f.exists():
        for l in res_f.read_text().splitlines():
            try:
                done.add(json.loads(l)["id"])
            except Exception:   # a torn last line from a kill: drop it, the item reruns
                pass
        good = [l for l in res_f.read_text().splitlines() if l.strip() and _ok(l)]
        res_f.write_text("".join(x + "\n" for x in good))
    todo = [it for it in items if it["id"] not in done]
    print(f"[screen] phase={a.phase} task={a.task} mode={a.mode} shard={a.shard}/{a.nshards} items={len(items)} "
          f"done={len(done)} todo={len(todo)}", flush=True)
    if not todo:
        return

    from boi.engine import Engine
    eng = Engine(phase)
    cfg = eng.effective_config()
    cfg.update({"mode": a.mode, "purpose": purpose, "draws": draws, "stop_at": STOP_AT if a.mode == "screen" else None,
                "chunk": CHUNK, "phase_record": phase_record(phase)})
    save_json(out / f"config_shard{a.shard:03d}.json", cfg)
    print("[screen] effective config:", json.dumps(cfg["sampling_params"]), "| gen defaults:",
          cfg["model_generation_defaults_applied"], flush=True)
    assert cfg["thinking_off_has_empty_think"], "chat template: thinking-off prompt lacks the empty think block"
    if not phase.thinking:
        assert eng.chat_text("x").rstrip().endswith("</think>"), "thinking-off prompt must end with the empty think block"
    else:
        assert "</think>" not in eng.chat_text("x"), "thinking-on prompt must not contain </think>"

    pool = ProcessPoolExecutor(max_workers=a.grade_workers, mp_context=__import__("multiprocessing").get_context("spawn"))
    pids = {it["id"]: eng.chat_ids(it["prompt"]) for it in todo}
    t0 = time.time()
    ntok = 0
    for b0 in range(0, len(todo), a.batch_items):
        batch = todo[b0:b0 + a.batch_items]
        recs = {it["id"]: [] for it in batch}
        texts = {it["id"]: [] for it in batch}
        active = list(batch)
        for c0 in range(0, draws, CHUNK if a.mode == "screen" else draws):
            c1 = min(draws, c0 + (CHUNK if a.mode == "screen" else draws))
            reqs, keys = [], []
            for it in active:
                for d in range(c0, c1):
                    reqs.append((pids[it["id"]], vllm_seed(a.phase, purpose, it["id"], d)))
                    keys.append((it, d))
            outs = None
            for attempt in range(3):          # infrastructure retry with the same draw IDs
                try:
                    outs = eng.generate(reqs)
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"[screen] generate failed (attempt {attempt}): {e!r}", flush=True)
                    time.sleep(10)
            if outs is None:
                sys.exit("generation failed three times")
            jobs = [(it["grader"], o.text, o.finish_reason == "length", phase.thinking) for (it, d), o in zip(keys, outs)]
            grades = list(pool.map(_grade, jobs, chunksize=16))
            for (it, d), o, (ok, ans, status) in zip(keys, outs, grades):
                r_tok, f_tok = eng.lengths(list(o.token_ids))
                ntok += len(o.token_ids)
                recs[it["id"]].append({"d": d, "c": int(ok), "s": status, "t": len(o.token_ids), "rt": r_tok,
                                       "ft": f_tok, "fr": o.finish_reason, "a": (ans or "")[:120]})
                texts[it["id"]].append({"d": d, "text": o.text})
            if a.mode == "screen":
                active = [it for it in active if sum(r["c"] for r in recs[it["id"]]) < STOP_AT]
                if not active:
                    break
        with open(res_f, "a") as f:
            for it in batch:
                rs = sorted(recs[it["id"]], key=lambda r: r["d"])
                k = sum(r["c"] for r in rs)
                f.write(json.dumps({"id": it["id"], "task": it["task"], "family": it.get("family"), "role": it["role"],
                                    "phase": a.phase, "mode": a.mode, "purpose": purpose, "n": len(rs), "k": k,
                                    "censored": a.mode == "screen" and k >= STOP_AT and len(rs) < draws,
                                    "draws": rs}) + "\n")
        if a.keep_texts:
            with gzip.open(out / "texts" / f"shard{a.shard:03d}.jsonl.gz", "at") as g:
                for it in batch:
                    g.write(json.dumps({"id": it["id"], "texts": sorted(texts[it["id"]], key=lambda x: x["d"])}) + "\n")
        el = time.time() - t0
        print(f"[screen] {b0 + len(batch)}/{len(todo)} items  {ntok / max(el, 1):.0f} tok/s  {el / 60:.1f} min", flush=True)
    pool.shutdown()
    (out / f"shard{a.shard:03d}.done").write_text(json.dumps({"items": len(items), "seconds": time.time() - t0,
                                                              "tokens": ntok}))


def _ok(line):
    try:
        json.loads(line)
        return True
    except Exception:
        return False


if __name__ == "__main__":
    main()
