"""One GRPO training run of the matrix (mandate sections 4, 6, 7, 8).

python -m boi.run --phase A --rule adam --lr 2e-6 --cond HR --seed 0 --run-id A-adam-HR-s0 [--rounds 128]
cond: H (math alone), HR (math + puzzles, shared state and clipping), HRsep (math + puzzles, separate optimizer
states and independent clipping; owner amendment 1). HRsep samples exactly as HR (same schedule, seeds, engine calls).

Per round r: freeze the behavior policy; sample 16 answers for each of 8 math problems (and 8 puzzles in HR);
grade; trainer no-grad pass gives behavior log-probabilities of every answer in a group with signal; four
sequential steps (step j: problems 2j-1, 2j of each task); refresh vLLM weights. Held-out evaluation after the
updates of rounds 16, 32, 48, 64; the common panel after step 256. Checkpoints are atomic; a resumed run
truncates its logs to the checkpoint round, so an interrupted round is replayed without double counting.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import shutil
import signal
import sys
import time
from pathlib import Path

from boi import schedule as S
from boi.common import PHASES, PROJ_DATA, load_json, module_hash, phase_record, save_json

EVAL_ROUNDS = tuple(range(16, 129, 16))   # every 16 rounds through 128 (owner amendment 2)
PANEL_ROUNDS = (64, 128)                  # common panel at step 256 (mandate) and at the final step 512
EVAL_DRAWS = 16
PREEMPT = {"flag": False}


def _on_usr1(signum, frame):
    PREEMPT["flag"] = True


def jl_append(path: Path, rec: dict):
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")


def jl_truncate(path: Path, max_round: int):
    if not path.exists():
        return
    keep = []
    for l in path.read_text().splitlines():
        try:
            r = json.loads(l)
        except Exception:
            continue
        if r.get("round", 0) <= max_round:
            keep.append(l)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(x + "\n" for x in keep))
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------
# vLLM weight refresh (in-process engine)
# ------------------------------------------------------------------------------------------------

def vllm_model(llm):
    ex = llm.llm_engine.model_executor
    w = getattr(ex, "driver_worker", None)
    w = getattr(w, "worker", w)
    return w.model_runner.model


def _vllm_expected(named: list) -> dict:
    """Map trainer (HF) tensors to the vLLM parameter names they load into. vLLM fuses q/k/v into qkv_proj and
    gate/up into gate_up_proj (concatenated on dim 0 in that order); other names lose the 'model.' prefix or not."""
    import torch
    parts, out = {}, {}
    for n, t in named:
        for a, b, i in ((".q_proj.", ".qkv_proj.", 0), (".k_proj.", ".qkv_proj.", 1), (".v_proj.", ".qkv_proj.", 2),
                        (".gate_proj.", ".gate_up_proj.", 0), (".up_proj.", ".gate_up_proj.", 1)):
            if a in n:
                parts.setdefault(n.replace(a, b), {})[i] = t
                break
        else:
            out[n] = t
    for n, d in parts.items():
        out[n] = torch.cat([d[i] for i in sorted(d)], 0)
    return out


def full_sync_check(m, named: list) -> dict:
    """Compare EVERY vLLM parameter that a trainer tensor loads into, bit for bit (bf16). Returns counts and the
    names of mismatches and of trainer tensors that found no vLLM parameter (a tied lm_head is expected there)."""
    import torch
    vp = dict(m.named_parameters())
    exp = _vllm_expected(named)
    res = {"vllm_params": len(vp), "compared": 0, "equal": 0, "mismatch": [], "unmapped": []}
    for n, t in exp.items():
        for k in (n, n.replace("model.", "", 1), "model." + n):
            if k in vp and vp[k].shape == t.shape:
                res["compared"] += 1
                if torch.equal(vp[k].to(t.device), t):
                    res["equal"] += 1
                else:
                    res["mismatch"].append(n)
                break
        else:
            res["unmapped"].append(n)
    return res


def refresh_vllm(eng, trainer, check: bool = True, full: bool = False) -> dict:
    import torch
    eng.llm.wake_up(tags=["weights"])
    named = [(n, p.detach().to(torch.bfloat16)) for n, p in trainer.model.named_parameters()]
    try:
        m = vllm_model(eng.llm)
        m.load_weights(iter(named))
    except AttributeError:
        eng.llm.apply_model(lambda m: m.load_weights(iter(named)))
        m = None
    torch.cuda.synchronize()
    info = {}
    if full and m is not None:    # every tensor, once per job start (Phase B code freeze)
        info["full"] = full_sync_check(m, named)
    if check and m is not None:   # exactness of the sync on two tensors
        vp = dict(m.named_parameters())
        for n, t in named[:1] + named[-1:]:
            for k in (n, n.replace("model.", "", 1)):
                if k in vp and vp[k].shape == t.shape:
                    info[n] = bool(torch.equal(vp[k].to(t.device), t))
                    break
    eng.llm.wake_up(tags=["kv_cache"])
    eng.llm.reset_prefix_cache()
    return info


# ------------------------------------------------------------------------------------------------
# sampling and grading
# ------------------------------------------------------------------------------------------------

def sample_groups(eng, pool, items: list[dict], seeds_of, thinking: bool, want_logprobs: bool) -> list[dict]:
    """items: [{id, prompt, grader, task}] -> groups [{id, task, answers:[...]}] (16 answers each)."""
    from vllm import SamplingParams  # noqa: F401
    reqs, keys = [], []
    for it in items:
        pid = eng.chat_ids(it["prompt"])
        for d in range(S.GROUP):
            reqs.append((pid, seeds_of(it, d)))
            keys.append((it, d, pid))
    if want_logprobs:
        outs = eng.llm.generate([{"prompt_token_ids": p} for p, _ in reqs],
                                [eng.params(seed=s, logprobs=0) for _, s in reqs], use_tqdm=False)
        outs = [o.outputs[0] for o in outs]
    else:
        outs = eng.generate(reqs)
    jobs = [(it["grader"], o.text, o.finish_reason == "length", thinking) for (it, d, _), o in zip(keys, outs)]
    from boi.screen import _grade
    grades = list(pool.map(_grade, jobs, chunksize=8))
    groups = {}
    for (it, d, pid), o, (ok, ans, status) in zip(keys, outs, grades):
        rt, ft = eng.lengths(list(o.token_ids))
        a = {"d": d, "prompt_token_ids": pid, "token_ids": list(o.token_ids), "correct": bool(ok), "status": status,
             "tokens": len(o.token_ids), "rt": rt, "ft": ft, "truncated": o.finish_reason == "length",
             "answer": (ans or "")[:120]}
        if want_logprobs and o.logprobs is not None:
            a["vllm_lp"] = [next(iter(x.values())).logprob if x else None for x in o.logprobs]
        groups.setdefault(it["id"], {"id": it["id"], "task": it["task"], "answers": []})["answers"].append(a)
    return [groups[it["id"]] for it in items]


def evaluate(eng, pool, phase, sets: dict, thinking: bool) -> dict:
    """sets: {name: [items]} -> {name: {per_item: {id: k}, draws, pass1, ...}} with EVAL_DRAWS draws per item."""
    out = {}
    for name, items in sets.items():
        reqs, keys = [], []
        for it in items:
            pid = eng.chat_ids(it["prompt"])
            for d in range(EVAL_DRAWS):
                reqs.append((pid, S.eval_seed(phase, name, it["id"], d)))
                keys.append((it, d))
        outs = eng.generate(reqs)
        from boi.screen import _grade
        grades = list(pool.map(_grade, [(it["grader"], o.text, o.finish_reason == "length", thinking)
                                        for (it, d), o in zip(keys, outs)], chunksize=8))
        per, toks, trunc, stat = {}, 0, 0, {}
        for (it, d), o, (ok, ans, s) in zip(keys, outs, grades):
            per.setdefault(it["id"], 0)
            per[it["id"]] += int(ok)
            toks += len(o.token_ids)
            trunc += int(o.finish_reason == "length")
            stat[s] = stat.get(s, 0) + 1
        n = len(keys)
        out[name] = {"per_item": per, "draws": EVAL_DRAWS, "n_items": len(items), "pass1": sum(per.values()) / n,
                     "mean_tokens": toks / n, "truncation": trunc / n, "status": stat}
    return out


# ------------------------------------------------------------------------------------------------
# checkpoints
# ------------------------------------------------------------------------------------------------

def save_ckpt(run_dir: Path, trainer, rnd: int, extra: dict):
    import torch
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.synchronize()          # pinned host state is written by non-blocking copies
    tmp = run_dir / f"ckpt.tmp{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    from concurrent.futures import ThreadPoolExecutor
    parts = {"weights.pt": {n: p.detach().cpu() for n, p in trainer.named},
             "opt.pt": trainer.opt.state_dict(), "diag.pt": trainer.diag.state_dict()}
    if trainer.separate:
        parts.update({"optR.pt": trainer.optR.state_dict(), "cf.pt": trainer.cf.state_dict()})
    with ThreadPoolExecutor(len(parts)) as ex:          # three files written concurrently (NFS bandwidth per stream)
        list(ex.map(lambda kv: torch.save(kv[1], tmp / kv[0]), parts.items()))
    del parts
    meta = {"round": rnd, "t": trainer.t, "ema": {k: (dict(v) if isinstance(v, dict) else v) for k, v in trainer.ema.items()},
            "torch_rng": torch.get_rng_state().tolist(), "cuda_rng": [x.tolist() for x in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
            **extra}
    save_json(tmp / "meta.json", meta)
    os.sync() if hasattr(os, "sync") else None
    final = run_dir / "ckpt"
    old = run_dir / "ckpt.old"
    shutil.rmtree(old, ignore_errors=True)
    if final.exists():
        os.replace(final, old)
    os.replace(tmp, final)
    shutil.rmtree(old, ignore_errors=True)
    return time.time() - t0


def try_save_ckpt(run_dir: Path, trainer, rnd: int, extra: dict):
    """save_ckpt that survives a failed write (nas5 NFS 'basic_ios::clear: iostream error', 10 Dec 2026).
    A failed write is treated like a guard 'skip': the partial ckpt.tmp* is removed, the last committed checkpoint is
    kept (restored from ckpt.old if the failure hit between the two renames), and training continues. Training state is
    only read by a save, so the trajectory is unchanged. Returns (seconds, None) or (None, error string)."""
    try:
        return save_ckpt(run_dir, trainer, rnd, extra), None
    except (OSError, RuntimeError) as e:
        shutil.rmtree(run_dir / f"ckpt.tmp{os.getpid()}", ignore_errors=True)
        final, old = run_dir / "ckpt", run_dir / "ckpt.old"
        if not final.exists() and (old / "meta.json").exists():
            os.replace(old, final)
        return None, f"{type(e).__name__}: {e}"


CKPT_DEFAULT_GB, CKPT_RESERVE_GB = 70.0, 40.0


def ckpt_plan(free_gb: float, existing_gb: float, default_gb: float = CKPT_DEFAULT_GB,
              reserve_gb: float = CKPT_RESERVE_GB) -> str:
    """Storage guard for the rolling checkpoint (shared 500 GB volume, up to 8 concurrent runs).
    'write': room for a second copy beside the old one (normal atomic replace);
    'skip': no room (log it, keep the existing committed checkpoint, and try again at the next checkpoint round).
    The old copy is never deleted before the new one is committed: a 'replace' plan that did so lost a run's only
    checkpoint in the 8 Dec Babel NFS incident (adam-HRsep-s1, r48)."""
    need = existing_gb if existing_gb > 0 else default_gb
    if free_gb >= need + reserve_gb:
        return "write"
    return "skip"


def store_gb(trainer) -> float:
    """Bytes a checkpoint will hold: fp32 weights + every optimizer/diagnostic store (+5%)."""
    b = sum(p.numel() * p.element_size() for p in trainer.params)
    b += sum(st.nbytes() for st in (trainer.opt, trainer.diag, trainer.optR, trainer.cf))
    return 1.05 * b / 1e9


def dir_gb(d: Path) -> float:
    return sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e9 if d.exists() else 0.0


def load_ckpt(run_dir: Path, trainer) -> dict | None:
    import torch
    from collections import defaultdict
    d = run_dir / "ckpt"
    if not (d / "meta.json").exists():
        return None
    meta = load_json(d / "meta.json")
    w = torch.load(d / "weights.pt", map_location="cpu")
    with torch.no_grad():
        for n, p in trainer.named:
            p.copy_(w[n].to(p.device))
    trainer.opt.load_state_dict(torch.load(d / "opt.pt", map_location="cpu"))
    trainer.diag.load_state_dict(torch.load(d / "diag.pt", map_location="cpu"))
    if trainer.separate:
        trainer.optR.load_state_dict(torch.load(d / "optR.pt", map_location="cpu"))
        trainer.cf.load_state_dict(torch.load(d / "cf.pt", map_location="cpu"))
    trainer.t = meta["t"]
    e = meta["ema"]
    trainer.ema = {"H": e["H"], "R": e["R"], "X": e["X"], "Hl": defaultdict(float, e["Hl"]), "Rl": defaultdict(float, e["Rl"])}
    return meta


# ------------------------------------------------------------------------------------------------
# main
# ------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--rule", required=True, choices=["sgd", "adam", "soap", "muon"])
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--cond", required=True, choices=["H", "HR", "HRsep"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--rounds", type=int, default=S.ROUNDS)
    ap.add_argument("--split-dir", default=None, help="dir with math_train.json etc. (default: phase selected/)")
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--ckpt-every", type=int, default=4)
    ap.add_argument("--resident", type=int, default=0)
    ap.add_argument("--gpu-util", type=float, default=0.62)
    ap.add_argument("--eval", type=int, default=1)
    ap.add_argument("--opt-json", default="{}", help="extra OptConfig fields as JSON")
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop after this many optimizer steps")
    ap.add_argument("--eval-rounds", default=",".join(map(str, EVAL_ROUNDS)))
    # local-first checkpoints (owner A5, 13 Dec 2026; boi.ckptstore). Defaults reproduce Phase A exactly.
    ap.add_argument("--local-root", default="", help="node-local checkpoint root, e.g. /scratch/$USER/boi")
    ap.add_argument("--nfs-copy", default="direct", choices=["direct", "every", "handover"])
    ap.add_argument("--stop-margin-min", type=float, default=0.0, help="planned stop before the job end (0 = off)")
    ap.add_argument("--stop-eval-default-min", type=float, default=360.0, help="eval time assumed before one is seen")
    ap.add_argument("--nfs-gbps", type=float, default=0.1, help="assumed NFS copy rate for the planned stop (GB/s)")
    ap.add_argument("--allow-fresh-restart", type=int, default=0,
                    help="start from round 0 although the run has logged rounds or a checkpoint lineage (owner decision)")
    a = ap.parse_args()

    signal.signal(signal.SIGUSR1, _on_usr1)
    import torch
    from transformers import AutoModelForCausalLM
    from boi import optim as O
    from boi.engine import Engine
    from boi.trainer import Trainer, advantages, drift_stats

    phase = PHASES[a.phase]
    pdir = PROJ_DATA / f"phase{a.phase}"
    split = Path(a.split_dir) if a.split_dir else pdir / "selected"
    run_dir = Path(a.runs_dir or pdir / "runs") / a.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    mixed = a.cond in ("HR", "HRsep")
    separate = a.cond == "HRsep"

    def items(name):
        return load_json(split / f"{name}.json")["items"]
    math_tr = items("math_train")
    pz_tr = items("puzzle_train")
    sched = S.build(a.phase, a.seed, [x["id"] for x in math_tr], [x["id"] for x in pz_tr])
    by_id = {x["id"]: x for x in math_tr + pz_tr}
    save_json(run_dir / "schedule.json", sched)
    heldout = {"math_heldout": items("math_heldout"), "puzzle_heldout": items("puzzle_heldout")}
    panel = {"math_panel": items("math_panel"), "puzzle_panel": items("puzzle_panel")} if (split / "math_panel.json").exists() else {}

    cfg = O.OptConfig(rule=a.rule, lr=a.lr, **json.loads(a.opt_json))
    record = {"run_id": a.run_id, "phase": phase_record(phase), "rule": a.rule, "opt": cfg.record(), "cond": a.cond,
              "seed": a.seed, "rounds": a.rounds, "git_sha": os.environ.get("AE_SHA"), "boi_hash": module_hash(),
              "slurm_job": os.environ.get("SLURM_JOB_ID"), "host": os.uname().nodename,
              "split_dir": str(split), "split_sha": {f.name: __import__("boi.common", fromlist=["x"]).sha256_file(f)
                                                     for f in sorted(split.glob("*.json"))},
              "loss": ("per answer token-mean PPO-clip(0.2) surrogate; per task sum/32; L_H and L_R; each task clipped "
                       "on its own (g/max(1,||g||)); separate optimizer states; theta -= u_H + u_R") if separate else
                      "per answer token-mean PPO-clip(0.2) surrogate; per task sum/32; L=L_H+L_R; clip global L2 1.0",
              "adv": "(r-mean)/(std_pop+1e-6) within 16", "behavior": "round-start trainer no-grad log-probs"}

    # vLLM first (it reserves its memory share), then the trainer
    eng = Engine(phase, gpu_memory_utilization=a.gpu_util, enable_sleep_mode=True, max_num_seqs=256)
    record["effective_decoding"] = eng.effective_config()
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    pool = ProcessPoolExecutor(max_workers=8, mp_context=mp.get_context("spawn"))
    eng.llm.sleep(level=1)
    model = AutoModelForCausalLM.from_pretrained(phase.model, revision=eng.revision, dtype=torch.float32)
    trainer = Trainer(model, cfg, mixed=mixed, device="cuda", resident=bool(a.resident), separate=separate)
    record["trainer_audit"] = trainer.audit()
    from boi import ckptstore as CS
    if a.nfs_copy != "direct" and not a.local_root:
        raise SystemExit("--nfs-copy every/handover needs --local-root")
    local_base = Path(a.local_root) / a.run_id if a.local_root else None
    save_base = local_base if local_base is not None else run_dir
    res_dir = run_dir.parent / "_nfs_reservations"
    import uuid as _uuid
    record["startup_cleanup"] = {}
    for nm, b in (("local", local_base), ("nfs", run_dir)):
        if b is not None:
            record["startup_cleanup"][nm] = {"partials_removed": CS.clean_partials(b),
                                             "ckpt_old_restored": CS.recover_old(b, separate)}
    CS.release_nfs(res_dir, a.run_id)           # a claim left by this run's previous (killed) process
    chain = CS.lineage_chain(run_dir)
    res_base, res_round, record["resume_source"] = CS.choose_resume(local_base, run_dir, separate, chain)
    logged = 0
    if (run_dir / "rounds.jsonl").exists():
        for l in (run_dir / "rounds.jsonl").read_text().splitlines():
            try:
                logged = max(logged, int(json.loads(l).get("round", 0)))
            except Exception:
                pass
    saved = CS.lineage_saved_round(run_dir, chain)
    if res_base is None and (saved > 0 or logged > 0) and not a.allow_fresh_restart:
        print(f"[run] ABORT: no usable checkpoint on this node ({os.uname().nodename}) or NFS, but the run has "
              f"{logged} logged rounds and a saved checkpoint at round {saved} on its lineage "
              f"(see ckpt_lineage.jsonl, ckpt_nodes.jsonl). "
              f"Not restarting from round 0 without an owner decision (--allow-fresh-restart 1).", flush=True)
        sys.exit(75)
    meta = load_ckpt(res_base, trainer) if res_base is not None else None
    if meta is not None:
        cur_uuid = meta.get("uuid")
        if cur_uuid is None:                     # checkpoint written before lineage existed: anchor it
            cur_uuid = "legacy-" + _uuid.uuid4().hex
        CS.lineage_append(run_dir, {"uuid": cur_uuid, "parent": meta.get("parent"), "round": meta["round"],
                                    "event": "resume", "source": record["resume_source"].get("chosen"),
                                    "host": os.uname().nodename, "slurm_job": os.environ.get("SLURM_JOB_ID"),
                                    "time": time.time()})
    else:
        cur_uuid = "fresh-" + _uuid.uuid4().hex   # a fresh start orphans every older checkpoint of this run
        CS.lineage_append(run_dir, {"uuid": cur_uuid, "parent": None, "round": 0, "event": "fresh",
                                    "host": os.uname().nodename, "slurm_job": os.environ.get("SLURM_JOB_ID"),
                                    "time": time.time()})
    if local_base is not None and res_base is not local_base and (local_base / "ckpt").exists():
        shutil.rmtree(local_base / "ckpt", ignore_errors=True)   # older or off-lineage local copy: never used again
        record["resume_source"]["local_removed"] = True
    if local_base is not None:
        local_base.mkdir(parents=True, exist_ok=True)
        jl_append(run_dir / "ckpt_nodes.jsonl", {"host": os.uname().nodename, "path": str(local_base),
                                                 "slurm_job": os.environ.get("SLURM_JOB_ID"), "time": time.time()})
    copier = {"thread": None, "err": None}

    def join_copier():
        th = copier["thread"]
        if th is not None:
            th.join()
            copier["thread"] = None

    def nfs_copy(rnd: int, why: str, background: bool) -> bool:
        """Copy the local checkpoint of round rnd to NFS under the shared reservation guard."""
        join_copier()
        copier["err"] = None
        need = CS.dir_gb(local_base / "ckpt")
        free = shutil.disk_usage(run_dir).free / 1e9
        ok, others = CS.reserve_nfs(res_dir, a.run_id, need, free, CS.dir_gb(run_dir / "ckpt"), CKPT_RESERVE_GB)
        jl_append(run_dir / "ckpt_log.jsonl", {"round": rnd, "plan": f"nfs_{why}" if ok else f"nfs_{why}_skip",
                                               "need_gb": need, "free_gb": free, "reserved_others_gb": others,
                                               "time": time.time()})
        if not ok:
            print(f"[run] NFS copy r{rnd} ({why}) SKIPPED: free {free:.0f} GB, reserved by others {others:.0f} GB", flush=True)
            return False

        def work():
            try:
                secs = CS.copy_ckpt(local_base, run_dir, separate)
                jl_append(run_dir / "ckpt_log.jsonl", {"round": rnd, "plan": f"nfs_{why}_done", "seconds": secs,
                                                       "time": time.time()})
                print(f"[run] NFS copy r{rnd} ({why}) {secs:.0f}s", flush=True)
            except Exception as e:
                copier["err"] = f"{type(e).__name__}: {e}"
                jl_append(run_dir / "ckpt_log.jsonl", {"round": rnd, "plan": f"nfs_{why}_failed",
                                                       "error": copier["err"][:500], "time": time.time()})
                print(f"[run] NFS copy r{rnd} ({why}) FAILED: {copier['err']}", flush=True)
            finally:
                CS.release_nfs(res_dir, a.run_id)
        if background:
            import threading
            copier["thread"] = threading.Thread(target=work, daemon=False)
            copier["thread"].start()
        else:
            work()
        return copier["err"] is None
    start = meta["round"] if meta else 0
    for f in ("rounds.jsonl", "groups.jsonl", "steps.jsonl", "evals.jsonl"):
        jl_truncate(run_dir / f, start)
    record["resumed_from_round"] = start
    job_end = CS.job_end_epoch(os.environ.get("SLURM_JOB_ID")) if a.stop_margin_min > 0 else None
    record["job_end_epoch"] = job_end
    if a.stop_margin_min > 0 and job_end is None:
        print("[run] WARNING: job end time unknown; planned stops are off for this job", flush=True)
    max_round_s, max_eval_s = 0.0, 0.0           # seeded from this run's earlier jobs (logs truncated to `start`)
    for fn, key in (("rounds.jsonl", "round"), ("evals.jsonl", "eval")):
        if (run_dir / fn).exists():
            for l in (run_dir / fn).read_text().splitlines():
                try:
                    v = float(json.loads(l).get("seconds", 0.0))
                except Exception:
                    continue
                if key == "round":
                    max_round_s = max(max_round_s, v)
                else:
                    max_eval_s = max(max_eval_s, v)
    eval_set = {int(x) for x in a.eval_rounds.split(",") if x}

    def copy_with_retry(rnd: int, why: str, copy_s: float) -> bool:
        """Synchronous NFS copy at a planned stop; while space is reserved by others, wait and retry if time allows."""
        while not nfs_copy(rnd, why, background=False):
            if copier["err"] is not None or job_end is None or job_end - time.time() < copy_s + 900:
                return False
            time.sleep(300)
        return True
    print(f"[run] {a.run_id} start round {start + 1}; audit {record['trainer_audit']}", flush=True)
    sync = refresh_vllm(eng, trainer, full=True)
    full = sync.pop("full", None)
    print(f"[run] vLLM weight sync exact: {sync}", flush=True)
    if full is not None:
        print(f"[run] vLLM full sync check: compared {full['compared']} of {full['vllm_params']} vLLM tensors, "
              f"equal {full['equal']}, mismatch {full['mismatch'][:5]}, unmapped {full['unmapped'][:5]}", flush=True)
        record["vllm_full_sync"] = full
        if full["mismatch"] or full["compared"] == 0:
            print("[run] ABORT: vLLM weights differ from the trainer after sync", flush=True)
            sys.exit(75)
    # fp32 drift probe (DECISIONS 2026-12-07): fixed sequences, log-probs at round boundaries, no autocast, no TF32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    probe = build_probe(a.phase, eng.tok, phase.thinking, math_tr, pz_tr)
    record["probe"] = {t: {"ids": v["ids"], "tokens": sum(len(c) for _, c in v["seqs"])} for t, v in probe.items()}
    save_json(run_dir / f"run_start_{int(time.time())}.json", record)
    p0_file = run_dir / "probe0.pt"
    probe_prev = {t: trainer.probe_logps(v["seqs"]) for t, v in probe.items()}
    if start == 0 or not p0_file.exists():
        torch.save(probe_prev, p0_file)
    probe0 = torch.load(p0_file)

    if start == 0 and a.eval and not (run_dir / "evals.jsonl").exists():
        pass   # the round-0 baseline is shared per phase (boi.phase_eval); not repeated per run

    steps_done = 0
    for r in range(start + 1, a.rounds + 1):
        t_round = time.time()
        tm = {}
        # ---------------- rollouts (behavior policy = current weights)
        t0 = time.time()
        m_ids = S.round_items(sched["math"], r)
        p_ids = S.round_items(sched["puzzle"], r) if mixed else []
        seeds_of = lambda it, d: S.train_seed(a.phase, a.seed, it["task"] if it["task"] == "math" else "puzzle", it["id"], r, d)
        # math and puzzles in SEPARATE engine calls: vLLM is not batch-invariant, so a shared batch would make the
        # math samples of H+R differ from H even at identical weights and seeds
        groups = sample_groups(eng, pool, [by_id[i] for i in m_ids], seeds_of, phase.thinking, want_logprobs=True)
        if p_ids:
            groups += sample_groups(eng, pool, [by_id[i] for i in p_ids], seeds_of, phase.thinking, want_logprobs=True)
        tm["rollout"] = time.time() - t0
        eng.llm.sleep(level=1)
        torch.cuda.empty_cache()
        gm = [g for g in groups if g["task"] == "math"]
        gp = [g for g in groups if g["task"] != "math"]
        # ---------------- rewards, advantages, behavior log-probabilities
        t0 = time.time()
        for g in groups:
            rw = [float(x["correct"]) for x in g["answers"]]
            g["k"] = int(sum(rw))
            g["adv"] = advantages(rw)
            g["signal"] = 0 < g["k"] < S.GROUP
            g["beh"] = [None] * S.GROUP
            g["ent"] = [None] * S.GROUP
            if g["signal"]:
                lps, ents = trainer.behavior_logps(g["answers"])
                g["beh"], g["ent"] = lps, ents
                for x, lp in zip(g["answers"], lps):   # sampler/trainer mismatch on the sampled tokens
                    if lp is not None and x.get("vllm_lp"):
                        v = torch.tensor([y if y is not None else float("nan") for y in x["vllm_lp"]])
                        dlt = (lp - v)
                        x["mm_mean"] = float(torch.nanmean(dlt))
                        x["mm_absmax"] = float(torch.nan_to_num(dlt.abs(), nan=0).max())
        tm["behavior"] = time.time() - t0
        # ---------------- group records
        for j, g in enumerate(groups):
            pos = (gm.index(g) if g["task"] == "math" else gp.index(g))
            jl_append(run_dir / "groups.jsonl", {
                "round": r, "step": pos // 2 + 1, "task": g["task"], "item": g["id"], "k": g["k"],
                "rewards": [int(x["correct"]) for x in g["answers"]], "tokens": [x["tokens"] for x in g["answers"]],
                "rt": [x["rt"] for x in g["answers"]], "status": [x["status"] for x in g["answers"]],
                "ent": g["ent"], "mm_mean": [x.get("mm_mean") for x in g["answers"]],
                "mm_absmax": [x.get("mm_absmax") for x in g["answers"]], "policy_version": trainer.t})
        # ---------------- four sequential steps
        t0 = time.time()
        step_recs = []
        for j in range(1, S.STEPS_PER_ROUND + 1):
            ts = time.time()
            mh = gm[2 * (j - 1):2 * j]
            replay = (j == ((r - 1) % S.STEPS_PER_ROUND) + 1)
            sH, canH = trainer.task_gradient([g["answers"] for g in mh], [g["adv"] for g in mh], [g["beh"] for g in mh])
            sR = canR = None
            if mixed:
                trainer.stash_gH()
                ph = gp[2 * (j - 1):2 * j]
                sR, canR = trainer.task_gradient([g["answers"] for g in ph], [g["adv"] for g in ph], [g["beh"] for g in ph])
            b32 = surrogate_loss(trainer, mh, fp32=True) if (replay and sH["nonzero"]) else None
            D = trainer.apply(replay=replay)
            fin = None
            if replay and sH["nonzero"]:
                fin = finite_change(trainer, mh, sH, before_fp32=b32)
            rec = {"round": r, "step": j, "t": trainer.t, "replay": replay, "math": sH, "math_cancel": canH,
                   "puzzle": sR, "puzzle_cancel": canR, "finite": fin, "seconds": time.time() - ts, **D}
            jl_append(run_dir / "steps.jsonl", rec)
            step_recs.append(rec)
            steps_done += 1
        tm["train"] = time.time() - t0
        # ---------------- fp32 drift of the probe over this round's four steps, and since round 0
        t0 = time.time()
        probe_cur = {t: trainer.probe_logps(v["seqs"]) for t, v in probe.items()}
        drift = {t: {"round": drift_stats(probe_prev[t], probe_cur[t]), "cum": drift_stats(probe0[t], probe_cur[t])}
                 for t in probe}
        probe_prev = probe_cur
        tm["probe"] = time.time() - t0
        # ---------------- refresh the sampler
        t0 = time.time()
        sync = refresh_vllm(eng, trainer, check=(r % 8 == 1))
        tm["sync"] = time.time() - t0
        # ---------------- round record (success over the 128 math answers sampled before this round's updates)
        def summ(gs):
            ans = [x for g in gs for x in g["answers"]]
            if not ans:
                return None
            st = {}
            for x in ans:
                st[x["status"]] = st.get(x["status"], 0) + 1
            return {"success": sum(x["correct"] for x in ans) / len(ans), "n": len(ans),
                    "all_wrong": sum(g["k"] == 0 for g in gs), "all_right": sum(g["k"] == S.GROUP for g in gs),
                    "mixed": sum(g["signal"] for g in gs), "mean_tokens": sum(x["tokens"] for x in ans) / len(ans),
                    "truncation": sum(x["truncated"] for x in ans) / len(ans), "status": st,
                    "k": [g["k"] for g in gs], "items": [g["id"] for g in gs]}
        rr = {"round": r, "math": summ(gm), "puzzle": summ(gp), "drift_fp32": drift, "timing": tm, "seconds": time.time() - t_round,
              "t": trainer.t, "sync_check": sync, "gen_tokens": sum(x["tokens"] for g in groups for x in g["answers"]),
              "gpu_mem_max_gb": torch.cuda.max_memory_allocated() / 2**30}
        if trainer.separate or r == start + 1:   # added memory (amendment 1, section 7): store sizes after the steps
            rr["store_gb"] = {k: getattr(trainer, k).nbytes() / 1e9 for k in ("opt", "optR", "cf", "diag", "gstore")}
        # ---------------- held-out evaluation after this round's updates
        if a.eval and r in {int(x) for x in a.eval_rounds.split(",") if x}:
            t0 = time.time()
            ev = evaluate(eng, pool, a.phase, heldout, phase.thinking)
            if r in PANEL_ROUNDS and panel:
                ev.update(evaluate(eng, pool, a.phase, panel, phase.thinking))
            jl_append(run_dir / "evals.jsonl", {"round": r, "t": trainer.t, "sets": ev, "seconds": time.time() - t0})
            tm["eval"] = time.time() - t0
        from boi import optim as _optim
        if _optim.EIGH_FALLBACKS:                 # SOAP fp64 eigh fallback used (never in Phase A): record it
            rr["eigh_fp64_fallbacks"] = list(_optim.EIGH_FALLBACKS)
            print(f"[run] SOAP eigh fp64 fallback: {_optim.EIGH_FALLBACKS}", flush=True)
            _optim.EIGH_FALLBACKS.clear()
        jl_append(run_dir / "rounds.jsonl", rr)
        max_round_s = max(max_round_s, time.time() - t_round - tm.get("eval", 0.0))
        max_eval_s = max(max_eval_s, tm.get("eval", 0.0))
        print(f"[run] r{r:02d} math={rr['math']['success']:.3f} "
              + (f"pz={rr['puzzle']['success']:.3f} " if mixed else "")
              + " ".join(f"{k}={v:.0f}s" for k, v in tm.items()), flush=True)
        torch.cuda.reset_peak_memory_stats()
        # ---------------- planned stop before the job end (A5): checkpoint now, hand over, requeue
        planned_stop = False
        if job_end is not None and r < a.rounds:
            if r % 10 == 0:
                job_end = CS.job_end_epoch(os.environ.get("SLURM_JOB_ID")) or job_end
            nxt_eval = (max_eval_s or a.stop_eval_default_min * 60) if (r + 1) in eval_set else 0.0
            copy_s = (CS.dir_gb(save_base / "ckpt") or store_gb(trainer)) / max(a.nfs_gbps, 1e-3)
            planned_stop = CS.stop_needed(time.time(), job_end, max_round_s, nxt_eval, copy_s, a.stop_margin_min * 60)
            if planned_stop:
                print(f"[run] planned stop after r{r}: job ends in {(job_end - time.time()) / 60:.0f} min", flush=True)
        # ---------------- checkpoint
        if r % a.ckpt_every == 0 or PREEMPT["flag"] or planned_stop:
            if r < a.rounds:   # no checkpoint at the final round (Phase B runs --rounds 80, A5)
                join_copier()   # the next local save replaces the files a background NFS copy may still read
                eng.llm.sleep(level=1)
                torch.cuda.empty_cache()
                ex_gb, free_gb = dir_gb(save_base / "ckpt"), shutil.disk_usage(save_base).free / 1e9
                est_gb = store_gb(trainer)   # first write: sized from the live state (every optimizer, not only HRsep)
                plan = ckpt_plan(free_gb, ex_gb, default_gb=est_gb)
                jl_append(run_dir / "ckpt_log.jsonl", {"round": r, "plan": plan, "free_gb": free_gb, "existing_gb": ex_gb,
                                                       "preempt": PREEMPT["flag"], "planned_stop": planned_stop,
                                                       "where": "local" if local_base is not None else "nfs",
                                                       "host": os.uname().nodename, "time": time.time()})
                if plan != "skip":
                    new_uuid = _uuid.uuid4().hex
                    secs, err = try_save_ckpt(save_base, trainer, r, {"run_id": a.run_id, "host": os.uname().nodename,
                                                                      "uuid": new_uuid, "parent": cur_uuid})
                    if err is None:
                        CS.lineage_append(run_dir, {"uuid": new_uuid, "parent": cur_uuid, "round": r, "event": "save",
                                                    "where": "local" if local_base is not None else "nfs",
                                                    "host": os.uname().nodename, "time": time.time()})
                        cur_uuid = new_uuid
                        print(f"[run] checkpoint r{r} {secs:.0f}s ({plan}, {'local' if local_base is not None else 'nfs'}, "
                              f"free {free_gb:.0f} GB)", flush=True)
                        if a.nfs_copy == "every" and not PREEMPT["flag"]:
                            if planned_stop:
                                copy_with_retry(r, "every", copy_s)
                            else:
                                nfs_copy(r, "every", background=True)
                        elif a.nfs_copy == "handover":
                            if planned_stop:   # no room yet: wait for other runs' copies while the job has time
                                copy_with_retry(r, "handover", copy_s)
                            elif not PREEMPT["flag"]:   # newer local checkpoint: the older NFS handover copy goes
                                nr = CS.ckpt_round(run_dir, separate)
                                if nr is not None and nr < r:
                                    shutil.rmtree(run_dir / "ckpt", ignore_errors=True)
                                    jl_append(run_dir / "ckpt_log.jsonl", {"round": r, "plan": "nfs_handover_deleted",
                                                                           "nfs_round": nr, "time": time.time()})
                    else:
                        jl_append(run_dir / "ckpt_log.jsonl", {"round": r, "plan": "failed", "error": err[:500],
                                                               "time": time.time()})
                        print(f"[run] checkpoint r{r} FAILED, continuing on the last committed checkpoint: {err}", flush=True)
                else:
                    print(f"[run] checkpoint r{r} SKIPPED: free {free_gb:.0f} GB", flush=True)
                refresh_vllm(eng, trainer, check=False)
            if PREEMPT["flag"] or planned_stop:
                join_copier()
                if planned_stop and a.nfs_copy == "handover" and CS.ckpt_round(run_dir, separate) != r:
                    # the newest checkpoint exists only on this node: a requeue to another node could not resume.
                    # Stop without requeue; the orchestrator resubmits on this node or decides otherwise.
                    print(f"[run] planned stop: handover copy of r{r} NOT on NFS; checkpoint only on "
                          f"{os.uname().nodename}:{local_base}. Exiting WITHOUT requeue.", flush=True)
                    sys.exit(75)
                print("[run] " + ("preemption warning" if PREEMPT["flag"] else "planned stop") + ": exiting for requeue",
                      flush=True)
                sys.exit(143)
        if a.max_steps and steps_done >= a.max_steps:
            break
    if not a.max_steps:
        # owner amendment 2: no final model weights or optimizer states are kept; the rolling checkpoint is removed
        join_copier()
        save_json(run_dir / "DONE.json", {"round": a.rounds, "t": trainer.t, "time": time.time()})
        shutil.rmtree(run_dir / "ckpt", ignore_errors=True)
        if local_base is not None:
            shutil.rmtree(local_base, ignore_errors=True)
        CS.release_nfs(res_dir, a.run_id)
    pool.shutdown()


PROBE_N, PROBE_CUT = 16, 1024


def build_probe(phase_name, tok, thinking, math_tr, pz_tr) -> dict:
    """Fixed drift probe, identical for every run of a phase: 16 math + 16 puzzle TRAINING items chosen by a seeded
    hash, each with the first of its 128 baseline answers (original model), completion cut to 1024 tokens."""
    from boi.common import stream_seed
    out = {}
    for task, its in (("math", math_tr), ("puzzle", pz_tr)):
        pick = sorted(its, key=lambda x: stream_seed(phase_name, "probe", task, x["id"]))[:PROBE_N]
        want = {x["id"]: x for x in pick}
        texts = {}
        for gz in sorted((PROJ_DATA / f"phase{phase_name}" / "baseline" / task / "texts").glob("*.jsonl.gz")):
            for l in gzip.open(gz, "rt"):
                if not any(f'"{i}"' in l[:200] for i in want):
                    continue
                r = json.loads(l)
                if r["id"] in want:
                    texts[r["id"]] = min(r["texts"], key=lambda t: t["d"])["text"]
        assert len(texts) == len(want), f"probe: missing baseline texts for {set(want) - set(texts)}"
        seqs = []
        for iid in sorted(want):
            p = tok(tok.apply_chat_template([{"role": "user", "content": want[iid]["prompt"]}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=thinking),
                    add_special_tokens=False)["input_ids"]
            c = tok(texts[iid], add_special_tokens=False)["input_ids"][:PROBE_CUT]
            seqs.append((p, c))
        out[task] = {"ids": sorted(want), "seqs": seqs}
    return out


def surrogate_loss(trainer, mh, fp32: bool) -> float:
    """L_H on this step's math answers at the current weights (same reference log-probs as training)."""
    import torch
    from boi.trainer import CLIP_EPS, LOSS_DIVISOR
    tot = 0.0
    with torch.no_grad():
        for g in mh:
            for x, A, b in zip(g["answers"], g["adv"], g["beh"]):
                if abs(A) < 1e-12 or not x["token_ids"]:
                    continue
                lp = trainer.token_logps(x["prompt_token_ids"], x["token_ids"], grad=False, fp32=fp32)
                ratio = torch.exp(lp - b.to(lp.device))
                surr = torch.minimum(ratio * A, torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * A)
                tot += float(-surr.mean() / LOSS_DIVISOR)
    return tot


def finite_change(trainer, mh, sH, before_fp32=None) -> dict:
    """Actual change of L_H on this step's math answers after the update vs the first-order prediction -g_H.u.
    bf16 (training forward; floor-limited) and fp32 (measurement forward; both sides fp32)."""
    after = surrogate_loss(trainer, mh, fp32=False)
    out = {"L_before": sH["loss"], "L_after": after, "dL": after - sH["loss"]}
    if before_fp32 is not None:
        a32 = surrogate_loss(trainer, mh, fp32=True)
        out.update({"L_before_fp32": before_fp32, "L_after_fp32": a32, "dL_fp32": a32 - before_fp32})
    return out


if __name__ == "__main__":
    main()
