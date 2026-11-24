"""GRPO training run of study s01 for one arm and seed (PROJECT.md sections 4, 6, 8, 9).

Each round: sample 16 attempts for the round's hard problems and puzzles, grade them, then the optimizer steps
(step k trains hard group k and puzzle group k; step 1 on-policy, later steps against the sampling policy).
Arm `ualt`: 8 steps of one group each (h1, c1, h2, c2, ...). After the steps: likelihood probes, weight
distance, the round record (rounds.jsonl), a checkpoint every --ckpt-every rounds and at the last round, the
16-bit weights at the last round of a 48-round run, then the evaluations of the arm's plan.

Outputs: /data/<study>/runs/<run>/ (rounds.jsonl, run.json, eval_r*.json, checkpoint, weights, samples/,
steps/) and copies of the small files in $MX_RESULTS.

Usage: python src/scripts/train.py --arm u --seed 2 [--fake] [--canary] [--rounds N] [--stop-after N]
       [--eval-plan "3:hard_heldout,math500,easy_train"] [--lr-mult-file F] [--no-wandb]
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ri import arms, config, data, schedule  # noqa: E402
from ri.evaluation import evaluate  # noqa: E402
from ri.seeds import seed_for  # noqa: E402
from ri.store import load_json, save_json  # noqa: E402
from ri.wb import WB, flatten  # noqa: E402

N_ATTEMPTS = 16


def group_record(key, gid, kind, atts, ent):
    c = sum(a["correct"] for a in atts)
    tc = [a["tokens"] for a in atts if a["correct"]]
    tw = [a["tokens"] for a in atts if not a["correct"]]
    e = [ent[(key, i)] for i in range(len(atts)) if (key, i) in ent]
    return {"key": key, "id": gid, "kind": kind, "n": len(atts), "correct": c, "signal": 0 < c < len(atts),
            "one_correct": c == 1, "tokens": sum(a["tokens"] for a in atts),
            "tok_mean": sum(a["tokens"] for a in atts) / len(atts),
            "tok_correct": sum(tc) / len(tc) if tc else None, "tok_wrong": sum(tw) / len(tw) if tw else None,
            "truncated": sum(a["truncated"] for a in atts), "unboxed": sum(a.get("answer") is None for a in atts),
            "entropy": sum(e) / len(e) if e else None}


def task_summary(gs):
    if not gs:
        return None
    n = sum(g["n"] for g in gs)
    return {"success": sum(g["correct"] for g in gs) / n, "correct": sum(g["correct"] for g in gs), "attempts": n,
            "mixed_groups": sum(g["signal"] for g in gs), "one_correct_groups": sum(g["one_correct"] for g in gs),
            "tok_mean": sum(g["tokens"] for g in gs) / n, "truncated": sum(g["truncated"] for g in gs),
            "unboxed": sum(g["unboxed"] for g in gs)}


def sync_check(sampler, trainer, base_q, label):
    """Exact check that vLLM holds the trainer's weights (phase 2): layer-0 q_proj (bf16) equals the q rows of
    vLLM's fused qkv_proj."""
    import torch

    vp = dict(sampler._model().named_parameters())
    name = "model.layers.0.self_attn.qkv_proj.weight"
    if name not in vp:
        print(f"== sync check ({label}): {name} not found in vLLM; names like {list(vp)[:3]}", flush=True)
        return False
    tq = dict(trainer.model.named_parameters())["model.layers.0.self_attn.q_proj.weight"].detach().to(torch.bfloat16).cpu()
    vq = vp[name][: tq.shape[0]].detach().cpu()
    equal = torch.equal(vq, tq)
    changed = int((tq != base_q).sum())
    print(f"== sync check ({label}): vLLM == trainer bf16: {equal}; elements changed since base: {changed} of {tq.numel()}", flush=True)
    return equal


def mean_of(d):
    return sum(d.values()) / len(d) if d else None


def parse_plan(s: str) -> dict:
    plan = {}
    for part in s.split(";"):
        if part.strip():
            r, names = part.split(":")
            plan[int(r)] = [x for x in names.split(",") if x]
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(arms.ARMS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run", default=None)
    ap.add_argument("--rounds", type=int, default=None, help="override the arm's number of rounds")
    ap.add_argument("--stop-after", type=int, default=None, help="exit after this round (resume tests)")
    ap.add_argument("--ckpt-every", type=int, default=8)
    ap.add_argument("--dir-every", type=int, default=8)
    ap.add_argument("--eval-plan", default=None, help='override, e.g. "3:hard_heldout,math500,easy_train"')
    ap.add_argument("--eval-limit", type=int, default=None, help="items per evaluation set (tests only)")
    ap.add_argument("--lr-mult-file", default=None)
    ap.add_argument("--canary", action="store_true", help="weight-sync and log-prob checks every round")
    ap.add_argument("--hardpz-probes-from-easy", action="store_true", help="canary: easy probes stand in")
    ap.add_argument("--fake", action="store_true", help="CPU test: tiny random model, fake sampler")
    # study 02 (follow-up): resume from round 64, bf16 weights at chosen rounds, rescue start
    ap.add_argument("--save-weights-at", default="", help="comma-separated rounds at which to save bf16 weights")
    ap.add_argument("--resume-check", action="store_true",
                    help="at a resume: check schedule (against the recorded rounds) and probe likelihoods "
                         "(against the last record); write resume_check.json; exit if a check fails")
    ap.add_argument("--init-from", default=None,
                    help="rescue: start from this shared-state checkpoint when the run has none; both Adam states "
                         "of a separate-state arm start as copies of the shared state")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--gpu-mem", type=float, default=0.35)
    ap.add_argument("--grade-workers", type=int, default=6)
    a = ap.parse_args()

    A = arms.arm(a.arm)
    rounds = a.rounds or A["rounds"]
    run = a.run or f"s01-{a.arm}-s{a.seed}" + ("-fake" if a.fake else "")
    run_dir = config.RUNS / run
    for sub in ("samples", "steps"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    out_dir = Path(os.environ.get("MX_RESULTS") or (run_dir / "export"))
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = parse_plan(a.eval_plan) if a.eval_plan is not None else arms.eval_plan(dict(A, rounds=rounds))
    ckpt = run_dir / "ckpt.pt"
    save_at = {int(x) for x in a.save_weights_at.split(",") if x.strip()}
    rounds_path = run_dir / "rounds.jsonl"
    meta_path = run_dir / "run.json"

    def evals_done(r):
        return r not in plan or (run_dir / f"eval_r{r:03d}.json").exists()

    done = [json.loads(l)["round"] for l in rounds_path.read_text().splitlines() if l] if rounds_path.exists() else []
    if done and max(done) >= rounds and evals_done(rounds):
        print(f"== {run} is already complete ({max(done)} rounds); nothing to do", flush=True)
        return
    if done and not ckpt.exists() and not a.init_from:
        if (run_dir / "ckpt_log.jsonl").exists():
            # a checkpoint was written and is now missing: never silently start over
            sys.exit(f"!! {run} has {len(done)} recorded rounds and a lost checkpoint; refusing to restart from round 1")
        # interrupted before its first checkpoint: nothing durable exists, so the run restarts from round 1; the
        # partial record is kept aside (IMPLEMENTATION-LOG 2026-11-23)
        aside = run_dir / f"rounds.before-first-ckpt.attempt{os.environ.get('MX_ATTEMPT', 'x')}.jsonl"
        rounds_path.rename(aside)
        print(f"== {run}: interrupted before its first checkpoint after {len(done)} rounds; restarting from round 1 "
              f"(partial record kept as {aside.name})", flush=True)
        done = []
    t_start = time.time()

    # ---- data -------------------------------------------------------------------------------------------
    d, hashes = data.load_datasets(a.fake)
    pools, pool_hashes = data.load_pools(a.fake, d)
    spec = data.item_specs(d, pools)
    train_ids = [it["id"] for it in d["hard_train"]["items"]]
    pool_items = {"easy": d["companion_unrelated"]["items"],
                  "hardpz": pools["hardpz_train"]["items"] if pools["hardpz_train"] else None}
    if A["pool"] and pool_items[A["pool"]] is None:
        sys.exit(f"!! arm {a.arm} trains pool {A['pool']}, which does not exist yet")
    sched = schedule.build(A["hard"], A["pool"], a.seed, rounds, train_ids,
                           [it["id"] for it in pool_items[A["pool"]]] if A["pool"] else None)
    lr_mult = [1.0] * rounds
    if A["lr_mult"]:
        if not a.lr_mult_file:
            sys.exit("!! this arm needs --lr-mult-file")
        lr_mult = [float(x) for x in load_json(Path(a.lr_mult_file))["mu"]]
        assert len(lr_mult) >= rounds, "lr multiplier file too short"

    # ---- sampler and trainer (sampler first: vLLM sizes its memory from what is free) ---------------------
    import torch

    if a.fake:
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

        from ri.sampler import FakeSampler

        torch.manual_seed(0)
        tok = AutoTokenizer.from_pretrained(config.MODEL_ID, revision=config.MODEL_REVISION)
        cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True)
        model = Qwen3ForCausalLM(cfg)
        sampler = FakeSampler(tok, len(tok))
    else:
        from ri.sampler import VLLMSampler

        sampler = VLLMSampler(gpu_memory_utilization=a.gpu_mem, grade_workers=max(1, a.grade_workers))
        tok, model = sampler.tok, None
    from ri.grpo import Trainer

    trainer = Trainer(model=model, lr=A["lr"], betas=(0.9, A["beta2"]), eps=1e-8, max_norm=A["max_norm"],
                      separate=A["separate"], has_comp=bool(A["pool"]))
    base_w = trainer.snapshot_weights_cpu()      # theta_0 (fp32, CPU)

    sols = {"hard_train": data.hard_solutions(d["hard_train"]["items"], sampler.chat_ids, tok, 2),
            "hard_heldout": data.hard_solutions(d["hard_heldout"]["items"], sampler.chat_ids, tok, 2),
            "easy": data.probe_solutions(pools["probes_easy"], sampler.chat_ids, tok),
            "hardpz": data.probe_solutions(pools["probes_hardpz"], sampler.chat_ids, tok)}
    if a.hardpz_probes_from_easy:
        sols["hardpz"] = sols["easy"]
    dir_sols = data.hard_solutions(d["hard_train"]["items"], sampler.chat_ids, tok, None)   # all stored solutions
    if a.fake:
        cut = lambda v: {k: [(p, c[:48]) for p, c in seqs] for k, seqs in list(v.items())[:4]}
        sols = {k: (cut(v) if v else v) for k, v in sols.items()}
        dir_sols = cut({k: v[:2] for k, v in dir_sols.items()})
    lik_sets = {k: v for k, v in sols.items() if v and k != "hard_train"}
    # the hard-training probe (first 2 stored solutions) is a subset of the direction set (all stored solutions):
    # evaluate the direction set once and take the probe from it
    assert all(dir_sols[k][:2] == v for k, v in sols["hard_train"].items()), "probe is not the first 2 solutions"

    def likelihoods():
        per = trainer.likelihood_seqs(dir_sols)
        out = {"hard_train_all": {k: sum(v) / len(v) for k, v in per.items()},
               "hard_train": {k: sum(v[:2]) / len(v[:2]) for k, v in per.items()}}
        out.update({k: trainer.likelihood(v) for k, v in lik_sets.items()})
        return out
    puzzle_dir_sols = sols[A["pool"]] if A["pool"] else None

    start = 1
    Path(str(ckpt) + ".tmp").unlink(missing_ok=True)   # half-written by a preempted container
    if ckpt.exists() or a.init_from:
        if ckpt.exists():
            meta = trainer.load(str(ckpt))
        else:
            meta = trainer.load_from_shared(a.init_from)
            print(f"== initialised from {a.init_from}: {meta}; both Adam states copy the shared state", flush=True)
        start = meta["round"] + 1
        print(f"== resumed from round {meta['round']} (attempt {os.environ.get('MX_ATTEMPT')})", flush=True)
        if not a.fake:
            sampler.sleep()
            sampler.update_and_wake(trainer.weights_for_vllm())
    prev_w = trainer.snapshot_weights_cpu()
    if rounds_path.exists():  # drop rounds after the checkpoint (they are redone)
        keep = [l for l in rounds_path.read_text().splitlines() if l and json.loads(l)["round"] < start]
        rounds_path.write_text("".join(k + "\n" for k in keep))
    old_info = load_json(meta_path) or {}
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    pkgs = {}
    for m in ("torch", "vllm", "transformers", "reasoning_gym", "math_verify", "wandb"):
        try:
            pkgs[m] = __import__(m).__version__
        except Exception:
            pkgs[m] = None
    info = {"run": run, "arm": a.arm, "arm_settings": A, "seed": a.seed, "rounds": rounds, "eval_plan": plan,
            "model": config.MODEL_ID, "revision": config.MODEL_REVISION, "attempts": N_ATTEMPTS,
            "loss_divisor": __import__("ri.grpo", fromlist=["x"]).LOSS_DIVISOR, "ratio_clip": 0.2,
            "max_tokens": config.MAX_TOKENS, "max_model_len": config.MAX_MODEL_LEN, "gpu_mem": a.gpu_mem,
            "commit": os.environ.get("MX_SHA"), "expid": os.environ.get("MX_EXPID"),
            "recipe_sha": os.environ.get("MX_EXPSHA"), "rundir_key": Path(os.environ.get("MX_RUNDIR", "x")).name,
            "dataset_sha256": hashes, "pool_sha256": pool_hashes, "gpu": gpu_name, "packages": pkgs,
            "n_weights": trainer.n_weights, "lr_mult": lr_mult if A["lr_mult"] else None,
            "hardpz_probes_from_easy": a.hardpz_probes_from_easy, "fake": a.fake, "canary": a.canary,
            "schedule": sched, "starts": old_info.get("starts", []) + [{"round": start, "time": time.time(),
                                                                     "attempt": os.environ.get("MX_ATTEMPT")}]}
    for k in ("likelihood_r0",):
        if k in old_info:
            info[k] = old_info[k]
    save_json(meta_path, info)
    shutil.copy2(meta_path, out_dir / "run.json")

    expid = os.environ.get("MX_EXPID", run)
    # W&B run ID = <experiment ID>-<run key> (PROJECT.md section 9); an experiment that trains several runs
    # (the canary) adds the run name so that the runs stay apart.
    wb_id = f"{expid}-{info['rundir_key']}" if expid == run else f"{expid}-{run}-{info['rundir_key']}"
    info["wandb_id"] = wb_id
    wb = WB(enabled=not a.no_wandb and not a.fake, run_id=wb_id, group=a.arm,
            tags=[config.STUDY, f"seed{a.seed}", gpu_name.replace(" ", "_")],
            config={k: v for k, v in info.items() if k not in ("schedule",)},
            offline_dir=str(config.STUDY_DATA / "wandb"))

    base_q = None
    if a.canary and not a.fake:
        base_q = dict(trainer.model.named_parameters())["model.layers.0.self_attn.q_proj.weight"].detach().to(torch.bfloat16).cpu().clone()
        if start == 1:
            sync_check(sampler, trainer, base_q, "start")
        p, c = next(iter(sols["hard_train"].values()))[0]
        c = c[:256]
        v = sampler.prompt_logprobs(p, c)
        t = trainer.token_logps(p, c, grad=False).tolist()
        print(f"== logprob check: mean |vLLM - trainer| {sum(abs(x - y) for x, y in zip(v, t)) / len(t):.4f}", flush=True)

    if "likelihood_r0" not in info:
        if start != 1:
            sys.exit("!! run.json lost likelihood_r0 after round 1")
        info["likelihood_r0"] = likelihoods()
        save_json(meta_path, info)
        shutil.copy2(meta_path, out_dir / "run.json")
    if start > 1:
        last = json.loads(rounds_path.read_text().splitlines()[-1])
        assert last["round"] == start - 1, (last["round"], start)
        prev_lik = last["likelihood"]
        chk_path = run_dir / f"resume_check_r{start:03d}.json"
        if a.resume_check and not chk_path.exists():
            rec_rounds = [json.loads(l) for l in rounds_path.read_text().splitlines() if l]
            sched_ok = all(sched[x["round"] - 1]["hard"] == x["hard_ids"]
                           and sched[x["round"] - 1]["companions"] == x["companion_ids"] for x in rec_rounds)
            if not a.fake:
                sampler.sleep()        # the probes run with vLLM asleep, as in every round
            now = likelihoods()
            if not a.fake:
                sampler.update_and_wake(trainer.weights_for_vllm())
            diffs = [abs(now[k][i] - prev_lik[k][i]) / max(1.0, abs(prev_lik[k][i]))
                     for k in prev_lik if k in now for i in prev_lik[k]]
            nxt = sched[start - 1] if start - 1 < len(sched) else None      # None: resumed after the last round
            chk = {"start": start, "recorded_rounds": len(rec_rounds), "schedule_matches_record": sched_ok,
                   "next_round": nxt,
                   "next_seeds": {h: seed_for(h, f"train/s{a.seed}/r{start}") for h in nxt["hard"]} if nxt else None,
                   "likelihood_values": len(diffs), "likelihood_max_rel_diff": max(diffs) if diffs else None,
                   "init_from": a.init_from, "optimizer_step": trainer.opt.state_dict()["state"][0]["step"].item()
                   if trainer.opt.state_dict()["state"] else None}
            chk["pass"] = bool(sched_ok and diffs and max(diffs) < 1e-3)
            save_json(chk_path, chk)
            shutil.copy2(chk_path, out_dir / chk_path.name)
            print(f"== resume check: {json.dumps({k: v for k, v in chk.items() if k not in ('next_round', 'next_seeds')})}",
                  flush=True)
            if not chk["pass"]:
                sys.exit("!! resume check FAILED")
    else:
        prev_lik = info["likelihood_r0"]

    eval_sets = data.eval_sets(d, pools)
    names_n = arms.EVAL_N

    def run_eval(r):
        if r in plan and not (run_dir / f"eval_r{r:03d}.json").exists():
            ev = evaluate(sampler, eval_sets, spec, plan[r], names_n, r, run_dir, out_dir,
                          limit=a.eval_limit or (4 if a.fake else None))
            m = {"round": r}
            for name, s in ev["sets"].items():
                for k, v in s["pass@k"].items():
                    m[f"eval/{name}/pass@{k}"] = v
                m[f"eval/{name}/mean_tokens"] = s["mean_tokens"]
                m[f"eval/{name}/truncation_rate"] = s["truncation_rate"]
            m["eval/seconds"] = ev["seconds"]
            wb.log(m)

    # An evaluation interrupted by a preemption is redone in full on the checkpoint's weights.
    if start > 1:
        run_eval(start - 1)
    if start > 1 and start - 1 == rounds and rounds >= 48 and not (run_dir / f"weights_r{rounds:03d}.safetensors").exists():
        trainer.save_bf16(str(run_dir / f"weights_r{rounds:03d}.safetensors"))

    steps_per_round = 8 if A["alternate"] else 4
    for r in range(start, rounds + 1):
        if a.stop_after is not None and r > a.stop_after:
            print(f"== stopping after round {a.stop_after} (--stop-after)", flush=True)
            break
        T = {}
        MF = {}   # physical free GPU memory (GiB, cudaMemGetInfo) at the end of each stage; the allocator's peak
        # counts vLLM's sleeping pool as allocated, so it overstates what the trainer uses

        def memfree(stage):
            if torch.cuda.is_available():
                MF[stage] = round(torch.cuda.mem_get_info()[0] / 2 ** 30, 2)
        t0 = time.time()
        sch = sched[r - 1]
        items = []
        for i, h in enumerate(sch["hard"]):
            s = spec[h]
            items.append({"key": f"h{i}", "id": h, "prompt": s["prompt"], "grader": s["grader"], "n": N_ATTEMPTS,
                          "seed": seed_for(h, f"train/s{a.seed}/r{r}")})
        for i, c in enumerate(sch["companions"]):
            s = spec[c]
            items.append({"key": f"c{i}", "id": c, "prompt": s["prompt"], "grader": s["grader"], "n": N_ATTEMPTS,
                          "seed": seed_for(c, f"train/s{a.seed}/r{r}/c{i}")})
        res = sampler.sample(items)
        T["generate"] = time.time() - t0
        free_gen = None
        if torch.cuda.is_available():
            free_gen = round(torch.cuda.mem_get_info()[0] / 2 ** 30, 2)
        with gzip.open(run_dir / "samples" / f"r{r:03d}.jsonl.gz.tmp", "wt") as f:
            for it in items:
                for j, att in enumerate(res[it["key"]]):
                    f.write(json.dumps({"key": it["key"], "id": it["id"], "attempt": j, "text": att["text"],
                                        "correct": att["correct"], "tokens": att["tokens"],
                                        "truncated": att["truncated"], "answer": att.get("answer")}) + "\n")
        (run_dir / "samples" / f"r{r:03d}.jsonl.gz.tmp").replace(run_dir / "samples" / f"r{r:03d}.jsonl.gz")

        t1 = time.time()
        sampler.sleep()
        trainer.offload_directions(False)
        hard_g = [{"key": f"h{i}", "attempts": res[f"h{i}"]} for i in range(len(sch["hard"]))]
        comp_g = [{"key": f"c{i}", "attempts": res[f"c{i}"]} for i in range(len(sch["companions"]))]
        lik_dir = lik_dir_P = None
        if trainer.d_H is None or (r - 1) % a.dir_every == 0:
            td = time.time()
            lik_dir = trainer.direction(dir_sols, r - 1, "H")
            if puzzle_dir_sols:
                lik_dir_P = trainer.direction(puzzle_dir_sols, r - 1, "P")
            T["direction"] = time.time() - td
            memfree("after_direction")
        tl = time.time()
        # step order and which groups are on-policy
        if A["alternate"]:
            order = []
            for k in range(4):
                order.append(([], hard_g[k:k + 1]))
                order.append((comp_g[k:k + 1], []))
        else:
            order = [(comp_g[k:k + 1], hard_g[k:k + 1]) for k in range(4)]
        first_keys = {g["key"] for g in order[0][0] + order[0][1]}
        later = {g["key"] for g in hard_g + comp_g} - first_keys
        old, ent = trainer.old_logps_and_entropy(hard_g + comp_g, later)
        T["old_logp"] = time.time() - tl
        memfree("after_old_logp")
        steps, layers = [], []
        for j, (cg, hg) in enumerate(order):
            diag, per_layer = trainer.step(cg, hg, old=None if j == 0 else old, lr_mult=lr_mult[r - 1],
                                           skip_if_no_hard=A["skip_zero"])
            diag["k"] = j + 1
            memfree(f"after_step{j + 1}")
            steps.append(diag)
            layers.append(per_layer)
        del old
        T["steps"] = time.time() - tl
        tl = time.time()
        lik = likelihoods()
        T["likelihood"] = time.time() - tl
        tl = time.time()
        wstats = trainer.weight_stats(base_w, prev_w)
        T["weights"] = time.time() - tl
        T["train"] = time.time() - t1
        peak = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        groups = [group_record(g["key"], it["id"], "hard", res[g["key"]], ent) for g, it in zip(hard_g, items)]
        groups += [group_record(g["key"], c, "comp", res[g["key"]], ent) for g, c in zip(comp_g, sch["companions"])]
        hgs, cgs = [g for g in groups if g["kind"] == "hard"], [g for g in groups if g["kind"] == "comp"]
        upd = [s["update"] for s in steps if s.get("update")]
        lay_round = {}
        for pl in layers:
            for L, v in pl.items():
                x = lay_round.setdefault(L, {"gh2": 0.0, "gc2": 0.0, "u_hard": 0.0, "u_comp": 0.0, "u_total": 0.0})
                x["gh2"] += v["gh2"]
                x["gc2"] += v["gc2"]
                x["u_hard"] += math.sqrt(v.get("uh2", 0.0))
                x["u_comp"] += math.sqrt(v.get("uc2", 0.0))
                x["u_total"] += math.sqrt(v.get("uu", 0.0))
        for L, sh in trainer.share_per_layer().items():
            lay_round.setdefault(L, {})["share_cum"], lay_round[L]["share_b2"] = sh
        lik_mean = {k: mean_of(v) for k, v in lik.items()}
        prev_mean = {k: mean_of(v) for k, v in prev_lik.items()}
        rec = {"round": r, "arm": a.arm, "seed": a.seed, "hard_ids": sch["hard"], "companion_ids": sch["companions"],
               "hard": task_summary(hgs), "comp": task_summary(cgs),
               "hard_success": task_summary(hgs)["success"] if hgs else None,
               "comp_success": task_summary(cgs)["success"] if cgs else None,
               "groups": groups, "steps": steps, "layers": lay_round,
               "U_hard": sum(u["norm_hard"] for u in upd), "U_comp": sum(u["norm_comp"] for u in upd),
               "U_total": sum(u["norm_total"] for u in upd),
               "arrivals": {"hard": sum(s["hard"]["arrived"] for s in steps), "comp": sum(s["comp"]["arrived"] for s in steps)},
               "skipped_steps": sum(s["skipped"] for s in steps), "lr_mult": lr_mult[r - 1],
               "share": steps[-1]["share"], "likelihood": lik, "likelihood_mean": lik_mean,
               "pred_vs_real": {"hard_pred": sum(u["dH_total"] for u in upd),
                                "hard_pred_hardpart": sum(u["dH_hard"] for u in upd),
                                "hard_pred_comppart": sum(u["dH_comp"] for u in upd),
                                "hard_real": lik_mean["hard_train_all"] - prev_mean["hard_train_all"],
                                "puzzle_pred": sum(u["dP_total"] for u in upd) if puzzle_dir_sols else None,
                                "puzzle_real": (lik_mean[A["pool"]] - prev_mean[A["pool"]]) if puzzle_dir_sols else None},
               "weights": wstats, "d_H_round": trainer.d_H_round, "d_P_round": trainer.d_P_round,
               "lik_dir": lik_dir, "lik_dir_P": lik_dir_P,
               "time": {k: round(v, 1) for k, v in T.items()},
               "gpu": {"free_gb_after_generate": free_gen, "trainer_peak_gb": peak, "free_gb": MF,
                       "min_free_gb_training": min(MF.values()) if MF else None},
               "checkpoint": (r % a.ckpt_every == 0 or r == rounds)}
        rec["time"]["round"] = round(time.time() - t0, 1)
        with gzip.open(run_dir / "steps" / f"r{r:03d}.json.gz.tmp", "wt") as f:
            json.dump(layers, f)
        (run_dir / "steps" / f"r{r:03d}.json.gz.tmp").replace(run_dir / "steps" / f"r{r:03d}.json.gz")
        with open(rounds_path, "a") as f:     # the record is written before the checkpoint (resume consistency)
            f.write(json.dumps(rec) + "\n")
        shutil.copy2(rounds_path, out_dir / "rounds.jsonl")
        prev_lik = lik

        # W&B: per step against opt_step, per round against round
        for j, s in enumerate(steps):
            m = flatten({k: v for k, v in s.items() if k not in ("k",)}, "step/")
            m["opt_step"] = (r - 1) * steps_per_round + j + 1
            wb.log(m)
        rm = flatten({k: rec[k] for k in ("hard", "comp", "U_hard", "U_comp", "U_total", "arrivals", "skipped_steps",
                                          "lr_mult", "share", "likelihood_mean", "pred_vs_real", "weights", "time", "gpu")},
                     "round/")
        rm.update({f"round/layer_share_cum/{L}": v.get("share_cum") for L, v in lay_round.items() if v.get("share_cum") is not None})
        rm["round"] = r
        wb.log(rm)

        trainer.offload_directions(True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if rec["checkpoint"]:
            tc = time.time()
            trainer.save(str(ckpt), {"round": r, "arm": a.arm, "seed": a.seed, "time": time.time()})
            print(f"== checkpoint round {r} written in {time.time() - tc:.0f} s", flush=True)
            with open(run_dir / "ckpt_log.jsonl", "a") as f:
                f.write(json.dumps({"round": r, "seconds": round(time.time() - tc, 1),
                                    "bytes": ckpt.stat().st_size}) + "\n")
        if (r == rounds and rounds >= 48) or r in save_at:
            trainer.save_bf16(str(run_dir / f"weights_r{r:03d}.safetensors"))
        ts = time.time()
        sampler.update_and_wake(trainer.weights_for_vllm())
        T["sync"] = time.time() - ts
        cc = lambda x: f"{x:.3f}" if x is not None else "-"
        print(f"r{r:03d} hard {cc(rec['hard_success'])} comp {cc(rec['comp_success'])} | U_hard {rec['U_hard']:.2e} "
              f"U_comp {rec['U_comp']:.2e} | share {cc(rec['share']['cum'])} | arrivals {rec['arrivals']} "
              f"skipped {rec['skipped_steps']} | lik {cc(lik_mean['hard_train_all'])} | dist {wstats['dist_base']:.3e} "
              f"| gen {T['generate']:.0f}s train {T['train']:.0f}s sync {T['sync']:.0f}s round {rec['time']['round']:.0f}s "
              f"| peak {peak} GiB", flush=True)
        if a.canary and not a.fake:
            if not sync_check(sampler, trainer, base_q, f"after round {r}"):
                sys.exit("weight sync check FAILED")
        run_eval(r)

    sampler.close()
    wb.finish()
    print(f"== RUN {run} DONE rounds {start}-{rounds} in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
