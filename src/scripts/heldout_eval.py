"""Evaluation-only re-run of saved weights with many attempts (owner-requested extension, 2026-11-23; FAMILIES
F-heldout). Same sampler settings as training (temperature 1.0, top_p 1.0, 8,192 tokens) and the same fixed
per-problem seeds as every in-training evaluation (seed_for(id, "eval")), so all models see paired attempts.

  python src/scripts/heldout_eval.py --models base s01-h-s2:48 s01-u-s2:64 ... --sets hard_heldout:64 hard_train:32

Study 02 adds: --ckpt-dir DIR (weights from DIR/<run>/ckpt.pt, whose meta round must equal <round>, when no bf16
file exists) and --out-name (the output folder under runs/, default s01-hx).

Per model: /data/<study>/runs/s01-hx/<tag>/eval_r<NNN>.json (+ samples), copy in $MX_RESULTS/<tag>/.
<tag> = <run>_r<NNN>, or base_r000. A model whose output exists is skipped (idempotent after preemption)."""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ri import config, data  # noqa: E402
from ri.evaluation import evaluate  # noqa: E402


def weights(path: Path):
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        for k in f.keys():
            yield k, f.get_tensor(k)


def ckpt_weights(path: Path, want_round: int):
    """bf16 weights from a full training checkpoint (fp32 model state dict); checks the checkpoint's round."""
    import torch

    ck = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
    assert ck["meta"]["round"] == want_round, (path, ck["meta"])
    for k, v in ck["model"].items():
        yield k, v.to(torch.bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="base, or <run>:<round>")
    ap.add_argument("--sets", nargs="+", default=["hard_heldout:64", "hard_train:32"], help="<set>:<attempts>")
    ap.add_argument("--ckpt-dir", default=None, help="folder of <run>/ckpt.pt, used when no bf16 file exists")
    ap.add_argument("--out-name", default="s01-hx")
    a = ap.parse_args()
    N = {s.split(":")[0]: int(s.split(":")[1]) for s in a.sets}
    out_root = Path(os.environ.get("MX_RESULTS") or config.RUNS / a.out_name / "export")
    todo = []
    for m in a.models:
        run, r = ("base", 0) if m == "base" else (m.split(":")[0], int(m.split(":")[1]))
        tag = f"{run}_r{r:03d}"
        rd = config.RUNS / a.out_name / tag
        if (rd / f"eval_r{r:03d}.json").exists():
            (out_root / tag).mkdir(parents=True, exist_ok=True)
            shutil.copy(rd / f"eval_r{r:03d}.json", out_root / tag / f"eval_r{r:03d}.json")
            print(f"== {tag}: done before, copied", flush=True)
            continue
        w = None if run == "base" else config.RUNS / run / f"weights_r{r:03d}.safetensors"
        if w is not None and not w.exists() and a.ckpt_dir:
            w = Path(a.ckpt_dir) / run / "ckpt.pt"
        if w is not None and not w.exists():
            sys.exit(f"!! missing weights {w}")
        todo.append((tag, r, rd, w))
    if not todo:
        return
    d, _ = data.load_datasets()
    pools, _ = data.load_pools(False, d)
    spec = data.item_specs(d, pools)
    sets = data.eval_sets(d, pools)
    from ri.sampler import VLLMSampler

    sampler = VLLMSampler(gpu_memory_utilization=0.85, grade_workers=8, max_num_seqs=512)
    probe = sampler.chat_ids("What is 2 + 2?")
    probe_ans = sampler.tok("2 + 2 = 4, so the answer is \\boxed{4}.", add_special_tokens=False)["input_ids"]
    base_lp = sum(sampler.prompt_logprobs(probe, probe_ans))
    loaded_base = True
    for tag, r, rd, w in todo:
        t0 = time.time()
        if w is not None:
            sampler.sleep()
            n = sampler.update_and_wake(ckpt_weights(w, r) if w.name == "ckpt.pt" else weights(w))
            loaded_base = False
            lp = sum(sampler.prompt_logprobs(probe, probe_ans))
            print(f"== {tag}: loaded {w.name} ({n if isinstance(n, int) else len(n)} tensors) in "
                  f"{time.time() - t0:.0f} s; probe log-prob {lp:.4f} (base {base_lp:.4f})", flush=True)
            assert abs(lp - base_lp) > 1e-4, "weights did not change the model"
        else:
            assert loaded_base, "base must be evaluated before any trained weights are loaded"
        rd.mkdir(parents=True, exist_ok=True)
        (out_root / tag).mkdir(parents=True, exist_ok=True)
        evaluate(sampler, sets, spec, list(N), N, r, rd, out_root / tag)
    sampler.close()


if __name__ == "__main__":
    main()
