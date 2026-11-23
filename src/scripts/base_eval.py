"""Round-0 evaluation of the base model (PROJECT.md section 7, step 5; section 8 "Evaluations"): hard training
and hard held-out at 16 attempts, easy and hard held-out puzzles at 8, MATH-500 at 4. One run serves all arms.
Output: /data/<study>/runs/s01-base-eval/eval_r000.json (+ samples), copy in $MX_RESULTS."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ri import config, data  # noqa: E402
from ri.evaluation import evaluate  # noqa: E402

N = {"hard_train": 16, "hard_heldout": 16, "easy_heldout": 8, "hardpz_heldout": 8, "math500": 4}


def main():
    run_dir = config.RUNS / "s01-base-eval"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(os.environ.get("MX_RESULTS") or run_dir / "export")
    if (run_dir / "eval_r000.json").exists():
        print("base evaluation exists")
        return
    d, _ = data.load_datasets()
    pools, hashes = data.load_pools(False, d)
    spec = data.item_specs(d, pools)
    from ri.sampler import VLLMSampler

    sampler = VLLMSampler(gpu_memory_utilization=0.85, grade_workers=6, max_num_seqs=512)
    evaluate(sampler, data.eval_sets(d, pools), spec, list(N), N, 0, run_dir, out_dir)
    sampler.close()


if __name__ == "__main__":
    main()
