#!/usr/bin/env bash
# Canary of the `grpo` image on CPU: the pinned GRPO stack imports, and its exact package list is recorded.
#EXP gpu=none cpu=2 mem=8G time=00:10:00 env=grpo

# HYPOTHESIS: vllm 0.31.0, torch 2.13.0, transformers 5.10.4, math-verify and reasoning-gym import
# in the image built from envs/grpo/requirements.txt. This does NOT test sampling or training on a GPU.

phase imports "test -f $MX_RESULTS/versions.json" "
    python - <<PY
import json, os, platform
import torch, transformers, vllm, math_verify, reasoning_gym
from importlib.metadata import version
out = {'python': platform.python_version(), 'torch': torch.__version__, 'cuda_build': torch.version.cuda,
       'transformers': transformers.__version__, 'vllm': vllm.__version__,
       'math_verify': version('math-verify'), 'reasoning_gym': version('reasoning-gym'),
       'cuda_available': torch.cuda.is_available()}
json.dump(out, open(os.environ['MX_RESULTS'] + '/versions.json', 'w'), indent=1)
print(out)
PY
    python -m pip freeze > $MX_RESULTS/pip-freeze.txt 2>/dev/null || uv pip freeze > $MX_RESULTS/pip-freeze.txt
    wc -l $MX_RESULTS/pip-freeze.txt
"
