#!/usr/bin/env bash
#EXP gpus=0 cpus=16 time=03:00:00 mem=64G
# HYPOTHESIS: none -- builds the study venv on /data/user_data and downloads pinned models and Omni-MATH.
export PROJ_DATA=/data/user_data/$USER/research/Dec-06-2026-03-vineeth-babel-optimizer-interference
export UV_CACHE_DIR=$PROJ_DATA/cache/uv UV_PYTHON_INSTALL_DIR=$PROJ_DATA/tools/python
export HF_HOME=$PROJ_DATA/cache/hf
export VENV=$PROJ_DATA/venv
export REQ=$PWD/research/Dec-06-2026-03-vineeth-babel-optimizer-interference/env/requirements.txt
phase venv "test -f \$VENV/.built" "
  mkdir -p \$PROJ_DATA \$UV_CACHE_DIR \$HF_HOME
  df -h \$PROJ_DATA > \$AE_RESULTS/df_before.txt
  \$HOME/.local/bin/uv python install 3.12
  \$HOME/.local/bin/uv venv --python 3.12 \$VENV
  \$HOME/.local/bin/uv pip install --python \$VENV/bin/python -r \$REQ
  \$HOME/.local/bin/uv pip freeze --python \$VENV/bin/python > \$PROJ_DATA/venv-freeze.txt
  cp \$PROJ_DATA/venv-freeze.txt \$AE_RESULTS/
  touch \$VENV/.built
"
phase models "test -f \$PROJ_DATA/models/.done" "
  mkdir -p \$PROJ_DATA/models
  \$VENV/bin/python - <<'PY'
import json, os
from huggingface_hub import snapshot_download, HfApi
out = {}
api = HfApi()
for rid in ['Qwen/Qwen3-1.7B', 'Qwen/Qwen3-4B']:
    info = api.model_info(rid)
    p = snapshot_download(rid, revision=info.sha, allow_patterns=['*.json','*.safetensors','*.txt','*.model','merges.txt','vocab.json','tokenizer*'])
    out[rid] = {'revision': info.sha, 'path': p, 'files': sorted(os.listdir(p))}
ds = {}
for rid in ['KbsdJames/Omni-MATH']:
    info = api.dataset_info(rid)
    p = snapshot_download(rid, repo_type='dataset', revision=info.sha)
    ds[rid] = {'revision': info.sha, 'path': p, 'files': sorted(os.listdir(p))}
pins = {'models': out, 'datasets': ds}
json.dump(pins, open(os.environ['PROJ_DATA'] + '/models/pins.json', 'w'), indent=1)
json.dump(pins, open(os.environ['AE_RESULTS'] + '/pins.json', 'w'), indent=1)
PY
  touch \$PROJ_DATA/models/.done
"
phase report "test -s \$AE_RESULTS/df_after.txt" "
  du -sh \$VENV \$HF_HOME \$UV_CACHE_DIR > \$AE_RESULTS/du.txt 2>&1 || true
  df -h \$PROJ_DATA > \$AE_RESULTS/df_after.txt
  ls -ld /data/user_data/arnav 2>&1 > \$AE_RESULTS/arnav_path_check.txt || true
"
