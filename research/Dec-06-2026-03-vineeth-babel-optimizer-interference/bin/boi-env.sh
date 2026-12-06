# Sourced by every recipe phase on Babel: study paths and the venv. No secrets.
export STUDY_ID=Dec-06-2026-03-vineeth-babel-optimizer-interference
export PROJ_DATA=/data/user_data/$USER/research/$STUDY_ID
export HF_HOME=$PROJ_DATA/cache/hf HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} HF_XET_HIGH_PERFORMANCE=1
export VENV=$PROJ_DATA/venv PY=$PROJ_DATA/venv/bin/python
export STUDY_CODE=$PWD/research/$STUDY_ID/code
export PYTHONPATH=$STUDY_CODE
export VLLM_USE_FLASHINFER_SAMPLER=0 TOKENIZERS_PARALLELISM=false VLLM_ENABLE_V1_MULTIPROCESSING=0
export PATH=$VENV/bin:$PATH
