"""Settings shared by every script of study s01. Change values here, not in the scripts.
Ported from phase 2 (`ri/config.py`); the Babel and screening-cost settings are removed."""

import os
from pathlib import Path

# --- Model (same pinned revision as the previous phases) ---
MODEL_ID = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"

# --- Sampling (identical for screening, training and evaluation) ---
TEMPERATURE = 1.0
TOP_P = 1.0
MAX_TOKENS = 8192          # response cap; a response that hits it is truncated and earns 0
MAX_MODEL_LEN = 12288      # prompt + response

PROMPT_PREFIX = (
    "Solve the following problem. Show your working and put your final answer in \\boxed{}."
)

# --- Companion screening (main study's easy pool) ---
COMPANION_ATTEMPTS = 16
COMPANION_BAND = (5, 11)   # correct out of 16 (30-70%)

# --- Paths on Modal (PROJECT.md section 5) ---
STUDY = os.environ.get("MX_STUDY", "Nov-22-2026-01-vineeth-modal-optimizer-interference")
PROJ_DATA = Path(os.environ.get("PROJ_DATA", "/data"))
PHASE2 = Path(os.environ.get("RI_PHASE2", str(PROJ_DATA / "phase2-main-study")))
FINAL = PHASE2 / "data" / "final"                       # read only
STUDY_DATA = Path(os.environ.get("RI_STUDY_DATA", str(PROJ_DATA / STUDY)))
POOLS = STUDY_DATA / "pools"
RUNS = STUDY_DATA / "runs"

# SHA-256 prefixes of the phase-2 dataset files (PROJECT.md section 5); checked at the start of every run
DATASET_SHA12 = {
    "hard_train": "bdc13de7fc30",
    "hard_heldout": "f42c448591e3",
    "companion_unrelated": "4d1216f3822e",
    "math500_check": "6ad274fd7956",
}
