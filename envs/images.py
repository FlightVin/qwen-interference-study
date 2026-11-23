"""Modal images of this project. `mx` builds one `run_<name>` Function per entry of IMAGES.

Rules:
- Pin every version. An image is part of the provenance of a result.
- Add a new image under a NEW name; do not change one that finished runs have used.
- After a change here, `mx deploy` rebuilds; running experiments keep their old containers.
- This module is imported on the laptop only. It must import nothing but `modal`.
"""

from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent

# CPU work, harness self-tests, analysis that needs only the standard library.
base = modal.Image.debian_slim(python_version="3.12").apt_install("git")

# GRPO stack of the previous phases (vLLM sampler and PyTorch trainer in one process).
# The CUDA devel base and the compiler are needed by vLLM and by pycosat (reasoning-gym).
grpo = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .apt_install("git", "clang", "build-essential")
    .uv_pip_install(requirements=[str(HERE / "grpo" / "requirements.txt")])
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0",
          "TOKENIZERS_PARALLELISM": "false"})
)

# Study s01 (Nov-22-2026-01): the grpo pins plus wandb (PROJECT.md section 7, step 2).
grpo_wb = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .apt_install("git", "clang", "build-essential")
    .uv_pip_install(requirements=[str(HERE / "grpo_wb" / "requirements.txt")])
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0",
          "TOKENIZERS_PARALLELISM": "false"})
)

IMAGES = {"base": base, "grpo": grpo, "grpo_wb": grpo_wb}
