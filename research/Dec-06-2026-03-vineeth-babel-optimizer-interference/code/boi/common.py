"""Shared settings of study Dec-06-2026-03: phases, model pins, decoding, paths and random streams.

Every value that defines the protocol lives here, so a run records it by recording this module's hash.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

STUDY_ID = "Dec-06-2026-03-vineeth-babel-optimizer-interference"
PROJ_DATA = Path(os.environ.get("PROJ_DATA", f"/data/user_data/{os.environ.get('USER', 'x')}/research/{STUDY_ID}"))

PROMPT_PREFIX = "Solve the following problem. Show your working and put your final answer in \\boxed{}."

# Pinned revisions (one revision and tokenizer per size). 1.7B keeps the revision of the prior studies.
MODELS = {
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",   # HF main on 2026-12-06 (boi-env-build)
}


@dataclass(frozen=True)
class Decoding:
    """vLLM sampling settings. Identical for screening, training and evaluation within a phase."""
    max_tokens: int
    max_model_len: int
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0


@dataclass(frozen=True)
class Phase:
    name: str
    model: str
    thinking: bool
    decoding: Decoding
    frozen: bool = False      # True once screening starts; a change after that requires new screens


PHASES = {
    "A": Phase("A", "Qwen/Qwen3-1.7B", False, Decoding(max_tokens=8192, max_model_len=8192 + 2048), frozen=True),
    # Thinking caps are provisional until the cap pilot on development items (mandate section 5).
    "B": Phase("B", "Qwen/Qwen3-1.7B", True, Decoding(max_tokens=30720, max_model_len=30720 + 2048), frozen=True),  # DECISIONS 2026-12-07
    "C": Phase("C", "Qwen/Qwen3-4B", False, Decoding(max_tokens=8192, max_model_len=8192 + 2048)),
    "D": Phase("D", "Qwen/Qwen3-4B", True, Decoding(max_tokens=30720, max_model_len=30720 + 2048), frozen=True),  # owner, DECISIONS 2026-12-07 17:05Z
}


def model_revision(model: str) -> str:
    rev = MODELS.get(model)
    if rev:
        return rev
    pins = json.loads((PROJ_DATA / "models" / "pins.json").read_text())
    return pins["models"][model]["revision"]


def phase_record(ph: Phase) -> dict:
    d = asdict(ph)
    d["revision"] = model_revision(ph.model)
    return d


# ---------------------------------------------------------------------------------------------
# Random streams. Every random choice derives its seed from named fields, so streams are isolated
# by task, item, draw, round and purpose, and are stable across reruns, chunking and retries.
# ---------------------------------------------------------------------------------------------

def stream_seed(*parts) -> int:
    """63-bit seed from an ordered tuple of names. stream_seed('A','screen','omni-0017',5)."""
    h = hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "big") & ((1 << 63) - 1)


def vllm_seed(*parts) -> int:
    """vLLM takes a signed 64-bit seed; keep it below 2**31 for safety across backends."""
    return stream_seed(*parts) % (2**31 - 1)


# ---------------------------------------------------------------------------------------------
# Small IO helpers (atomic writes).
# ---------------------------------------------------------------------------------------------

def save_json(path, obj, indent=1):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=indent, default=str))
    os.replace(tmp, path)


def load_json(path):
    return json.loads(Path(path).read_text())


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def module_hash() -> str:
    """Hash of the boi package sources: a run records it next to the git SHA."""
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]
