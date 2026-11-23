"""Reading and writing JSON state files (atomic writes)."""

from __future__ import annotations

import json
import os
from pathlib import Path


def load_json(path: Path, default=None):
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text())
    return default


def save_json(path: Path, obj) -> None:
    """Atomic write, so an interrupted run never leaves a half-written state file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    os.replace(tmp, path)
