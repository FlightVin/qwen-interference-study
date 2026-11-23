"""Sampling seeds, as in phase 2 (`ri/runner.py: seed_for`)."""

import hashlib


def seed_for(item_id: str, round_tag: str) -> int:
    return int(hashlib.sha256(f"{item_id}|{round_tag}".encode()).hexdigest()[:8], 16)
