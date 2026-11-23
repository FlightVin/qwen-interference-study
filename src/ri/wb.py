"""Weights & Biases logging (PROJECT.md section 9). W&B never blocks a run: every call is wrapped, and if the
online init fails the run logs offline to /data/<study>/wandb/ for a later sync. Per-step metrics are logged
against "opt_step", per-round metrics against "round" (define_metric), never against W&B's own counter."""

from __future__ import annotations

import os

ENTITY = "RL-experiments"
PROJECT = "qis-optimizer-interference"


def flatten(d: dict, prefix: str = "", out: dict | None = None) -> dict:
    out = {} if out is None else out
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            flatten(v, key + "/", out)
        elif isinstance(v, bool):
            out[key] = int(v)
        elif isinstance(v, (int, float)) and v is not None:
            out[key] = v
    return out


class WB:
    def __init__(self, enabled: bool, run_id: str, group: str, tags: list[str], config: dict, offline_dir: str):
        self.run = None
        self.mode = "disabled"
        if not enabled:
            return
        try:
            import wandb
        except Exception as e:
            print(f"!! wandb not importable: {e!r}", flush=True)
            return
        os.makedirs(offline_dir, exist_ok=True)
        for mode in ("online", "offline"):
            try:
                os.environ["WANDB_MODE"] = mode
                self.run = wandb.init(entity=ENTITY, project=PROJECT, id=run_id, name=run_id, group=group, tags=tags,
                                      config=config, resume="allow", dir=offline_dir,
                                      settings=wandb.Settings(init_timeout=120, silent=True))
                self.run.define_metric("opt_step")
                self.run.define_metric("round")
                self.run.define_metric("step/*", step_metric="opt_step")
                self.run.define_metric("round/*", step_metric="round")
                self.run.define_metric("eval/*", step_metric="round")
                self.mode = mode
                print(f"== wandb {mode}: {ENTITY}/{PROJECT}/{run_id}", flush=True)
                return
            except Exception as e:
                print(f"!! wandb init ({mode}) failed: {e!r}", flush=True)
                self.run = None

    def log(self, metrics: dict):
        if self.run is None:
            return
        try:
            self.run.log(metrics)
        except Exception as e:
            print(f"!! wandb log failed: {e!r}", flush=True)

    def finish(self):
        if self.run is None:
            return
        try:
            self.run.finish()
        except Exception as e:
            print(f"!! wandb finish failed: {e!r}", flush=True)
