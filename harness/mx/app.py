"""The Modal App of one study: one `run_<env>` Function per image in envs/images.py, and `gate`.

`mx` deploys this module once per study (and again when the images or this harness change).
Experiments are then started with `Function.from_name(app, "run_<env>").with_options(...).spawn(spec)`,
so a submission needs no build and no running local process.

The module is imported twice: on the laptop at deploy time, and inside every container. Both
imports must define the same Function names. The deploy-time values therefore come from
`_deploycfg.py`, a small generated file that Modal ships to the container with this package.
"""

from __future__ import annotations

import modal

try:
    from mx._deploycfg import CFG
except ImportError:  # pragma: no cover - `mx deploy` always writes the file first
    raise RuntimeError("mx/_deploycfg.py is missing: deploy through `bin/mx deploy`") from None

app = modal.App(CFG["app"], tags=CFG["tags"])

_VOL = {k: modal.Volume.from_name(v, create_if_missing=True, version=2) for k, v in CFG["volumes"].items()}
VOLUMES = {"/mx": _VOL["mx"], "/data": _VOL["data"], "/hf": _VOL["hf"]}

if modal.is_local():
    import sys

    sys.path.insert(0, CFG["repo"])
    from envs.images import IMAGES  # project-owned image definitions
else:
    IMAGES = {name: None for name in CFG["envs"]}

# Interruptions (preemption, crash, attempt timeout) are retried; the runner itself caps the
# number of attempts and the total time. A failing recipe returns normally and is not retried.
RETRIES = modal.Retries(max_retries=8, initial_delay=10.0, backoff_coefficient=1.0)


def _run(spec: dict) -> dict:
    from mx.runner import run

    _VOL["mx"].reload()   # a reused container would otherwise miss newly uploaded code
    spec = {**spec, "call_id": modal.current_function_call_id()}
    return run(spec, commit=_VOL["mx"].commit)


for _name in CFG["envs"]:
    def _f(spec: dict) -> dict:
        return _run(spec)

    _f.__name__ = _f.__qualname__ = f"run_{_name}"
    globals()[f"run_{_name}"] = app.function(
        image=IMAGES[_name], volumes=VOLUMES, timeout=3600, retries=RETRIES,
        single_use_containers=True, scaledown_window=2,
    )(_f)
del _f

_gate_image = modal.Image.debian_slim(python_version="3.12") if modal.is_local() else None


@app.function(image=_gate_image, cpu=0.125, memory=256, timeout=24 * 3600, single_use_containers=True,
              scaledown_window=2)
def gate(parents: list[str], fn: str, options: dict, spec: dict) -> dict:
    """`--after`: wait until every parent call has ended (in any state), then spawn the run.
    A child checks its own precondition in its first phase, as with Slurm `afterany`."""
    for p in parents:
        while p:
            try:
                out = modal.FunctionCall.from_id(p).get()
            except Exception as e:  # afterany: a failed or cancelled parent still releases the child
                print(f"[gate] parent {p} ended with {type(e).__name__}", flush=True)
                break
            # a parent that is itself a gate: wait for the run it spawned
            p = out.get("spawned") if isinstance(out, dict) and out.get("state") == "SPAWNED" else None
    opts = dict(options)
    if opts.get("secrets"):
        opts["secrets"] = [modal.Secret.from_name(s) for s in opts["secrets"]]
    call = modal.Function.from_name(CFG["app"], fn).with_options(**opts).spawn(spec)
    print(f"[gate] spawned {call.object_id}", flush=True)
    return {"state": "SPAWNED", "spawned": call.object_id}
