"""The code that executes one experiment inside a Modal container (standard library only).

`run(spec)` extracts the pinned code, writes the job script, runs it under bash, copies the
output to a log file on the mx Volume, and keeps a small accounting file. It enforces two
limits that Modal does not: a cap on the number of attempts (a crash-looping container would
otherwise restart without end and spend the budget) and a total compute-time budget across
attempts.

Return value: {"state": ..., "status": <exit code>, "attempt": n, "used_s": seconds}.
A recipe that fails RETURNS (state FAILED); it does not raise, so Modal does not retry it.
Only interruptions (preemption, container crash, attempt timeout) lead to a new attempt.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

GRACE_S = 20          # after an interrupt: time the job gets to stop by itself (Modal allows 30 s)
HEARTBEAT_S = 10


def _paths(spec: dict, roots: dict) -> dict:
    mx = Path(roots["mx"])
    key = spec["key"]
    return {
        "tar": mx / "code" / f"{spec['sha']}.tar.gz",
        "rundir": mx / "run" / spec["study"] / spec["expid"] / key,
        "results": mx / "results" / spec["study"] / spec["expid"] / key,
        "log": mx / "out" / spec["study"] / f"{spec['expid']}-{key}.log",
        "code": Path(roots["code"]) / spec["sha"],
    }


def _load(p: Path, default):
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _save(p: Path, obj) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, p)


def _gpu_name() -> str | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip().replace("\n", "; ") or None
    except Exception:
        return None


def run(spec: dict, roots: dict | None = None, commit=None) -> dict:
    """roots: where the Volumes are mounted ({"mx", "data", "hf", "code"}); tests pass temp dirs.
    commit: a callable that persists the mx Volume now (None in tests)."""
    roots = roots or {"mx": "/mx", "data": "/data", "hf": "/hf", "code": "/code"}
    commit = commit or (lambda: None)
    P = _paths(spec, roots)
    for k in ("rundir", "results"):
        P[k].mkdir(parents=True, exist_ok=True)
    P["log"].parent.mkdir(parents=True, exist_ok=True)

    acct_path = P["results"] / "mx-run.json"
    acct = _load(acct_path, {"study": spec["study"], "expid": spec["expid"], "sha": spec["sha"],
                             "expsha": spec["expsha"], "attempts": []})
    for a in acct["attempts"]:          # an attempt that never wrote its end: the container died
        if a.get("state") == "RUNNING":
            a["state"] = "CRASHED"
            a["seconds"] = round(a.get("seconds", 0.0) + HEARTBEAT_S, 1)   # upper bound of the lost time
    used = sum(a.get("seconds", 0.0) for a in acct["attempts"])
    n = len(acct["attempts"]) + 1
    t0 = time.time()
    att = {"n": n, "start": t0, "seconds": 0.0, "state": "RUNNING", "gpu": _gpu_name(),
           "call_id": spec.get("call_id")}
    acct["attempts"].append(att)

    def finish(state: str, status: int) -> dict:
        att.update(seconds=round(time.time() - t0, 1), state=state, status=status, end=time.time())
        acct["state"], acct["status"] = state, status
        acct["used_s"] = round(sum(a["seconds"] for a in acct["attempts"]), 1)
        _save(acct_path, acct)
        commit()
        return {"state": state, "status": status, "attempt": n, "used_s": acct["used_s"]}

    with open(P["log"], "a") as logf:
        def say(msg: str) -> None:
            line = f"[runner] {msg}\n"
            sys.stdout.write(line)
            sys.stdout.flush()
            logf.write(line)
            logf.flush()

        _save(acct_path, acct)
        commit()                       # the attempt count must survive a crash of this container
        remaining = spec["time_s"] - used
        say(f"attempt {n} of at most {spec['max_attempts']}; used {used:.0f} s of {spec['time_s']} s")
        if n > spec["max_attempts"]:
            say("refusing to start: too many attempts (crash loop?). Read the log before a resubmit.")
            return finish("FAILED", 75)
        if remaining <= 0:
            say("refusing to start: the time budget of this experiment is spent.")
            return finish("TIMEOUT", 124)

        if not (P["code"] / ".mx-extracted").exists():
            if not P["tar"].exists():
                say(f"pinned code {P['tar']} is missing")
                return finish("FAILED", 66)
            P["code"].mkdir(parents=True, exist_ok=True)
            with tarfile.open(P["tar"]) as tf:
                tf.extractall(P["code"], filter="data")
            (P["code"] / ".mx-extracted").touch()
        job = P["rundir"] / "job.sh"
        job.write_text(spec["job_sh"])
        (P["results"] / "job.sh").write_text(spec["job_sh"])

        flag = P["rundir"] / ".mx-preempt-notice"
        flag.unlink(missing_ok=True)
        env = {**os.environ, **spec.get("env", {}),
               "MX_STUDY": spec["study"], "MX_EXPID": spec["expid"], "MX_SHA": spec["sha"],
               "MX_RUNDIR": str(P["rundir"]), "MX_RESULTS": str(P["results"]),
               "MX_PREEMPT_FLAG": str(flag), "MX_ATTEMPT": str(n),
               "PROJ_DATA": roots["data"], "HF_HOME": roots["hf"], "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen(["bash", str(job)], cwd=P["code"], env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace",
                                start_new_session=True)

        def pump() -> None:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                logf.write(line)
                logf.flush()

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()

        def stop_child(why: str) -> None:
            flag.write_text(str(time.time()))
            say(f"{why}: wrote {flag.name}; the job has {GRACE_S} s to stop")
            try:
                proc.wait(timeout=GRACE_S)
            except subprocess.TimeoutExpired:
                for sig, wait in ((signal.SIGTERM, 5), (signal.SIGKILL, 5)):
                    try:
                        os.killpg(proc.pid, sig)
                        proc.wait(timeout=wait)
                        break
                    except (ProcessLookupError, subprocess.TimeoutExpired):
                        continue

        try:
            last = time.time()
            while True:
                try:
                    status = proc.wait(timeout=5)
                    break
                except subprocess.TimeoutExpired:
                    pass
                now = time.time()
                if now - t0 >= remaining:
                    stop_child("time budget spent")
                    reader.join(timeout=10)
                    proc.stdout.close()
                    return finish("TIMEOUT", 124)
                if now - last >= HEARTBEAT_S:      # so that a crashed attempt is still counted
                    att["seconds"] = round(now - t0, 1)
                    _save(acct_path, acct)
                    last = now
        except BaseException as e:                 # Modal interrupt: preemption, cancel, timeout
            stop_child(f"interrupted ({type(e).__name__})")
            reader.join(timeout=5)
            att.update(seconds=round(time.time() - t0, 1), state="INTERRUPTED", end=time.time())
            acct["used_s"] = round(sum(a["seconds"] for a in acct["attempts"]), 1)
            _save(acct_path, acct)
            commit()
            raise
        reader.join(timeout=30)
        proc.stdout.close()
        say(f"job script ended with status {status}")
        return finish("COMPLETED" if status == 0 else "FAILED", status)
