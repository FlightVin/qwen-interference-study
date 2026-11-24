"""`mx`: the command-line interface of the Modal harness. `mx help` lists the commands."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time

from . import core
from .core import MxError, Study

HELP = """\
mx - pinned experiments on Modal, one dated study folder per research question

Study        mx studies | new <label> [--budget USD] | paths | freeze
Setup        mx setup | doctor | deploy [--force]
Run          mx submit <expid> [--after a,b] [--replace] [--rerun | --fresh] [--over-budget]
             mx status [--changed] | logs <expid> [n] | cancel <expid>
             mx peek <expid> [file] [n]      files in the run's $MX_RESULTS, also while it runs
Results      mx harvest [expid] | cost [--metered]
Monitor      mx watch [--once] [--interval S] [--suppress-done RE] [--when-complete RE:N:LABEL]

Every command acts on one study: --study <ID>, else $MX_STUDY, else the research/<ID>
folder that contains the working directory, else the only active study.
A recipe is research/<ID>/artifacts/exp/<expid>.sh (copy harness/templates/exp.sh).
"""


def _study(a) -> Study:
    return core.resolve_study(getattr(a, "study", None))


def _fmt_s(s: float | None) -> str:
    if s is None:
        return "-"
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


# ---------------------------------------------------------------------------------------------
def cmd_studies(a) -> int:
    for s in core.list_studies():
        n = len([r for r in core.submissions(s) if not r.get("bad")])
        print(f"{'frozen' if s.frozen else 'active':7} {s.id}  (app {s.short}, {n} submissions)")
    return 0


def cmd_new(a) -> int:
    s = core.new_study(a.label, budget=a.budget, number=a.number)
    print(f"created {s.root.relative_to(core.REPO)}")
    print(f"next: write {s.art.relative_to(core.REPO)}/PROJECT.md, then start the agent:")
    print(f"  MX_STUDY={s.id} claude")
    return 0


def cmd_paths(a) -> int:
    cfg = core.load_config()
    print(f"repo:        {core.REPO}")
    print(f"harness:     {core.HARNESS}")
    try:
        s = _study(a)
    except MxError as e:
        print(f"study:       (none) {e}")
        return 0
    print(f"study:       {s.id}  ({'FROZEN' if s.frozen else 'active'})")
    print(f"artifacts:   {s.art}")
    print(f"reports:     {s.reports}")
    print(f"recipes:     {s.art / 'exp'}")
    print(f"results:     {s.art / 'results'}")
    print(f"ledger:      {s.ledger}")
    print(f"modal app:   {s.app_name(cfg)}   environment: {cfg['project'].get('modal_environment') or '(profile default)'}")
    print(f"volumes:     /mx={cfg['volumes']['mx']}  /data={cfg['volumes']['data']}  /hf={cfg['volumes']['hf']}")
    print(f"budget:      ${s.setting(cfg, 'budget_usd'):.2f}; committed ${core.committed_usd(s):.2f}")
    return 0


def cmd_setup(a) -> int:
    from . import remote

    cfg = core.load_config()
    for k in ("mx", "data", "hf"):
        remote.volume(cfg, k, create=True).hydrate()
        print(f"volume {cfg['volumes'][k]}: ok")
    s = _study(a)
    st = remote.ensure_deployed(cfg, s, quiet=True)
    print(f"app {st['app']}: deployed (envs {st['envs']}, fingerprint {st['fingerprint']})")
    return cmd_doctor(a)


def cmd_deploy(a) -> int:
    from . import remote

    cfg = core.load_config()
    s = _study(a)
    st = remote.ensure_deployed(cfg, s, need_env=a.env, force=a.force)
    print(f"app {st['app']}: envs {st['envs']}, fingerprint {st['fingerprint']}, deployed {st['deployed']}")
    return 0


def cmd_doctor(a) -> int:
    from . import remote

    cfg = core.load_config()
    ok = True

    def line(tag: str, good: bool, msg: str) -> None:
        nonlocal ok
        ok = ok and good
        print(f"{'ok ' if good else 'BAD'} {tag:10} {msg}")

    p = subprocess.run(["modal", "profile", "current"], capture_output=True, text=True)
    line("modal:", p.returncode == 0, f"profile {p.stdout.strip() or p.stderr.strip()[:80]}")
    for k in ("mx", "data", "hf"):
        try:
            remote.volume(cfg, k).hydrate()
            line("volume:", True, cfg["volumes"][k])
        except Exception as e:
            line("volume:", False, f"{cfg['volumes'][k]} missing ({type(e).__name__}); run `mx setup`")
    r = remote.rates()
    line("rates:", bool(r), "from Modal" if r else "Modal call failed; using the fallback price table")
    dirty = core.dirty_paths()
    line("git:", True, f"HEAD {core.git('rev-parse', '--short', 'HEAD')} on {core.git('branch', '--show-current')}"
         + (f"; {len(dirty)} uncommitted code path(s): submit will refuse" if dirty else "; code tree clean"))
    try:
        s = _study(a)
    except MxError as e:
        line("study:", False, str(e))
        return 1
    line("study:", True, f"{s.id} ({'FROZEN' if s.frozen else 'active'})")
    st = remote.deployed_envs(s)
    line("app:", bool(st), f"{s.app_name(cfg)} envs {st}" if st else f"{s.app_name(cfg)} not deployed; run `mx setup`")
    b, c = s.setting(cfg, "budget_usd"), core.committed_usd(s)
    line("budget:", c <= b, f"${c:.2f} committed of ${b:.2f}")
    return 0 if ok else 1


# ---------------------------------------------------------------------------------------------
def _refresh(cfg: dict, study: Study, rows: list[dict] | None = None) -> list[dict]:
    """Ask Modal about every run that has no terminal state yet. Terminal states never change,
    so they are recorded in the ledger; a state that can still change is never stored."""
    from . import remote

    out = []
    for r in rows if rows is not None else core.submissions(study):
        if r.get("bad") or r.get("state") in core.TERMINAL:
            out.append(r)
            continue
        r = dict(r)
        st = remote.poll(r["jobid"])
        if st["state"] == "SPAWNED":                      # a gate finished: follow its child
            core.ledger_append(study, {"event": "resolved", "seq": r["seq"], "jobid": st["spawned"],
                                       "gate_id": r["jobid"], "gate": False})
            r.update(jobid=st["spawned"], gate=False)
            st = remote.poll(r["jobid"])
        if st["state"] == "UNKNOWN":                      # Modal not reachable: show it, record nothing
            r["live"] = "UNKNOWN"
        elif st["state"] == "ACTIVE":
            if r.get("gate"):
                r["live"] = "WAITING"
            else:
                acct = remote.run_account(cfg, study, r)
                atts = (acct or {}).get("attempts", [])
                mine = [x for x in atts if x.get("call_id") == r["jobid"]]
                r["live"] = "RUNNING" if mine else "PENDING"
                if mine:
                    r["live_attempt"] = mine[-1]["n"]
                    r["live_s"] = sum(x.get("seconds", 0) for x in mine[:-1]) + (time.time() - mine[-1]["start"])
        else:
            acct = remote.run_account(cfg, study, r) or {}
            used = st.get("used_s", acct.get("used_s"))
            if used is None and acct.get("attempts"):     # the run died before it wrote its total
                used = round(sum(x.get("seconds", 0.0) for x in acct["attempts"]), 1)
            if used is None and r.get("gate"):
                used = 0.0
            ev = {"event": "final", "seq": r["seq"], "state": st["state"], "status": st.get("status"),
                  "used_s": used, "attempts": len(acct.get("attempts", [])) or st.get("attempt"),
                  "detail": st.get("detail"), "ended": core.now_iso()}
            core.ledger_append(study, ev)
            r.update({k: v for k, v in ev.items() if k not in ("event", "seq")})
        out.append(r)
    return out


def cmd_submit(a) -> int:
    from . import remote

    cfg = core.load_config()
    study = _study(a)
    if study.frozen:
        raise MxError(f"study {study.id} is frozen; start a new study with `mx new`")
    expid = a.expid
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", expid):
        raise MxError("expid: lower-case letters, digits, '.', '_' and '-' only")
    recipe_path = study.art / "exp" / f"{expid}.sh"
    if not recipe_path.exists() and (core.HARNESS / "selftest" / f"{expid}.sh").exists():
        recipe_path = core.HARNESS / "selftest" / f"{expid}.sh"       # the harness self-tests
    if not recipe_path.exists():
        raise MxError(f"no recipe {recipe_path}")
    recipe = recipe_path.read_text()
    res = core.parse_header(recipe, cfg)
    deps = sorted(set(res["after"]) | set(x for x in (a.after or "").split(",") if x))
    dirty = core.dirty_paths()
    if dirty:
        raise MxError("uncommitted code; commit first (records under research/ never block):\n  "
                      + "\n  ".join(dirty[:20]))
    sha = core.git("rev-parse", "HEAD")
    expsha = core.sha256_text(recipe)
    key = f"{sha[:7]}-{expsha[:7]}"

    rows = _refresh(cfg, study)
    same = [r for r in rows if r.get("expid") == expid]
    live = [r for r in same if r.get("state") not in core.TERMINAL]
    if live and not a.replace:
        raise MxError(f"{expid} is still active (job {live[-1]['jobid']}); use --replace to cancel it first")
    for r in live:
        remote.cancel(r["jobid"])
        print(f"cancelled {r['jobid']}")
    prior = [r for r in same if r.get("key", "").startswith(key)]
    if prior and not (a.rerun or a.fresh):
        raise MxError(f"{expid} already ran at this commit and recipe (state {prior[-1].get('state', 'active')}).\n"
                      "  --rerun  same run directory: finished phases are skipped\n"
                      "  --fresh  new run directory: everything runs again")
    if a.fresh and prior:
        key = f"{key}-r{len(prior) + 1}"

    rate = core.hourly_rate(res, remote.rates())
    worst = res["time_s"] / 3600 * rate
    budget, committed = study.setting(cfg, "budget_usd"), core.committed_usd(study)
    if committed + worst > budget and not a.over_budget:
        raise MxError(f"budget: this run can cost ${worst:.2f} ({_fmt_s(res['time_s'])} at ${rate:.3f}/h); "
                      f"${committed:.2f} of ${budget:.2f} is already committed. Shorten time=, harvest finished "
                      "runs, or ask the owner (then --over-budget).")
    if res["gpu"]:
        active_gpu = [r for r in rows if r.get("gpu") and r.get("state") not in core.TERMINAL and r.get("expid") != expid]
        cap = study.setting(cfg, "max_active_gpu_runs")
        if len(active_gpu) >= cap:
            raise MxError(f"{len(active_gpu)} GPU runs are active; the study limit is {cap}")

    parents = []
    for d in deps:
        prow = core.latest(study, d)
        parents.append(prow["jobid"])
    if cfg["project"].get("push_on_submit"):
        core.git("push", "origin", core.git("branch", "--show-current"))
    t_dep = time.time()
    remote.ensure_deployed(cfg, study, need_env=res["env"], quiet=True)
    if time.time() - t_dep > 20:
        print(f"deployed app {study.app_name(cfg)} (image build or first deploy: {time.time() - t_dep:.0f} s)")
    fresh_code = remote.upload_code(cfg, sha)
    spec = {"study": study.id, "expid": expid, "sha": sha, "expsha": expsha, "key": key,
            "time_s": res["time_s"], "max_attempts": res["max_attempts"],
            "job_sh": core.build_job_script(recipe), "env": {}}
    jobid = remote.spawn(cfg, study, res, spec, parents)
    seq = max([r.get("seq", 0) for r in rows if not r.get("bad")], default=0) + 1
    core.ledger_append(study, {
        "seq": seq, "expid": expid, "jobid": jobid, "gate": bool(parents), "deps": deps, "sha": sha,
        "expsha": expsha, "key": key, "app": study.app_name(cfg), "env": res["env"], "gpu": res["gpu"],
        "gpu_count": res["gpu_count"], "cpu": res["cpu"], "memory_mib": res["memory_mib"],
        "time_s": res["time_s"], "max_attempts": res["max_attempts"], "rate_usd_h": rate,
        "submitted": core.now_iso()})
    hw = f"{res['gpu']}x{res['gpu_count']}" if res["gpu"] else "cpu"
    print(f"submitted {expid} job {jobid} sha {sha[:7]} recipe {expsha[:7]} env {res['env']} {hw} "
          f"time {_fmt_s(res['time_s'])} worst-case ${worst:.2f}"
          + (f" after {','.join(deps)}" if deps else "") + ("" if fresh_code else " (code already on the Volume)"))
    return 0


def _state_of(r: dict) -> str:
    if r.get("bad"):
        return "BADLEDGER"
    return r.get("state") or r.get("live") or "?"


def cmd_status(a) -> int:
    cfg = core.load_config()
    study = _study(a)
    before = {r["seq"]: r.get("state") for r in core.submissions(study) if not r.get("bad")}
    rows = _refresh(cfg, study)
    if a.changed:
        rows = [r for r in rows if not r.get("bad") and (r.get("state") != before.get(r["seq"]) or r.get("state") not in core.TERMINAL)]
    if not rows:
        print("nothing to report" if a.changed else "no submissions yet")
        return 0
    print(f"{'expid':34} {'state':10} {'att':>3} {'used':>8} {'limit':>8} {'hw':8} {'sha':7} {'hv':2} job")
    for r in rows:
        if r.get("bad"):
            print(f"{r['expid']:34} BADLEDGER")
            continue
        used = r.get("used_s") if r.get("state") in core.TERMINAL else r.get("live_s")
        hw = (r["gpu"] + (f"x{r['gpu_count']}" if r["gpu_count"] > 1 else "")) if r.get("gpu") else "cpu"
        st = _state_of(r) + (f"({r['status']})" if r.get("state") == "FAILED" and r.get("status") not in (None, 0) else "")
        print(f"{r['expid']:34} {st:10} {str(r.get('attempts') or r.get('live_attempt') or '-'):>3} "
              f"{_fmt_s(used):>8} {_fmt_s(r['time_s']):>8} {hw:8} {r['sha'][:7]} "
              f"{'y' if r.get('harvested') else '-':2} {r['jobid']}")
    return 0


def cmd_logs(a) -> int:
    from . import remote

    cfg = core.load_config()
    study = _study(a)
    row = core.latest(study, a.expid)
    raw = remote.read_file(cfg, remote.log_path(study, row))
    if raw is None:
        print(f"no log yet for {a.expid} (job {row['jobid']}); the run may still be pending. "
              f"Fallback: modal app logs {row['app']}")
        return 1
    lines = raw.decode(errors="replace").splitlines()
    print("\n".join(lines[-a.n:]))
    return 0


def cmd_peek(a) -> int:
    """Look into the results directory of a run on the Volume, also while it is running."""
    from . import remote

    cfg = core.load_config()
    study = _study(a)
    row = core.latest(study, a.expid)
    prefix = f"results/{study.id}/{row['expid']}/{row['key']}"
    if not a.file:
        try:
            entries = remote.volume(cfg, "mx").listdir(prefix, recursive=True)
        except Exception:
            entries = []
        if not entries:
            print(f"nothing yet under {prefix}")
            return 1
        for e in sorted(entries, key=lambda e: e.path):
            if e.type.name == "FILE":
                print(f"{e.size / 1024:>9.1f} KB  {e.path[len(prefix):].lstrip('/')}")
        return 0
    raw = remote.read_file(cfg, f"{prefix}/{a.file}")
    if raw is None:
        print(f"no file {a.file} in {prefix}")
        return 1
    print("\n".join(raw.decode(errors="replace").splitlines()[-a.n:]))
    return 0


def cmd_cancel(a) -> int:
    from . import remote

    cfg = core.load_config()
    study = _study(a)
    row = [r for r in _refresh(cfg, study) if r.get("expid") == a.expid][-1:]
    if not row:
        raise MxError(f"no ledger row for {a.expid}")
    if row[0].get("state") in core.TERMINAL:
        print(f"{a.expid} already ended: {row[0]['state']}")
        return 0
    remote.cancel(row[0]["jobid"])
    print(f"cancel sent to {row[0]['jobid']}; `mx status` shows the final state")
    return 0


def cmd_harvest(a) -> int:
    from . import remote

    cfg = core.load_config()
    study = _study(a)
    rows = [r for r in _refresh(cfg, study) if not r.get("bad")]
    n = 0
    for r in rows:
        if r.get("state") not in core.TERMINAL or r.get("harvested"):
            continue
        if a.expid and r["expid"] != a.expid:
            continue
        dest = study.art / "results" / r["expid"]
        mark = dest / ".harvested"
        if mark.exists():                                   # an earlier run of the same expid
            old = json.loads(mark.read_text())
            if old.get("key") != r["key"]:
                dest.rename(dest.with_name(f"{r['expid']}@{old.get('key', 'old')}"))
        info = remote.fetch_results(cfg, study, r, dest, study.setting(cfg, "harvest_max_kb"))
        raw = remote.read_file(cfg, remote.log_path(study, r))
        if raw is not None:
            (dest / "tail.log").write_text("\n".join(raw.decode(errors="replace").splitlines()[-200:]) + "\n")
        mark.write_text(json.dumps({"jobid": r["jobid"], "key": r["key"], "seq": r["seq"], "at": core.now_iso()}))
        core.ledger_append(study, {"event": "harvested", "seq": r["seq"], "harvested": core.now_iso(), "harvest_kb": info["kb"]})
        cost = (r.get("used_s") or 0) / 3600 * r["rate_usd_h"]
        skipped = f"; SKIPPED over the cap: {[s['file'] for s in info['skipped']]}" if info["skipped"] else ""
        line = (f"- {core.now_iso()[:10]} harvested `{r['expid']}` job `{r['jobid']}` sha `{r['sha'][:7]}` "
                f"recipe `{r['expsha'][:7]}` state {r['state']} used {_fmt_s(r.get('used_s'))} "
                f"(est. ${cost:.3f}) -> `artifacts/results/{r['expid']}/` ({len(info['files'])} files, {info['kb']} KB{skipped})")
        with open(study.art / "FINDINGS.md", "a") as f:
            f.write(line + "\n")
        print(line[2:])
        n += 1
    if not n:
        print("nothing to harvest")
    return 0


def cmd_cost(a) -> int:
    from . import remote

    cfg = core.load_config()
    study = _study(a)
    rows = [r for r in _refresh(cfg, study) if not r.get("bad")]
    est = worst = 0.0
    print(f"{'expid':34} {'state':10} {'used':>8} {'$/h':>7} {'est $':>8}")
    for r in rows:
        done = r.get("state") in core.TERMINAL
        used = r.get("used_s") if done else r.get("live_s")
        c = (used or 0) / 3600 * r["rate_usd_h"]
        est += c
        worst += c if done else r["time_s"] / 3600 * r["rate_usd_h"]
        print(f"{r['expid']:34} {_state_of(r):10} {_fmt_s(used):>8} {r['rate_usd_h']:>7.3f} {c:>8.3f}")
    b = study.setting(cfg, "budget_usd")
    print(f"\nestimated so far ${est:.3f}; committed (active runs at their full limit) ${worst:.3f}; budget ${b:.2f}")
    print("The estimate is run time x list price of the requested resources. It leaves out container "
          "start-up, image builds and storage.")
    if a.metered:
        m = remote.metered(cfg, study)
        if "error" in m:
            print(f"Modal metered cost: not available ({m['error']})")
        else:
            print(f"Modal metered cost, this month: this study ${m['study_usd']:.4f}; workspace ${m['workspace_usd']:.4f} "
                  "(Modal's own numbers; they lag by up to an hour)")
    return 0


def cmd_watch(a) -> int:
    """Poll without the model. Print one line per event and exit when there is something to judge."""
    cfg = core.load_config()
    study = _study(a)
    seen_path = study.art / ".mx" / "watch-seen.json"
    seen_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        seen = set(json.loads(seen_path.read_text()))
    except (FileNotFoundError, json.JSONDecodeError):
        seen = set()
    sup = re.compile(a.suppress_done) if a.suppress_done else None
    groups = []
    for g in a.when_complete or []:
        rx, n, label = g.rsplit(":", 2)
        groups.append((re.compile(rx), int(n), label))
    t0 = time.time()
    while True:
        rows = [r for r in _refresh(cfg, study) if not r.get("bad")]
        events = []
        for r in rows:
            if r.get("state") in core.TERMINAL and r["seq"] not in seen:
                seen.add(r["seq"])
                if r["state"] == "COMPLETED" and sup and sup.search(r["expid"]):
                    continue
                events.append(f"{r['state']} {r['expid']} job {r['jobid']} used {_fmt_s(r.get('used_s'))}"
                              + (f" status {r['status']}" if r.get("status") else "")
                              + (f" ({r['detail']})" if r.get("detail") else ""))
        newest = {r["expid"]: r for r in rows}                 # the latest submission of each expid
        for rx, n, label in groups:
            done = {e for e, r in newest.items() if rx.search(e) and r.get("state") == "COMPLETED"}
            tag = f"group:{label}"
            if len(done) >= n and tag not in seen:
                seen.add(tag)
                events.append(f"GROUP-COMPLETE {label}: {len(done)} runs matching /{rx.pattern}/ completed")
        seen_path.write_text(json.dumps(sorted(seen, key=str)))
        active = [r for r in rows if r.get("state") not in core.TERMINAL]
        if events:
            print("\n".join(events))
            print(f"({len(active)} still active) -> wake the orchestrator")
            return 0
        if not active:
            print("no active runs")
            return 0
        if a.once:
            print(f"no event; {len(active)} active")
            return 0
        if a.timeout and time.time() - t0 > a.timeout:
            print(f"watch timeout after {a.timeout} s; {len(active)} active")
            return 0
        time.sleep(a.interval)


def cmd_freeze(a) -> int:
    cfg = core.load_config()
    study = _study(a)
    active = [r for r in _refresh(cfg, study) if not r.get("bad") and r.get("state") not in core.TERMINAL]
    if active:
        raise MxError(f"{len(active)} runs are still active; cancel or wait first")
    core.set_status(study, "frozen")
    print(f"{study.id} is frozen: mx refuses new submissions. To free Modal resources: "
          f"`modal app stop -y {study.app_name(cfg)}`")
    return 0


# ---------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mx", add_help=False)
    ap.add_argument("--study")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("help")
    sub.add_parser("studies")
    p = sub.add_parser("new"); p.add_argument("label"); p.add_argument("--budget", type=float); p.add_argument("--number", type=int)
    for name in ("paths", "setup", "doctor", "freeze"):
        sub.add_parser(name)
    p = sub.add_parser("deploy"); p.add_argument("--force", action="store_true"); p.add_argument("--env")
    p = sub.add_parser("submit"); p.add_argument("expid"); p.add_argument("--after")
    for f in ("replace", "rerun", "fresh", "over-budget"):
        p.add_argument(f"--{f}", action="store_true")
    p = sub.add_parser("status"); p.add_argument("--changed", action="store_true")
    p = sub.add_parser("logs"); p.add_argument("expid"); p.add_argument("n", nargs="?", type=int, default=60)
    p = sub.add_parser("cancel"); p.add_argument("expid")
    p = sub.add_parser("peek"); p.add_argument("expid"); p.add_argument("file", nargs="?")
    p.add_argument("n", nargs="?", type=int, default=20)
    p = sub.add_parser("harvest"); p.add_argument("expid", nargs="?")
    p = sub.add_parser("cost"); p.add_argument("--metered", action="store_true")
    p = sub.add_parser("watch"); p.add_argument("--once", action="store_true")
    p.add_argument("--interval", type=int, default=60); p.add_argument("--timeout", type=int, default=0)
    p.add_argument("--suppress-done"); p.add_argument("--when-complete", action="append")
    for sp in sub.choices.values():
        sp.add_argument("--study", default=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.cmd in (None, "help"):
        print(HELP)
        return 0
    try:
        return globals()[f"cmd_{a.cmd}"](a)
    except MxError as e:
        print(f"mx: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
