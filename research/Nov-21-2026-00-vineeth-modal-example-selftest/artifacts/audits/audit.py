"""Audit of study Nov-21-2026-00: recompute every pass criterion from the harvested files and the ledger.
Run from the study folder: python artifacts/audits/audit.py > artifacts/audits/2026-11-21.md"""
import datetime as dt
import json
from pathlib import Path

A = Path(__file__).resolve().parent.parent
rows, by_seq = [], {}
for line in (A / "LEDGER.jsonl").read_text().splitlines():
    r = json.loads(line)
    if "event" in r:
        by_seq[r["seq"]].update({k: v for k, v in r.items() if k not in ("event", "seq")})
    else:
        by_seq[r["seq"]] = r
        rows.append(r)
J = lambda p: json.loads((A / "results" / p).read_text())
est = lambda t: dt.datetime.strptime(t, "%Y-%m-%dT%H:%M:%SZ") - dt.timedelta(hours=5)
latest = {r["expid"]: r for r in rows}
checks = []
def check(name, ok, evidence):
    checks.append((name, "verified" if ok else "FAILED", evidence))

pin = J("mx-smoke/pin.json")
check("mx-smoke pinned", pin["pinned"] and pin["sha"] == latest["mx-smoke"]["sha"],
      f"pinned={pin['pinned']}; sha in container {pin['sha'][:7]} = ledger {latest['mx-smoke']['sha'][:7]}")
check("unpinned folders absent", not {"research", "previous-phases", "context"} & set(pin["top_level"]),
      f"top level: {', '.join(x for x in pin['top_level'] if not x.startswith('.'))}")
ch = J("mx-smoke-dep/chain.json")
check("mx-smoke-dep after parent", ch["ran_after_parent"] and ch["same_sha"],
      f"child started {ch['child_start'] - ch['parent_done']} s after the parent's marker")
rs = J("mx-smoke-resume/resume.json")
acct = J("mx-smoke-resume/mx-run.json")
check("mx-smoke-resume restarted", rs == {"attempt": 2, "first_phase_ran_in_attempt": 1, "resumed": True},
      f"attempt states {[a['state'] for a in acct['attempts']]}; used {acct['used_s']} s")
gpu = J("mx-smoke-gpu/gpu.json")
check("mx-smoke-gpu idle GPU", gpu["idle"], f"{gpu['gpu']}, {gpu['memory_used']} of {gpu['memory_total']} in use")
v = J("env-grpo-import/versions.json")
check("grpo image versions", (v["vllm"], v["torch"].split("+")[0], v["transformers"]) == ("0.31.0", "2.13.0", "5.10.4"),
      f"vllm {v['vllm']}, torch {v['torch']}, transformers {v['transformers']}, python {v['python']}")
ts = [r for r in rows if r["expid"] == "t-sleep"]
check("t-sleep cancelled twice", [r["state"] for r in ts] == ["CANCELLED", "CANCELLED"],
      f"used {[r.get('used_s') for r in ts]} s")
check("t-budget never submitted", "t-budget" not in latest, "no ledger row for t-budget")
check("every run terminal and harvested", all(r.get("state") and r.get("harvested") for r in rows),
      f"{len(rows)} submissions")
cost = sum((r.get("used_s") or 0) / 3600 * r["rate_usd_h"] for r in rows)

print("# Audit — 2026-11-21 — study `Nov-21-2026-00-vineeth-modal-example-selftest`\n")
print("Purpose: recompute every pass criterion of PROJECT.md §4 from the harvested files and the ledger, without")
print("the harness's own status code. Script: `artifacts/audits/audit.py`. This file is its output.\n")
print("| # | Check | Result | Evidence |\n|---|---|---|---|")
for i, (n, res, ev) in enumerate(checks, 1):
    print(f"| {i} | {n} | {res} | {ev} |")
print(f"\n{sum(c[1] == 'verified' for c in checks)} of {len(checks)} checks verified.\n")
print("## Run table (from `LEDGER.jsonl`)\n")
print("| seq | expid | submitted (EST) | commit | hardware | state | attempts | used (s) | call ID |\n|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['seq']} | `{r['expid']}` | {est(r['submitted']):%H:%M:%S} | `{r['sha'][:7]}` | {r['gpu'] or 'cpu'} | "
          f"{r['state']} | {r.get('attempts') or '-'} | {r.get('used_s') if r.get('used_s') is not None else 'unknown'} | `{r['jobid']}` |")
print(f"\nEstimated cost from the ledger (used seconds × hourly rate): {cost:.4f} USD over {len(rows)} submissions.")
print("\nNot audited here: the metered cost (read from Modal with `mx cost --metered`; see FINDINGS F8).")
