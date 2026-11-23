"""Offline tests of the harness: no Modal call, no network. Run: bin/mx-test

They cover the parts whose failure would silently spend money or corrupt records: recipe
parsing, the price and budget arithmetic, study creation and resolution, the ledger, code
pinning, and the in-container runner (executed here against temporary directories).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HARNESS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HARNESS))

from mx import core, runner  # noqa: E402

CFG = core.load_config(HARNESS.parent)


def scratch_repo(td: str) -> Path:
    """A git repository with mx.toml, one code file and the unpinned folders."""
    repo = Path(td) / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "research").mkdir()
    (repo / "mx.toml").write_text((HARNESS.parent / "mx.toml").read_text())
    (repo / "src" / "hello.py").write_text("print('hello')\n")
    run = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)
    run("init", "-q")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    run("add", "-A")
    run("commit", "-qm", "init")
    return repo


class Header(unittest.TestCase):
    def test_defaults(self):
        r = core.parse_header("echo hi\n", CFG)
        self.assertIsNone(r["gpu"])
        self.assertEqual(r["time_s"], core.parse_time(CFG["defaults"]["time"]))
        self.assertEqual(r["env"], "base")

    def test_full(self):
        r = core.parse_header("#EXP gpu=l40s:2 cpu=8 mem=64G time=1-02:00:00 env=grpo after=a,b attempts=2\n", CFG)
        self.assertEqual((r["gpu"], r["gpu_count"], r["cpu"], r["memory_mib"]), ("L40S", 2, 8.0, 65536))
        self.assertEqual(r["time_s"], 26 * 3600)
        self.assertEqual((r["after"], r["max_attempts"], r["env"]), (["a", "b"], 2, "grpo"))

    def test_rejects_unknown(self):
        for bad in ("#EXP gpus=1", "#EXP gpu=V100", "#EXP time=90m", "#EXP mem=lots", "#EXP gpu"):
            with self.assertRaises(core.MxError, msg=bad):
                core.parse_header(bad + "\n", CFG)

    def test_time(self):
        self.assertEqual(core.parse_time("00:10:00"), 600)
        self.assertEqual(core.parse_time("2-00:00:30"), 172830)
        self.assertEqual(core.parse_time("45"), 45)


class Cost(unittest.TestCase):
    def test_rate(self):
        res = core.parse_header("#EXP gpu=L40S cpu=8 mem=65536\n", CFG)
        want = 1.95 + 8 * 0.0473 + 64 * 0.008
        self.assertAlmostEqual(core.hourly_rate(res, {}), want, places=4)
        # live rates from Modal override the fallback table
        self.assertAlmostEqual(core.hourly_rate(res, {"gpu_hour_cost_l40s": "2.95"}), want + 1.0, places=4)

    def test_every_gpu_has_a_price(self):
        for g, key in core.GPU_RATE_KEY.items():
            self.assertIn(key, core.FALLBACK_RATES, g)

    def test_committed(self):
        with tempfile.TemporaryDirectory() as td:
            s = core.Study("Nov-21-2026-00-t-modal-x", Path(td))
            base = {"expid": "a", "jobid": "fc-1", "time_s": 3600, "rate_usd_h": 2.0}
            core.ledger_append(s, {**base, "seq": 1})                    # active: worst case 2.00
            core.ledger_append(s, {**base, "seq": 2, "expid": "b"})
            core.ledger_append(s, {"event": "final", "seq": 2, "state": "COMPLETED", "used_s": 900})  # 0.50
            self.assertAlmostEqual(core.committed_usd(s), 2.5)
            self.assertEqual(core.latest(s, "b")["state"], "COMPLETED")
            with open(s.ledger, "a") as f:
                f.write("{not json\n")
            self.assertTrue(core.submissions(s)[-1]["bad"])


class Studies(unittest.TestCase):
    def test_new_and_resolve(self):
        with tempfile.TemporaryDirectory() as td:
            repo = scratch_repo(td)
            s = core.new_study("clip-controls", repo=repo, today=dt.date(2026, 11, 21))
            self.assertEqual(s.id, "Nov-21-2026-00-vineeth-modal-clip-controls")
            self.assertEqual(s.short, "nov21-00")
            self.assertEqual(s.app_name(CFG), "qis-nov21-00")
            for f in ("PROJECT.md", "STATE.md", "CHECKLIST.md", "DECISIONS.md", "FINDINGS.md",
                      "IMPLEMENTATION-LOG.md", "FAMILIES.md", "study.toml", "project-instructions.md"):
                text = (s.art / f).read_text()
                self.assertNotIn("{{", text, f)
            self.assertTrue((s.reports / "README.md").exists())
            self.assertTrue((s.art / "exp").is_dir())
            s2 = core.new_study("second", repo=repo, today=dt.date(2026, 11, 22))
            self.assertIn("-01-", s2.id)
            with self.assertRaises(core.MxError):
                core.new_study("Bad Label", repo=repo)
            # resolution: explicit, cwd, ambiguity
            self.assertEqual(core.resolve_study(s.id, repo=repo).id, s.id)
            self.assertEqual(core.resolve_study("nov22-01", repo=repo).id, s2.id)
            self.assertEqual(core.resolve_study(None, repo=repo, cwd=s2.art / "exp").id, s2.id)
            os.environ.pop("MX_STUDY", None)
            with self.assertRaises(core.MxError):
                core.resolve_study(None, repo=repo, cwd=repo)
            core.set_status(s, "frozen")           # the template line carries a trailing comment
            self.assertTrue(core.list_studies(repo)[0].frozen)
            self.assertEqual((s.art / "study.toml").read_text().count("status ="), 1)
            self.assertEqual(core.resolve_study(None, repo=repo, cwd=repo).id, s2.id)   # the only active one


class Pinning(unittest.TestCase):
    def test_dirty_and_tarball(self):
        with tempfile.TemporaryDirectory() as td:
            repo = scratch_repo(td)
            self.assertEqual(core.dirty_paths(repo), [])
            (repo / "research" / "notes.md").write_text("records never block\n")
            self.assertEqual(core.dirty_paths(repo), [])
            (repo / "src" / "new.py").write_text("x = 1\n")
            self.assertEqual(core.dirty_paths(repo), ["src/new.py"])
            subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-qm", "more"], cwd=repo, check=True)
            # a MODIFIED tracked record is the first porcelain line (" M research/..."): still ignored
            (repo / "research" / "notes.md").write_text("changed\n")
            self.assertEqual(core.dirty_paths(repo), [])
            (repo / "mx.toml").write_text((repo / "mx.toml").read_text() + "\n")
            self.assertEqual(core.dirty_paths(repo), ["mx.toml"])
            subprocess.run(["git", "checkout", "-q", "mx.toml"], cwd=repo, check=True)
            sha = core.git("rev-parse", "HEAD", repo=repo)
            tar = core.code_tarball(sha, Path(td) / "c.tar.gz", repo=repo)
            names = subprocess.run(["tar", "-tzf", str(tar)], capture_output=True, text=True).stdout.split()
            self.assertIn("src/new.py", names)
            self.assertFalse([n for n in names if n.startswith("research")], names)


def make_spec(td: Path, recipe: str, **over) -> tuple[dict, dict]:
    repo = scratch_repo(str(td))
    sha = core.git("rev-parse", "HEAD", repo=repo)
    roots = {k: str(td / k) for k in ("mx", "data", "hf", "code")}
    for v in roots.values():
        Path(v).mkdir(exist_ok=True)
    (Path(roots["mx"]) / "code").mkdir(exist_ok=True)
    core.code_tarball(sha, Path(roots["mx"]) / "code" / f"{sha}.tar.gz", repo=repo)
    spec = {"study": "S", "expid": "e1", "sha": sha, "expsha": core.sha256_text(recipe), "key": "k",
            "time_s": 60, "max_attempts": 3, "job_sh": core.build_job_script(recipe), "env": {}}
    spec.update(over)
    return spec, roots


class Runner(unittest.TestCase):
    def test_phases_skip_fail_and_account(self):
        recipe = (
            'phase one "test -f $MX_RUNDIR/one" "python3 src/hello.py > $MX_RESULTS/out.txt; touch $MX_RUNDIR/one"\n'
            'phase two "test -f $MX_RUNDIR/two" "test -f $MX_RUNDIR/allow; touch $MX_RUNDIR/two"\n')
        with tempfile.TemporaryDirectory() as td:
            spec, roots = make_spec(Path(td), recipe)
            r1 = runner.run(spec, roots)
            self.assertEqual((r1["state"], r1["status"], r1["attempt"]), ("FAILED", 1, 1))
            res = Path(roots["mx"]) / "results" / "S" / "e1" / "k"
            self.assertEqual((res / "out.txt").read_text().strip(), "hello")     # ran the pinned code
            (Path(roots["mx"]) / "run" / "S" / "e1" / "k" / "allow").touch()
            r2 = runner.run(spec, roots)
            self.assertEqual((r2["state"], r2["attempt"]), ("COMPLETED", 2))
            log = (Path(roots["mx"]) / "out" / "S" / "e1-k.log").read_text()
            self.assertIn("PHASE two -- FAILED (status 1)", log)
            self.assertIn("PHASE one -- already complete, skipping", log)
            acct = json.loads((res / "mx-run.json").read_text())
            self.assertEqual([a["state"] for a in acct["attempts"]], ["FAILED", "COMPLETED"])
            self.assertTrue((res / "job.sh").exists())
            # attempt cap: the third call is allowed, the fourth is refused without running the recipe
            runner.run(spec, roots)
            r4 = runner.run(spec, roots)
            self.assertEqual((r4["state"], r4["status"]), ("FAILED", 75))

    def test_phase_fails_at_first_failing_command_and_on_unset_variable(self):
        with tempfile.TemporaryDirectory() as td:
            spec, roots = make_spec(Path(td), 'phase p "false" "false; echo reached > $MX_RESULTS/x"\n')
            self.assertEqual(runner.run(spec, roots)["state"], "FAILED")
            self.assertFalse((Path(roots["mx"]) / "results/S/e1/k/x").exists())
        with tempfile.TemporaryDirectory() as td:
            spec, roots = make_spec(Path(td), 'NOTEXPORTED=1\nphase p "false" "echo \\$NOTEXPORTED"\n')
            self.assertEqual(runner.run(spec, roots)["state"], "FAILED")

    def test_time_budget_stops_the_run(self):
        with tempfile.TemporaryDirectory() as td:
            spec, roots = make_spec(Path(td), 'phase slow "false" "sleep 120"\n', time_s=6)
            old = runner.GRACE_S
            runner.GRACE_S = 1
            try:
                r = runner.run(spec, roots)
            finally:
                runner.GRACE_S = old
            self.assertEqual((r["state"], r["status"]), ("TIMEOUT", 124))
            self.assertLess(r["used_s"], 30)
            # the budget is now spent: a restart must not run anything
            r2 = runner.run(spec, roots)
            self.assertEqual(r2["state"], "TIMEOUT")
            flag = Path(roots["mx"]) / "run/S/e1/k/.mx-preempt-notice"
            self.assertTrue(flag.exists())

    def test_missing_code(self):
        with tempfile.TemporaryDirectory() as td:
            spec, roots = make_spec(Path(td), "true\n")
            spec["sha"] = "0" * 40
            self.assertEqual(runner.run(spec, roots)["status"], 66)


class Templates(unittest.TestCase):
    def test_selftests_and_template_parse(self):
        for f in list((HARNESS / "selftest").glob("*.sh")) + [HARNESS / "templates" / "exp.sh"]:
            core.parse_header(f.read_text(), CFG)
            p = subprocess.run(["bash", "-n", str(f)], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, f"{f}: {p.stderr}")


class TestRunAccount(unittest.TestCase):
    def test_partial_file_is_none(self):
        """A run-account file read while the container writes it (NUL bytes) gives None, not a crash."""
        from mx import remote

        orig = remote.read_file
        try:
            for raw in (b'{"a": 1', b'{"x\x00\x00\x00', b"\x00\x00\x00\x00{"):
                remote.read_file = lambda *a, raw=raw, **k: raw
                self.assertIsNone(remote.run_account({}, None.__class__, {"expid": "e", "key": "k"})
                                  if False else remote.run_account({}, type("S", (), {"id": "s"}), {"expid": "e", "key": "k"}))
            remote.read_file = lambda *a, **k: b'{"ok": 1}'
            self.assertEqual(remote.run_account({}, type("S", (), {"id": "s"}), {"expid": "e", "key": "k"}), {"ok": 1})
        finally:
            remote.read_file = orig


if __name__ == "__main__":
    unittest.main(verbosity=2)
