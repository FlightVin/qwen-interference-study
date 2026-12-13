"""Local-first checkpoint storage (owner A5): a checkpoint saved on node-local disk, copied to NFS and resumed from
the copy on another node gives the same trajectory as an uninterrupted run; the resume choice, the atomic copy, the
NFS reservations and the planned-stop rule behave as specified."""

import json
import os
import random
import shutil
import time
from datetime import datetime

import pytest
import torch

from boi import ckptstore as CS
from test_trainer import RULES, answers, make, one_step
from test_separate import batches, grads, make_sep, small_clip  # noqa: F401  (fixture)


@pytest.mark.parametrize("rule,lr", RULES)
def test_resume_from_nfs_copy_equals_uninterrupted(rule, lr, tmp_path):
    from boi.run import load_ckpt, save_ckpt
    rng = random.Random(11)
    bs = [([answers(rng), answers(rng)], [answers(rng), answers(rng)]) for _ in range(6)]
    a = make(rule, lr, mixed=True)
    for mp, pz in bs:
        one_step(a, mp, pz)
    b = make(rule, lr, mixed=True)
    for mp, pz in bs[:3]:
        one_step(b, mp, pz)
    node1, nfs, node2 = tmp_path / "node1" / "run", tmp_path / "nfs" / "run", tmp_path / "node2" / "run"
    save_ckpt(node1, b, 3, {})
    CS.copy_ckpt(node1, nfs, separate=False)
    base, rnd, rec = CS.choose_resume(node2, nfs, separate=False)      # the run restarts on another node
    assert base == nfs and rnd == 3 and rec["chosen"] == "nfs" and rec["local"] is None
    c = make(rule, lr, mixed=True, seed=123)
    load_ckpt(base, c)
    for mp, pz in bs[3:]:
        one_step(c, mp, pz)
    for p, q in zip(a.params, c.params):
        assert torch.equal(p, q)


@pytest.mark.parametrize("rule,lr", [r for r in RULES if r[0] in ("adam", "soap")])
def test_separate_state_resume_from_nfs_copy(rule, lr, tmp_path, small_clip):
    from boi.run import load_ckpt, save_ckpt
    bs = batches(21, 8)
    a = make_sep(rule, lr)
    for mp, pz in bs:
        grads(a, mp, pz)
        a.apply(replay=False)
    b = make_sep(rule, lr, resident=False)
    for mp, pz in bs[:4]:
        grads(b, mp, pz)
        b.apply(replay=False)
    save_ckpt(tmp_path / "local", b, 4, {})
    CS.copy_ckpt(tmp_path / "local", tmp_path / "nfs", separate=True)
    assert CS.ckpt_round(tmp_path / "nfs", separate=True) == 4
    c = make_sep(rule, lr, seed=123, resident=False)
    load_ckpt(tmp_path / "nfs", c)
    for mp, pz in bs[4:]:
        grads(c, mp, pz)
        c.apply(replay=False)
    for p, q in zip(a.params, c.params):
        assert torch.equal(p, q)


def _fake_ckpt(base, rnd, separate=False, payload=b"x"):
    d = base / "ckpt"
    d.mkdir(parents=True, exist_ok=True)
    for f in CS.ckpt_files(separate):
        if f != "meta.json":
            (d / f).write_bytes(payload * (rnd + 1))
    (d / "meta.json").write_text(json.dumps({"round": rnd}))


def test_choose_resume_highest_round_tie_local(tmp_path):
    loc, nfs = tmp_path / "loc", tmp_path / "nfs"
    assert CS.choose_resume(loc, nfs, False)[0] is None
    _fake_ckpt(nfs, 32)
    assert CS.choose_resume(loc, nfs, False)[:2] == (nfs, 32)
    _fake_ckpt(loc, 16)
    assert CS.choose_resume(loc, nfs, False)[:2] == (nfs, 32)            # NFS newer
    _fake_ckpt(loc, 48)
    assert CS.choose_resume(loc, nfs, False)[:2] == (loc, 48)            # local newer
    shutil.rmtree(nfs / "ckpt")
    _fake_ckpt(nfs, 48)
    assert CS.choose_resume(loc, nfs, False)[2]["chosen"] == "local"     # tie -> local
    (loc / "ckpt" / "opt.pt").unlink()                                   # incomplete local copy is ignored
    assert CS.choose_resume(loc, nfs, False)[:2] == (nfs, 48)
    assert CS.choose_resume(None, nfs, False)[:2] == (nfs, 48)           # direct mode (no local root)


def test_separate_needs_extra_files(tmp_path):
    _fake_ckpt(tmp_path, 8, separate=False)
    assert CS.ckpt_round(tmp_path, separate=False) == 8
    assert CS.ckpt_round(tmp_path, separate=True) is None


def test_copy_is_atomic_and_keeps_old_on_failure(tmp_path, monkeypatch):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _fake_ckpt(dst, 16)
    _fake_ckpt(src, 32)
    real = shutil.copyfile
    calls = {"n": 0}

    def flaky(a, b, *k, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated NFS write error")
        return real(a, b, *k, **kw)
    monkeypatch.setattr(CS.shutil, "copyfile", flaky)
    with pytest.raises(OSError):
        CS.copy_ckpt(src, dst, separate=False)
    assert CS.ckpt_round(dst, False) == 16                                # old copy intact
    assert not list(dst.glob("ckpt.copy*")) and not (dst / "ckpt.old").exists()
    monkeypatch.setattr(CS.shutil, "copyfile", real)
    CS.copy_ckpt(src, dst, separate=False)
    assert CS.ckpt_round(dst, False) == 32
    assert (dst / "ckpt" / "opt.pt").read_bytes() == (src / "ckpt" / "opt.pt").read_bytes()
    assert not list(dst.glob("ckpt.copy*")) and not (dst / "ckpt.old").exists()
    with pytest.raises(RuntimeError):                                     # incomplete source is refused
        (src / "ckpt" / "diag.pt").unlink()
        CS.copy_ckpt(src, dst, separate=False)
    assert CS.ckpt_round(dst, False) == 32


def test_copy_retries_interrupted_system_call(tmp_path, monkeypatch):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _fake_ckpt(src, 8)
    real = shutil.copyfile
    calls = {"n": 0}

    def eintr_once(a, b, *k, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise InterruptedError(4, "Interrupted system call")
        return real(a, b, *k, **kw)
    monkeypatch.setattr(CS.shutil, "copyfile", eintr_once)
    monkeypatch.setattr(CS.time, "sleep", lambda s: None)
    CS.copy_ckpt(src, dst, separate=False)                                # one EINTR is absorbed
    assert CS.ckpt_round(dst, False) == 8
    assert (dst / "ckpt" / "opt.pt").read_bytes() == (src / "ckpt" / "opt.pt").read_bytes()

    def eintr_always(a, b, *k, **kw):
        raise InterruptedError(4, "Interrupted system call")
    _fake_ckpt(src, 16)
    monkeypatch.setattr(CS.shutil, "copyfile", eintr_always)
    with pytest.raises(InterruptedError):                                 # persistent EINTR still fails loudly
        CS.copy_ckpt(src, dst, separate=False)
    assert CS.ckpt_round(dst, False) == 8                                 # old copy intact
    assert not list(dst.glob("ckpt.copy*")) and not (dst / "ckpt.old").exists()


def test_reservations(tmp_path):
    res = tmp_path / "res"
    ok, others = CS.reserve_nfs(res, "A", need_gb=126, free_gb=200, existing_gb=0, reserve_gb=40)
    assert ok and others == 0
    ok, others = CS.reserve_nfs(res, "B", need_gb=60, free_gb=200, existing_gb=0, reserve_gb=40)
    assert not ok and others == 126                                       # 200 - 126 < 60 + 40
    ok, _ = CS.reserve_nfs(res, "A", need_gb=126, free_gb=200, existing_gb=0, reserve_gb=40)
    assert ok                                                             # own claim does not block itself
    CS.release_nfs(res, "A")
    assert CS.reserve_nfs(res, "B", need_gb=60, free_gb=200, existing_gb=0, reserve_gb=40)[0]
    old = json.loads((res / "B.json").read_text())
    old["time"] = time.time() - 7 * 3600                                  # stale claim (crashed run) expires
    (res / "B.json").write_text(json.dumps(old))
    assert CS.reserve_nfs(res, "C", need_gb=150, free_gb=200, existing_gb=0, reserve_gb=40)[0]


def test_stop_needed():
    now = 1_000_000.0
    assert not CS.stop_needed(now, None, 600, 0, 600, 1800)
    end = now + 4 * 3600
    assert not CS.stop_needed(now, end, round_s=1800, eval_s=0, copy_s=1260, margin_s=1800)    # 2700+1260+1800 < 14400
    assert CS.stop_needed(now, end, round_s=1800, eval_s=6000, copy_s=1260, margin_s=1800)     # + 9000 eval > 14400
    assert CS.stop_needed(now, now + 2000, round_s=1800, eval_s=0, copy_s=0, margin_s=0)     # 2000 < 1.5 * 1800
    assert not CS.stop_needed(now, now + 3000, round_s=1800, eval_s=0, copy_s=0, margin_s=0)


def _fake_ckpt_u(base, rnd, uuid, separate=False):
    _fake_ckpt(base, rnd, separate)
    (base / "ckpt" / "meta.json").write_text(json.dumps({"round": rnd, "uuid": uuid}))


def test_lineage_rejects_abandoned_branch(tmp_path):
    """Review scenario: node A saves r48 locally (NFS has r32), is preempted; node B resumes from NFS r32, saves r40 to
    NFS, crashes; the requeue lands on A. A's local r48 is off the live lineage and must not be used."""
    run = tmp_path / "nfs" / "run"
    run.mkdir(parents=True)
    for u, p, r in (("a16", "fresh", 16), ("a32", "a16", 32), ("a48", "a32", 48)):
        CS.lineage_append(run, {"uuid": u, "parent": p, "round": r, "event": "save"})
    CS.lineage_append(run, {"uuid": "a32", "parent": "a16", "round": 32, "event": "resume"})   # B resumes from r32
    CS.lineage_append(run, {"uuid": "b40", "parent": "a32", "round": 40, "event": "save"})
    chain = CS.lineage_chain(run)
    assert chain[:2] == ["b40", "a32"] and "a48" not in chain
    nodeA = tmp_path / "nodeA" / "run"
    _fake_ckpt_u(nodeA, 48, "a48")
    _fake_ckpt_u(run, 40, "b40")
    base, rnd, rec = CS.choose_resume(nodeA, run, False, chain)
    assert base == run and rnd == 40 and rec.get("local_off_lineage")
    shutil.rmtree(run / "ckpt")                     # B's checkpoint unavailable: A's r48 is still not acceptable
    assert CS.choose_resume(nodeA, run, False, chain)[0] is None


def test_lineage_fresh_start_orphans_old(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    CS.lineage_append(run, {"uuid": "x16", "parent": None, "round": 16, "event": "save"})
    CS.lineage_append(run, {"uuid": "fresh-1", "parent": None, "round": 0, "event": "fresh"})
    _fake_ckpt_u(run, 16, "x16")
    assert CS.lineage_chain(run) == ["fresh-1"]
    assert CS.choose_resume(None, run, False, CS.lineage_chain(run))[0] is None
    assert CS.lineage_chain(tmp_path / "none") == []


def test_lineage_saved_round_ignores_fresh_record(tmp_path):
    """GPU test 13 Dec: the first job was killed in round 1, before any save; its only lineage record was 'fresh'.
    The requeue must start fresh, not abort."""
    run = tmp_path / "run"
    run.mkdir()
    assert CS.lineage_saved_round(run, CS.lineage_chain(run)) == 0
    CS.lineage_append(run, {"uuid": "fresh-1", "parent": None, "round": 0, "event": "fresh"})
    assert CS.lineage_saved_round(run, CS.lineage_chain(run)) == 0       # killed before the first save
    CS.lineage_append(run, {"uuid": "s2", "parent": "fresh-1", "round": 2, "event": "save"})
    assert CS.lineage_saved_round(run, CS.lineage_chain(run)) == 2       # a real save: losing it must abort
    CS.lineage_append(run, {"uuid": "fresh-2", "parent": None, "round": 0, "event": "fresh"})
    assert CS.lineage_saved_round(run, CS.lineage_chain(run)) == 0       # an explicit fresh restart orphans r2


def test_recover_old_and_clean_partials(tmp_path):
    b = tmp_path / "run"
    _fake_ckpt(b, 16)
    os.replace(b / "ckpt", b / "ckpt.old")         # killed between the two renames of an atomic replace
    (b / "ckpt.tmp123").mkdir()
    (b / "ckpt.copy456").mkdir()
    assert CS.ckpt_round(b, False) is None
    assert CS.recover_old(b, False) and CS.ckpt_round(b, False) == 16 and not (b / "ckpt.old").exists()
    assert sorted(CS.clean_partials(b)) == ["ckpt.copy456", "ckpt.tmp123"]
    assert not CS.recover_old(b, False)            # nothing to do when ckpt is complete
    (b / "ckpt.old").mkdir()                       # incomplete ckpt.old is never restored
    shutil.rmtree(b / "ckpt")
    assert not CS.recover_old(b, False)


def test_parse_end_time():
    assert CS.parse_end_time("JobId=1 EndTime=Unknown Deadline=N/A") is None
    assert CS.parse_end_time("JobId=1 EndTime=garbage") is None
    assert CS.parse_end_time("no end here") is None
    t = CS.parse_end_time("RunTime=00:01:00 EndTime=2026-12-15T10:00:00 Deadline=N/A")
    assert t is not None and abs(t - datetime(2026, 12, 15, 10, 0, 0).timestamp()) < 1


def test_reservation_lock_blocks_concurrent_claims(tmp_path):
    res = tmp_path / "res"
    res.mkdir()
    (res / ".lock").write_text("other holder")    # another run holds the lock
    t0 = time.time()
    with pytest.raises(TimeoutError):
        with CS._Lock(res / ".lock", wait_s=3, stale_s=600):
            pass
    assert time.time() - t0 >= 3
    os.utime(res / ".lock", (time.time() - 700, time.time() - 700))   # holder died: stale lock is broken
    assert CS.reserve_nfs(res, "A", 10, 100, 0, 10)[0]
    assert not (res / ".lock").exists()
