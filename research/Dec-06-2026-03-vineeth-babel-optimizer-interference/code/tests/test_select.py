"""Screening/selection boundaries: k = 5 eligible, k = 6 not; censored and incomplete items excluded; zero-success
items whose answer matches gold leniently are flagged; balanced bins; redistribution only after exhaustion."""

from boi.select import TARGET, lenient_match, select_split
from boi.screen import STOP_AT


def rec(iid, k, n=64, cens=False, ans="7"):
    draws = [{"d": d, "c": int(d < k), "s": "ok" if d < k else "wrong", "t": 10, "a": ans} for d in range(n)]
    return {"id": iid, "k": k, "n": n, "censored": cens, "draws": draws}


def items(ids, fam="math:A"):
    return {i: {"id": i, "role": "train", "family": fam, "answer": "42"} for i in ids}


def test_boundaries():
    it = items(["a", "b", "c", "d"])
    scr = {"a": rec("a", 5), "b": rec("b", 6, n=32, cens=True), "c": rec("c", 3, n=48), "d": rec("d", 6)}
    sel, rep = select_split(it, scr, "math", "train", "A", set())
    assert sel == ["a"]
    assert rep["exclusions"] == {"censored_or_incomplete": 1, "incomplete": 1, "k_gt5": 1}
    assert STOP_AT == 6


def test_zero_flag_and_clear():
    it = items(["z"])
    scr = {"z": rec("z", 0, ans="42")}
    sel, rep = select_split(it, scr, "math", "train", "A", set())
    assert sel == [] and rep["grader_flags"] == ["z"]
    sel, rep = select_split(it, scr, "math", "train", "A", {"z"})
    assert sel == ["z"]


def test_balanced_full_and_redistribution():
    ids = [f"i{k}-{j}" for k in range(6) for j in range(20)]
    it = {i: {"id": i, "role": "train", "family": f"math:F{j % 3}", "answer": "1"} for j, i in enumerate(ids)}
    scr = {i: rec(i, int(i[1])) for i in ids}
    sel, rep = select_split(it, scr, "math", "train", "A", set())
    assert len(sel) == 64 and rep["selected_per_k"] == TARGET and not rep["moves"]
    # make bin 5 scarce: 4 items only -> 6 slots move to bin 4 (k-1 first)
    ids2 = [i for i in ids if not i.startswith("i5-")] + [f"i5-{j}" for j in range(4)]
    it2 = {i: {"id": i, "role": "train", "family": "math:F", "answer": "1"} for i in ids2}
    scr2 = {i: rec(i, int(i[1])) for i in ids2}
    sel2, rep2 = select_split(it2, scr2, "math", "train", "A", set())
    assert len(sel2) == 64 and rep2["selected_per_k"][5] == 4 and rep2["selected_per_k"][4] == 16
    assert rep2["moves"] == [{"from_bin": 5, "to_bin": 4, "n": 6}]


def test_selection_is_seeded():
    ids = [f"i{k}-{j}" for k in range(6) for j in range(20)]
    it = {i: {"id": i, "role": "train", "family": "math:F", "answer": "1"} for i in ids}
    scr = {i: rec(i, int(i[1])) for i in ids}
    assert select_split(it, scr, "math", "train", "A", set())[0] == select_split(it, scr, "math", "train", "A", set())[0]
    assert select_split(it, scr, "math", "train", "A", set())[0] != select_split(it, scr, "math", "train", "B", set())[0]


def test_lenient():
    assert lenient_match("42", "42.0") and lenient_match("\\frac{1}{2}", "\\dfrac{1}{2}") and not lenient_match("3", "4")


def test_audit_exclude():
    it = items(["a", "b"])
    scr = {"a": rec("a", 2), "b": rec("b", 2)}
    sel, rep = select_split(it, scr, "math", "train", "A", set(), {"a"})
    assert sel == ["b"] and rep["exclusions"] == {"audit_excluded": 1}
