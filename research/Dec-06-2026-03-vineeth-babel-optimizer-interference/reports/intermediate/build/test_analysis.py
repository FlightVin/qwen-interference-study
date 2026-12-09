"""Synthetic checks for the intermediate-report analysis layer.

Runs under pytest (`python -m pytest -q reports/intermediate/build/test_analysis.py`) or as a plain script
(`python reports/intermediate/build/test_analysis.py`), since the analysis venv has no pytest.
"""

import gzip
import json
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import analysis as A  # noqa: E402
import data as D  # noqa: E402


def fake_run(rid, succ, valid=None, steps=None, puzzle=None):
    meta = D.parse_run_id(rid)
    rounds = []
    for i, p in enumerate(succ):
        rec = {"round": i + 1, "t": 4 * (i + 1), "seconds": 10.0, "gen_tokens": 1000,
               "math": {"success": p, "n": 128, "mixed": 4, "k": [1] * 8, "items": [f"m{i}-{j}" for j in range(8)]}}
        if puzzle is not None:
            rec["puzzle"] = {"success": puzzle[i], "n": 128, "mixed": 2, "k": [0] * 8, "items": []}
        rounds.append(rec)
    n = len(succ) if valid is None else valid
    return {"id": rid, **meta, "rounds": rounds[:n], "steps": steps or [], "evals": [], "groups": [],
            "last_valid_round": n, "logged_round_seconds": 0.0, "logged_eval_seconds": 0.0}


# ------------------------------------------------------------------------------------------ contrasts
def test_contrast_sign_and_value():
    h = [0.10] * 64
    hr = [0.08] * 64
    assert abs(A.effect(hr, h, 64) - (-2.0)) < 1e-9          # HR - H, points
    assert abs(A.effect(h, hr, 64) - 2.0) < 1e-9
    d = A.paired_diffs(hr, h, 64)
    assert len(d) == 64 and all(abs(x + 2.0) < 1e-9 for x in d)


def test_contrast_table_three_contrasts():
    runs = {}
    for s in (0, 1):
        runs[f"A-adam-H-s{s}"] = fake_run(f"A-adam-H-s{s}", [0.10] * 96)
        runs[f"A-adam-HR-s{s}"] = fake_run(f"A-adam-HR-s{s}", [0.07] * 96)
        runs[f"A-adam-HRsep-s{s}"] = fake_run(f"A-adam-HRsep-s{s}", [0.09] * 96)
    rows = A.contrast_table(runs, ["adam"], [0, 1])
    get = lambda c, hz, s: [r for r in rows if r["contrast"] == c and r["horizon"] == hz and r["seed"] == s][0]
    assert abs(get("interference", 64, 0)["effect"] + 3.0) < 1e-9
    assert abs(get("intervention", 64, 1)["effect"] - 2.0) < 1e-9
    assert abs(get("residual", 96, "mean")["effect"] + 1.0) < 1e-9
    assert get("residual", "common_max", 0)["R"] == 96
    # constant differences: bootstrap interval collapses on the effect
    lo, hi = get("interference", 64, 0)["ci95"]
    assert abs(lo + 3.0) < 1e-9 and abs(hi + 3.0) < 1e-9


# ------------------------------------------------------------------------------------------ horizon / validity
def test_horizon_requires_enough_valid_rounds():
    h = fake_run("A-sgd-H-s0", [0.1] * 80)
    hr = fake_run("A-sgd-HR-s0", [0.1] * 80, valid=60)      # validity cut at 60
    c64 = A.contrast_at(hr, h, 64)
    assert c64["effect"] is None and "needs 64" in c64["reason"]
    c60 = A.contrast_at(hr, h, 60)
    assert c60["effect"] is not None and c60["R"] == 60
    none = A.contrast_at(None, h, 64)
    assert none["effect"] is None and "absent" in none["reason"]


def test_missing_value_never_zero():
    h = [0.1] * 64
    hr = [0.1] * 63 + [None]
    assert A.paired_diffs(hr, h, 64) is None
    assert A.effect(hr, h, 64) is None
    assert A.effect(hr, h, 63) == 0.0


def test_truncate_drops_rounds_steps_groups_evals():
    raw = {"rounds": [{"round": r} for r in range(1, 11)],
           "steps": [{"round": r, "t": 4 * (r - 1) + j, "step": j} for r in range(1, 12) for j in range(1, 5)],
           "groups": [{"round": r} for r in range(1, 12)],
           "evals": [{"round": 4}, {"round": 8}]}
    t = D.truncate(raw, 6)
    assert [r["round"] for r in t["rounds"]] == list(range(1, 7))
    assert max(s["round"] for s in t["steps"]) == 6 and len(t["steps"]) == 24
    assert len(t["groups"]) == 6 and [e["round"] for e in t["evals"]] == [4]


def test_load_run_applies_validity_and_partial_round():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "A-soap-HR-s1"
        d.mkdir()
        (d / "rounds.jsonl").write_text("".join(json.dumps({"round": r, "seconds": 1.0}) + "\n" for r in range(1, 9)))
        with gzip.open(d / "steps.jsonl.gz", "wt") as fh:   # 9 rounds of steps: round 9 is a live partial round
            for r in range(1, 10):
                for j in range(1, 5):
                    fh.write(json.dumps({"round": r, "step": j, "t": 4 * (r - 1) + j}) + "\n")
        r1 = D.load_run(d, d.name, {}, None)
        assert r1["last_valid_round"] == 8 and len(r1["steps"]) == 32 and not r1["done"]
        r2 = D.load_run(d, d.name, {"A-soap-HR-s1": 5}, None)
        assert r2["last_valid_round"] == 5 and len(r2["steps"]) == 20 and r2["dropped_rounds"] == 3
        r0 = D.load_run(d, d.name, {"A-soap-HR-s1": 0}, None)
        assert r0["last_valid_round"] == 0 and r0["rounds"] == [] and r0["steps"] == []


# ------------------------------------------------------------------------------------------ bootstrap
def test_bootstrap_deterministic_and_seed_dependent():
    rng = np.random.default_rng(0)
    d = list(rng.normal(size=64))
    a = A.mbb_means(d, seed=123)
    b = A.mbb_means(d, seed=123)
    c = A.mbb_means(d, seed=124)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert len(a) == A.BOOT_B
    lo, hi = A.ci_from(a)
    assert lo < float(np.mean(d)) < hi


def test_bootstrap_short_series():
    m = A.mbb_means([1.0, 2.0, 3.0], block=8, B=50, seed=1)   # n < block: one block of the whole series
    assert np.allclose(m, 2.0)


# ------------------------------------------------------------------------------------------ zero-gradient metric
def test_zero_math_gradient_metric():
    steps = []
    for r in (1, 2):
        for j in range(1, 5):
            nz = 0 if (r == 1 and j <= 3) else 5
            steps.append({"round": r, "step": j, "t": 4 * (r - 1) + j, "u_norm": 1.0 if nz == 0 else 3.0,
                          "math": {"nonzero": nz}, "puzzle": {"nonzero": 2 if j == 1 else 0}})
    steps.append({"round": 2, "step": 5, "t": 99, "u_norm": 9.0, "math": {}})     # nonzero missing: not zero
    assert len(A.zero_math_steps(steps)) == 3
    run = fake_run("A-adam-HR-s0", [0.1, 0.1], steps=steps, puzzle=[0.2, 0.2])
    b = A.signal_blocks(run, None, 16)[0]
    assert b["n_zero_math"] == 3 and abs(b["zero_math_frac"] - 3 / 9) < 1e-12
    assert b["u_norm_zero_math"] == 1.0 and b["u_norm_other"] == 3.0
    assert abs(b["zero_math_with_puzzle_grad_frac"] - 1 / 3) < 1e-12
    assert abs(b["math_mixed_frac"] - 0.5) < 1e-12


# ------------------------------------------------------------------------------------------ norm ratio, stalls
def test_norm_ratio_matches_preregistered_and_skips_missing():
    sh = [{"t": t, "u_norm": 2.0} for t in range(1, 65)]
    sx = [{"t": t, "uH_norm_attr": 1.0, "s_coord": 0.25} for t in range(1, 65)]
    mine = A.norm_ratio_blocks(sh, sx, share_key="s_coord")
    pre = A.preg.sqrt_test(sh, sx)
    assert len(mine) == len(pre) == 2
    for m, p in zip(mine, pre):
        assert abs(m["ratio"] - p["ratio"]) < 1e-12 and abs(m["sqrt_s"] - p["sqrt_s"]) < 1e-12
    sx[0]["uH_norm_attr"] = None
    m2 = A.norm_ratio_blocks(sh, sx)
    assert m2[0]["n_steps_missing"] == 1 and abs(m2[0]["ratio"] - 0.5) < 1e-12   # missing excluded, not 0


def test_stall_rule_episode():
    h = [0.05] * 8 + [0.10] * 8 + [0.15] * 8 + [0.20] * 8
    x = [0.05] * 8 + [0.04] * 8 + [0.05] * 8 + [0.18] * 8
    s = A.stall_summary(h, x, 2.0, 5.0)
    assert s["pairs"] == [2] and s["onset"] == 2 and s["duration_blocks"] == 2
    assert abs(s["depth_pts"] - 10.0) < 1e-9 and s["recovery_block"] == 4


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    fails = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:  # noqa: BLE001
            fails += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - fails} passed, {fails} failed")
    sys.exit(1 if fails else 0)
