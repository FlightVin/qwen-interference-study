"""Separate optimizer states with independent clipping (owner amendment 1, section 5 "Before scaling up").

- the two states are initialised independently and share no mutable buffer;
- each task's gradient equals the gradient it receives in isolation at identical weights, clipped on its own;
- each state equals an independent reference fed the same clipped gradient history (the functional rule on a fresh
  state for every rule; torch.optim for SGD and Adam);
- u_H + u_R reconstructs the applied displacement;
- a silent task still advances its state (decay, bias-correction clock, momentum carry);
- checkpoint restore and host-streamed state reproduce the uninterrupted run bit for bit;
- the counterfactual shadows (diagnostics) do not alter the trajectory;
- SGD control: with identical clipping coefficients, separate and shared momentum give the same combined update;
  independent clipping breaks the equivalence (deterministic replay of a recorded gradient stream).
"""

import copy
import math
import random

import pytest
import torch

import boi.trainer as T
from boi import optim as O
from boi.trainer import Trainer

from test_trainer import DEV, RULES, answers, problem_inputs, tiny_model

ALL_LAYERS = ("L00", "L01", "embed", "norm")


def make_sep(rule, lr, seed=0, resident=True, cf_layers=ALL_LAYERS, **opt):
    return Trainer(tiny_model(seed), O.OptConfig(rule=rule, lr=lr, **opt), mixed=True, device=DEV, resident=resident,
                   separate=True, cf_layers=cf_layers)


def grads(tr, math_probs, pz_probs):
    """Leave g_H in gstore and g_R in .grad (as run.py does); return raw copies of both."""
    adv, beh = problem_inputs(tr, math_probs)
    tr.task_gradient(math_probs, adv, beh)
    gH = [tr._grad(i).detach().clone() for i in range(len(tr.params))]
    tr.stash_gH()
    advp, behp = problem_inputs(tr, pz_probs)
    tr.task_gradient(pz_probs, advp, behp)
    gR = [tr._grad(i).detach().clone() for i in range(len(tr.params))]
    return gH, gR


def norm(gs):
    return math.sqrt(sum(float((g.double() ** 2).sum()) for g in gs))


def batches(seed, n, silent_pz=False):
    rng = random.Random(seed)
    return [([answers(rng), answers(rng)],
             [answers(rng, all_wrong=silent_pz), answers(rng, all_wrong=silent_pz)]) for _ in range(n)]


@pytest.fixture
def small_clip(monkeypatch):
    """Make clipping bind on the tiny model (its gradients are far below norm 1)."""
    monkeypatch.setattr(T, "MAX_NORM", 1e-3)
    return 1e-3


@pytest.mark.parametrize("rule,lr", RULES)
def test_states_independent_no_shared_buffers(rule, lr):
    tr = make_sep(rule, lr)
    for mp, pz in batches(1, 2):
        grads(tr, mp, pz)
        tr.apply(replay=False)
    ptrs = {}
    for name, store in (("H", tr.opt), ("R", tr.optR), ("cf", tr.cf)):
        for i, st in store.d.items():
            for k, v in st.items():
                if v.numel() > 1:
                    ptrs.setdefault(v.untyped_storage().data_ptr(), []).append((name, i, k))
    assert all(len(v) == 1 for v in ptrs.values()), [v for v in ptrs.values() if len(v) > 1][:3]
    assert set(tr.opt.d) == set(tr.optR.d) == set(range(len(tr.params)))


@pytest.mark.parametrize("clip", [False, True])
@pytest.mark.parametrize("rule,lr", RULES)
def test_isolated_gradients_and_reference_states(rule, lr, clip, monkeypatch):
    max_norm = 1e-3 if clip else 1.0
    monkeypatch.setattr(T, "MAX_NORM", max_norm)
    tr = make_sep(rule, lr, cf_layers=())
    cfg = tr.cfg
    refH = [O.init_state(p, g, cfg, device=DEV) for p, g in zip(tr.params, tr.group)]
    refR = [O.init_state(p, g, cfg, device=DEV) for p, g in zip(tr.params, tr.group)]
    torch_ref = None
    if rule in ("sgd", "adam"):
        mk = (lambda ps: torch.optim.SGD(ps, lr=lr, momentum=cfg.momentum)) if rule == "sgd" else \
             (lambda ps: torch.optim.Adam(ps, lr=lr, betas=cfg.betas, eps=cfg.eps, weight_decay=0.0))
        tpH = [torch.zeros_like(p, requires_grad=True) for p in tr.params]
        tpR = [torch.zeros_like(p, requires_grad=True) for p in tr.params]
        torch_ref = (tpH, mk(tpH), tpR, mk(tpR))
    clipped_any = False
    for k, (mp, pz) in enumerate(batches(2, 5)):
        # isolation: an independent single-task trainer at identical weights gives the same raw gradients
        iso = Trainer(copy.deepcopy(tr.model), O.OptConfig(rule=rule, lr=lr), mixed=False, device=DEV, resident=True)
        advm, behm = problem_inputs(iso, mp)
        iso.task_gradient(mp, advm, behm)
        isoH = [iso._grad(i).clone() for i in range(len(iso.params))]
        advp, behp = problem_inputs(iso, pz)
        iso.task_gradient(pz, advp, behp)
        isoR = [iso._grad(i).clone() for i in range(len(iso.params))]
        gH, gR = grads(tr, mp, pz)
        for a, b in zip(gH + gR, isoH + isoR):
            assert torch.equal(a, b)
        cH, cR = max_norm / max(max_norm, norm(gH)), max_norm / max(max_norm, norm(gR))
        clipped_any |= cH < 1 or cR < 1
        before = [p.detach().clone() for p in tr.params]
        D = tr.apply(replay=False)
        assert D["clip_coef_H"] == pytest.approx(cH, rel=1e-12) and D["clip_coef_R"] == pytest.approx(cR, rel=1e-12)
        assert D["g_norm_postclip"] == pytest.approx(norm([cH * a + cR * b for a, b in zip(gH, gR)]), rel=1e-6)
        for i, p in enumerate(tr.params):
            uh, _ = O.update(refH[i], gH[i] * cH, k + 1, cfg, tr.group[i])
            ur, _ = O.update(refR[i], gR[i] * cR, k + 1, cfg, tr.group[i])
            ulp = 4 * torch.finfo(torch.float32).eps * float(before[i].abs().max() + 1e-30)
            assert torch.allclose(before[i] - p.detach(), uh + ur, rtol=1e-5, atol=ulp)   # fp32 rounding of p only
            for st, ref in ((tr.opt.d[i], refH[i]), (tr.optR.d[i], refR[i])):
                for key in ref:
                    assert torch.equal(st[key], ref[key]), (rule, i, key)
        if torch_ref is not None:
            tpH, oH, tpR, oR = torch_ref
            for tp, o, gs, cc in ((tpH, oH, gH, cH), (tpR, oR, gR, cR)):
                for x, g in zip(tp, gs):
                    x.grad = g * cc
                o.step()
            for i in range(len(tr.params)):
                for tp, o, st in ((tpH, oH, tr.opt.d[i]), (tpR, oR, tr.optR.d[i])):
                    s = o.state[tp[i]]
                    if rule == "sgd":
                        assert torch.allclose(st["b"], s["momentum_buffer"], rtol=1e-6, atol=1e-12)
                    else:
                        # torch updates m with lerp_: fp32 rounding differs where b1*m and (1-b1)*g nearly cancel
                        tol = lambda x: 1e-6 * float(x.abs().max()) + 1e-30
                        assert torch.allclose(st["m"], s["exp_avg"], rtol=1e-5, atol=tol(st["m"]))
                        assert torch.allclose(st["v"], s["exp_avg_sq"], rtol=1e-5, atol=tol(st["v"]))
        if D["u_norm"] > 0:                     # zero on SOAP's set-up call
            assert D["disp_resid_rel"] is not None and math.isfinite(D["disp_resid_rel"])
    assert clipped_any == clip


@pytest.mark.parametrize("rule,lr", RULES)
def test_silent_task_advances_its_state(rule, lr):
    tr = make_sep(rule, lr, cf_layers=())
    for mp, pz in batches(8, 2):                    # steps 1-2: puzzle signal present (SOAP's first call only sets up)
        grads(tr, mp, pz)
        tr.apply(replay=False)
    for mp, pz in batches(3, 3, silent_pz=True):
        prev = {i: {k: v.clone() for k, v in st.items()} for i, st in tr.optR.d.items()}
        before = [p.detach().clone() for p in tr.params]
        gH, gR = grads(tr, mp, pz)
        assert norm(gR) == 0.0
        tr.apply(replay=False)
        t = tr.t
        moved = 0.0
        for i, p in enumerate(tr.params):
            st, ref = tr.optR.d[i], O.clone_state(prev[i])
            ur, _ = O.update(ref, torch.zeros_like(p), t, tr.cfg, tr.group[i])   # zero-gradient semantics
            for key in ref:
                assert torch.equal(st[key], ref[key])
            moved += float((ur.double() ** 2).sum())
        assert moved > 0.0                         # momentum carry of the silent task still moves the weights
    assert tr.t == 5


@pytest.mark.parametrize("rule,lr", RULES)
def test_resume_and_streaming_equal_uninterrupted(rule, lr, tmp_path, small_clip):
    from boi.run import load_ckpt, save_ckpt
    bs = batches(4, 6)
    a = make_sep(rule, lr)
    for mp, pz in bs:
        grads(a, mp, pz)
        Da = a.apply(replay=False)
    b = make_sep(rule, lr)
    for mp, pz in bs[:3]:
        grads(b, mp, pz)
        b.apply(replay=False)
    save_ckpt(tmp_path, b, 3, {})
    c = make_sep(rule, lr, seed=123)
    load_ckpt(tmp_path, c)
    s = make_sep(rule, lr, resident=False)
    for mp, pz in bs[:3]:
        grads(s, mp, pz)
        s.apply(replay=False)
    for tr in (c, s):
        for mp, pz in bs[3:]:
            grads(tr, mp, pz)
            Dt = tr.apply(replay=False)
        for p, q in zip(a.params, tr.params):
            assert torch.equal(p, q)
        assert Dt["cf"] == Da["cf"]


@pytest.mark.parametrize("rule,lr", RULES)
def test_diagnostics_do_not_alter_trajectory(rule, lr, small_clip):
    bs = batches(5, 5)
    a, b = make_sep(rule, lr, cf_layers=ALL_LAYERS), make_sep(rule, lr, cf_layers=())
    for mp, pz in bs:
        for tr in (a, b):
            grads(tr, mp, pz)
            tr.apply(replay=False)
    for p, q in zip(a.params, b.params):
        assert torch.equal(p, q)
    for i in a.opt.d:
        for k in a.opt.d[i]:
            assert torch.equal(a.opt.d[i][k], b.opt.d[i][k]) and torch.equal(a.optR.d[i][k], b.optR.d[i][k])


@pytest.mark.parametrize("rule,lr", RULES)
def test_counterfactual_shadows(rule, lr, small_clip):
    """PI equals the live update on the subset; with identical coefficients the separation effect vanishes for SGD."""
    tr = make_sep(rule, lr)
    for mp, pz in batches(6, 5):
        grads(tr, mp, pz)
        D = tr.apply(replay=False)
        C = D["cf"]
        assert C["n"] == tr.n_weights
        assert C["PI_uu"] == pytest.approx(D["u_norm"] ** 2, rel=1e-9)
        assert C["PI_H_sq"] == pytest.approx(D["uH_norm_attr"] ** 2, rel=1e-9)
        scale = C["SS_uu"] + C["PI_uu"]
        if rule == "sgd":
            assert C["eff_sep_sharedclip_sq"] <= 1e-10 * scale          # linear rule: separation alone changes nothing
            assert C["cum_eff_sep_sharedclip_sq"] <= 1e-10 * (C["cum_SS_sq"] + 1e-30)
            assert C["eff_clip_separate_sq"] > 1e-6 * scale             # independent clipping does
    assert D["cf"]["cum_PI_sq"] > 0


def test_sgd_replay_control(small_clip):
    """Deterministic replay of a recorded gradient stream (amendment section 5, SGD control)."""
    rule, lr = "sgd", 0.05
    tr = make_sep(rule, lr, cf_layers=())
    stream = []
    for mp, pz in batches(7, 6):
        gH, gR = grads(tr, mp, pz)
        D = tr.apply(replay=False)
        stream.append((gH, gR, D["clip_coef_shared_cf"], D["clip_coef_H"], D["clip_coef_R"]))
    cfg = tr.cfg

    def replay(separate, coefs):
        S1 = [O.init_state(p, g, cfg, device=DEV) for p, g in zip(tr.params, tr.group)]
        S2 = [O.init_state(p, g, cfg, device=DEV) for p, g in zip(tr.params, tr.group)]
        total = [torch.zeros_like(p) for p in tr.params]
        for t, (gH, gR, c, cH, cR) in enumerate(stream, 1):
            kh, kr = coefs(c, cH, cR)
            for i in range(len(tr.params)):
                if separate:
                    u = O.update(S1[i], gH[i] * kh, t, cfg, tr.group[i])[0] + O.update(S2[i], gR[i] * kr, t, cfg, tr.group[i])[0]
                else:
                    u = O.update(S1[i], gH[i] * kh + gR[i] * kr, t, cfg, tr.group[i])[0]
                total[i] += u
        return total

    same = lambda c, cH, cR: (c, c)
    indep = lambda c, cH, cR: (cH, cR)
    d_equal = norm([a - b for a, b in zip(replay(True, same), replay(False, same))])
    sep_ind, sh_same = replay(True, indep), replay(False, same)
    d_clip = norm([a - b for a, b in zip(sep_ind, sh_same)])
    ref = norm(sh_same)
    assert d_equal <= 1e-6 * ref
    assert d_clip > 1e-3 * ref


def _replay_cf(tr, stream, cfg):
    """Independent fixed-gradient replay of SS, SI and PS: cumulative updates per tensor."""
    P = len(tr.params)
    st = {k: [O.init_state(p, g, cfg, device=DEV) for p, g in zip(tr.params, tr.group)] for k in ("SS", "SI", "PSH", "PSR")}
    cum = {k: [torch.zeros_like(p) for p in tr.params] for k in ("SS", "SI", "PS")}
    for t, (gH, gR, c, cH, cR) in enumerate(stream, 1):
        for i in range(P):
            grp = tr.group[i]
            cum["SS"][i] += O.update(st["SS"][i], gH[i] * c + gR[i] * c, t, cfg, grp)[0]
            cum["SI"][i] += O.update(st["SI"][i], gH[i] * cH + gR[i] * cR, t, cfg, grp)[0]
            cum["PS"][i] += O.update(st["PSH"][i], gH[i] * c, t, cfg, grp)[0] + O.update(st["PSR"][i], gR[i] * c, t, cfg, grp)[0]
    return cum


@pytest.mark.parametrize("rule,lr", RULES)
def test_shadows_equal_independent_replay(rule, lr, small_clip):
    """SS, SI and PS shadows (persistent histories) equal a replay of the recorded gradient stream; SOAP refreshes
    its eigenbasis every 2 steps here so the refresh path (Q, v reassignment through the store) is exercised."""
    opt = {"soap_freq": 2} if rule == "soap" else {}
    tr = make_sep(rule, lr, resident=False, **opt)
    stream = []
    for mp, pz in batches(11, 9):
        gH, gR = grads(tr, mp, pz)
        D = tr.apply(replay=False)
        stream.append((gH, gR, D["clip_coef_shared_cf"], D["clip_coef_H"], D["clip_coef_R"]))
    cum = _replay_cf(tr, stream, tr.cfg)
    for i in range(len(tr.params)):
        flat = tr.cf.d[i]
        for k in ("SS", "SI", "PS"):
            ref = cum[k][i]
            atol = 1e-6 * float(ref.abs().max()) + 1e-30
            assert torch.allclose(flat[f"D.{k}"], ref, rtol=1e-5, atol=atol), (rule, i, k)


@pytest.mark.parametrize("rule,lr", [r for r in RULES if r[0] == "soap"])
def test_soap_refresh_resume_and_streaming(rule, lr, tmp_path, small_clip):
    from boi.run import load_ckpt, save_ckpt
    bs = batches(12, 9)
    a = make_sep(rule, lr, soap_freq=2)
    for mp, pz in bs:
        grads(a, mp, pz)
        a.apply(replay=False)
    b = make_sep(rule, lr, soap_freq=2, resident=False)
    for mp, pz in bs[:5]:
        grads(b, mp, pz)
        b.apply(replay=False)
    save_ckpt(tmp_path, b, 5, {})
    c = make_sep(rule, lr, seed=123, soap_freq=2, resident=False)
    load_ckpt(tmp_path, c)
    for mp, pz in bs[5:]:
        grads(c, mp, pz)
        c.apply(replay=False)
    for p, q in zip(a.params, c.params):
        assert torch.equal(p, q)


@pytest.mark.parametrize("rule,lr", RULES)
def test_carry_records(rule, lr, small_clip):
    """On replay steps each task's momentum carry U_T(0) is recorded; a silent task's update is pure carry."""
    tr = make_sep(rule, lr, cf_layers=())
    for mp, pz in batches(13, 2):
        grads(tr, mp, pz)
        tr.apply(replay=False)
    for mp, pz in batches(14, 2, silent_pz=True):
        grads(tr, mp, pz)
        D = tr.apply(replay=True)
        r = D["replay"]
        assert r["n"] == len(tr.params)
        assert r["phiR_sq"] == 0.0                       # silent puzzle task: update equals its carry exactly
        assert r["carryR_sq"] == pytest.approx(D["uR_norm_attr"] ** 2, rel=1e-9)
        assert r["carryH_sq"] > 0.0 and r["phiH_sq"] > 0.0
    a, b = make_sep(rule, lr, cf_layers=()), make_sep(rule, lr, cf_layers=())
    for (mp, pz), rep in zip(batches(15, 3), (False, True, True)):
        for tr_, rp in ((a, rep), (b, False)):
            grads(tr_, mp, pz)
            tr_.apply(replay=rp)
    for p, q in zip(a.params, b.params):
        assert torch.equal(p, q)                         # the carry replay does not alter the trajectory


@pytest.mark.parametrize("rule,lr", RULES)
@pytest.mark.parametrize("fail_part", ["opt.pt", "optR.pt", "rename"])
def test_failed_checkpoint_write_keeps_committed_and_trajectory(rule, lr, fail_part, tmp_path, small_clip, monkeypatch):
    """A failed write (nas5 iostream error, 10 Dec) must not kill training, must leave the last committed
    checkpoint loadable, must leave no ckpt.tmp*, and must not change the training trajectory."""
    import os
    import boi.run as R
    bs = batches(7, 6)
    a = make_sep(rule, lr)
    for mp, pz in bs:
        grads(a, mp, pz)
        a.apply(replay=False)
    b = make_sep(rule, lr)
    for mp, pz in bs[:2]:
        grads(b, mp, pz)
        b.apply(replay=False)
    secs, err = R.try_save_ckpt(tmp_path, b, 2, {})          # committed r2
    assert err is None
    for mp, pz in bs[2:4]:
        grads(b, mp, pz)
        b.apply(replay=False)
    real_save, real_replace = torch.save, os.replace
    with monkeypatch.context() as mp_:                        # scoped: must not undo the small_clip patch
        if fail_part == "rename":                             # fail between the two renames (ckpt -> ckpt.old done)
            def bad_replace(src, dst):
                if str(src).endswith(f"ckpt.tmp{os.getpid()}"):
                    raise OSError(5, "Input/output error")
                return real_replace(src, dst)
            mp_.setattr(R.os, "replace", bad_replace)
        else:
            def bad_save(obj, f, *x, **k):
                if str(f).endswith(fail_part):
                    raise RuntimeError("basic_ios::clear: iostream error")
                return real_save(obj, f, *x, **k)
            mp_.setattr(torch, "save", bad_save)
        secs, err = R.try_save_ckpt(tmp_path, b, 4, {})
    assert secs is None and err and ("iostream" in err or "Input/output" in err)
    assert not list(tmp_path.glob("ckpt.tmp*")) and not (tmp_path / "ckpt.old").exists()
    assert R.json.load(open(tmp_path / "ckpt" / "meta.json"))["round"] == 2
    for mp, pz in bs[4:]:                                     # training continues unchanged
        grads(b, mp, pz)
        b.apply(replay=False)
    for p, q in zip(a.params, b.params):
        assert torch.equal(p, q)
    c = make_sep(rule, lr, seed=123)                          # the kept r2 checkpoint still resumes exactly
    R.load_ckpt(tmp_path, c)
    for mp, pz in bs[2:]:
        grads(c, mp, pz)
        c.apply(replay=False)
    for p, q in zip(a.params, c.params):
        assert torch.equal(p, q)
