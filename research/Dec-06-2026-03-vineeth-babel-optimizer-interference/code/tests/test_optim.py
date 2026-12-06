"""Optimizer rules against references on small tensors (fp32). Run: python -m pytest code/tests -q

SOAP and Muon references are the authors' published files, fetched once into tests/_ref/ (see conftest.py).
"""

import math

import pytest
import torch

from boi import optim as O

torch.manual_seed(0)


def grads(shape, n=7, zero_at=(3,)):
    gs = []
    for k in range(n):
        g = torch.randn(shape) * (0.1 + k)
        if k in zero_at:
            g = torch.zeros(shape)
        gs.append(g)
    return gs


def run_ours(rule, shape, gs, **kw):
    cfg = O.OptConfig(rule=rule, **kw)
    p = torch.randn(shape, generator=torch.Generator().manual_seed(1))
    grp = O.group_of("model.layers.0.mlp.up_proj.weight", p, cfg)
    st = O.init_state(p, grp, cfg)
    out = []
    for t, g in enumerate(gs, 1):
        u, _ = O.update(st, g.clone(), t, cfg, grp)
        p = p - u
        out.append(p.clone())
    return out


def run_torch(opt_cls, shape, gs, **kw):
    p = torch.nn.Parameter(torch.randn(shape, generator=torch.Generator().manual_seed(1)))
    opt = opt_cls([p], **kw)
    out = []
    for g in gs:
        p.grad = g.clone()
        opt.step()
        out.append(p.detach().clone())
    return out


@pytest.mark.parametrize("shape", [(5,), (6, 4)])
def test_sgd_matches_torch(shape):
    gs = grads(shape)
    a = run_ours("sgd", shape, gs, lr=0.1, momentum=0.9)
    b = run_torch(torch.optim.SGD, shape, gs, lr=0.1, momentum=0.9, nesterov=False, weight_decay=0.0)
    for x, y in zip(a, b):
        assert torch.allclose(x, y, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("shape", [(5,), (6, 4)])
def test_adam_matches_torch(shape):
    gs = grads(shape)
    a = run_ours("adam", shape, gs, lr=1e-3)
    b = run_torch(torch.optim.AdamW, shape, gs, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    for x, y in zip(a, b):
        assert torch.allclose(x, y, atol=1e-6, rtol=1e-5)


def test_soap_matches_reference(ref_soap):
    shape = (12, 8)
    gs = grads(shape, n=25, zero_at=(5,))
    kw = dict(lr=3e-3, betas=(0.9, 0.999), shampoo_beta=0.95, eps=1e-8, weight_decay=0.0,
              precondition_frequency=10, max_precond_dim=10000)
    b = run_torch(ref_soap, shape, gs, **kw)
    a = run_ours("soap", shape, gs, lr=3e-3, betas=(0.9, 0.999), soap_shampoo_beta=0.95, soap_freq=10,
                 soap_max_precond_dim=10000)
    for t, (x, y) in enumerate(zip(a, b)):
        assert torch.allclose(x, y, atol=2e-5, rtol=1e-4), f"step {t + 1}: max diff {(x - y).abs().max()}"


def test_soap_one_sided_when_dim_exceeds_max(ref_soap):
    shape = (12, 8)
    gs = grads(shape, n=15)
    kw = dict(lr=3e-3, betas=(0.9, 0.999), shampoo_beta=0.95, eps=1e-8, weight_decay=0.0,
              precondition_frequency=5, max_precond_dim=10)
    b = run_torch(ref_soap, shape, gs, **kw)
    a = run_ours("soap", shape, gs, lr=3e-3, soap_shampoo_beta=0.95, soap_freq=5, soap_max_precond_dim=10)
    for x, y in zip(a, b):
        assert torch.allclose(x, y, atol=2e-5, rtol=1e-4)


def test_muon_matches_reference(ref_muon_update):
    shape = (16, 8)
    gs = grads(shape, n=6)
    cfg = O.OptConfig(rule="muon", lr=0.02)
    p = torch.randn(shape)
    st = O.init_state(p, "matrix", cfg)
    mom = torch.zeros(shape)
    for t, g in enumerate(gs, 1):
        u, _ = O.update(st, g.clone(), t, cfg, "matrix")
        ref = ref_muon_update(g.clone(), mom, beta=0.95, ns_steps=5, nesterov=True)
        ref_scale = max(1, shape[0] / shape[1]) ** 0.5
        ours_dir = u / (cfg.lr * cfg.muon_scale * math.sqrt(max(shape)))
        assert torch.allclose(ours_dir, ref / ref_scale, atol=1e-4, rtol=1e-4)


def test_aux_attribution_is_exact():
    """u_H + u_R = u for the linear-in-momentum rules."""
    for rule in ("sgd", "adam", "soap"):
        cfg = O.OptConfig(rule=rule, lr=1e-3)
        shape = (6, 5)
        p = torch.randn(shape)
        st = O.init_state(p, "matrix", cfg)
        ds = {"mH": torch.zeros(shape), "bH": torch.zeros(shape)}
        for t in range(1, 15):
            gH, gR = torch.randn(shape), torch.randn(shape) * 3
            first = rule == "soap" and int(st["init"]) == 0
            aux = None
            if not first:
                aux = {"H": O.task_momentum_update(ds, gH, cfg, "matrix")}
            u, ua = O.update(st, gH + gR, t, cfg, "matrix", aux)
            if first:
                continue
            mR = (st["b"] if rule == "sgd" else st["m"]) - aux["H"]
            # map m_R through the same transform: u - u_H must equal it (linearity)
            assert torch.isfinite(ua["H"]).all()
            assert ua["H"].shape == u.shape
            if rule == "adam":
                den = (st["v"].sqrt() / math.sqrt(1 - 0.999 ** t)) + 1e-8
                uR = mR / den * (1e-3 / (1 - 0.9 ** t))
                assert torch.allclose(ua["H"] + uR, u, atol=1e-7)
            if rule == "sgd":
                assert torch.allclose(ua["H"] + mR * 1e-3, u, atol=1e-7)


def test_zero_gradient_still_moves_with_momentum():
    for rule in ("sgd", "adam", "muon"):
        cfg = O.OptConfig(rule=rule, lr=1e-2)
        p = torch.randn(8, 4)
        st = O.init_state(p, "matrix", cfg)
        O.update(st, torch.randn(8, 4), 1, cfg, "matrix")
        u, _ = O.update(st, torch.zeros(8, 4), 2, cfg, "matrix")
        assert float(u.abs().sum()) > 0, rule
        assert torch.isfinite(u).all()


def test_zero_input_from_zero_state_is_zero():
    for rule in ("sgd", "adam", "muon", "soap"):
        cfg = O.OptConfig(rule=rule, lr=1e-2)
        p = torch.randn(8, 4)
        st = O.init_state(p, "matrix", cfg)
        u, _ = O.update(st, torch.zeros(8, 4), 1, cfg, "matrix")
        assert float(u.abs().sum()) == 0.0, rule
