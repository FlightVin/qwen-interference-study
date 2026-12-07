"""Trainer invariants on a tiny random Qwen3 (CPU or GPU). Mandate section 6, "Before scaling".

- raw math gradient parity across arms (H vs HR, every rule);
- identical updates when the puzzle signal is zero and the state matches;
- silent steps still advance the clock and move the weights by momentum carry;
- clipping matches torch.nn.utils.clip_grad_norm_ on the summed gradient;
- per-answer accumulation equals one summed loss;
- exact attribution u_H + u_R = u, replay of the full step reproduces the live update, decomposition closes;
- Adam second-moment identity v = v_H + v_R + 2 v_X;
- resume from checkpoint equals uninterrupted execution.
"""

import copy
import math
import random

import pytest
import torch

from boi import optim as O
from boi.trainer import Trainer, advantages, CLIP_EPS, LOSS_DIVISOR

import os
DEV = os.environ.get("BOI_TEST_DEVICE", "cpu")   # CPU: deterministic fp32, exact comparisons
RULES = [("sgd", 0.05), ("adam", 1e-3), ("soap", 1e-3), ("muon", 1e-3)]


def tiny_model(seed=0):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True,
                      max_position_embeddings=256)
    m = Qwen3ForCausalLM(cfg).float()
    return m


def answers(rng, n=16, p=0.4, minlen=3, maxlen=12, all_wrong=False):
    out = []
    pid = [rng.randrange(5, 290) for _ in range(6)]
    for _ in range(n):
        L = rng.randint(minlen, maxlen)
        out.append({"prompt_token_ids": pid, "token_ids": [rng.randrange(5, 290) for _ in range(L)],
                    "correct": (not all_wrong) and rng.random() < p})
    if not all_wrong and len({a["correct"] for a in out}) == 1:
        out[0]["correct"] = not out[0]["correct"]
    return out


def problem_inputs(tr, probs):
    adv = [advantages([float(a["correct"]) for a in p]) for p in probs]
    beh = [tr.behavior_logps(p)[0] for p in probs]
    return adv, beh


def make(rule, lr, mixed, seed=0, resident=True):
    m = tiny_model(seed)
    return Trainer(m, O.OptConfig(rule=rule, lr=lr), mixed=mixed, device=DEV, resident=resident,
                   vcross_layers=("L00", "embed"))


def one_step(tr, math_probs, pz_probs, replay=False):
    adv, beh = problem_inputs(tr, math_probs)
    sH, _ = tr.task_gradient(math_probs, adv, beh)
    if tr.mixed:
        tr.stash_gH()
        advp, behp = problem_inputs(tr, pz_probs)
        tr.task_gradient(pz_probs, advp, behp)
    return tr.apply(replay=replay)


@pytest.mark.parametrize("rule,lr", RULES)
def test_math_gradient_parity_and_zero_puzzle_identity(rule, lr):
    rng = random.Random(1)
    mp = [answers(rng), answers(rng)]
    pz_silent = [answers(rng, all_wrong=True), answers(rng, all_wrong=True)]
    a, b = make(rule, lr, mixed=False), make(rule, lr, mixed=True)
    for _ in range(3):
        da = one_step(a, mp, None)
        db = one_step(b, mp, pz_silent)
        assert math.isclose(da["gH_norm"], db["gH_norm"], rel_tol=1e-6)
        assert db["gR_norm"] == 0.0
    for (n, p), (_, q) in zip(a.named, b.named):
        assert torch.allclose(p, q, atol=1e-7, rtol=0), n


@pytest.mark.parametrize("rule,lr", RULES)
def test_silent_steps_advance_clock_and_carry(rule, lr):
    rng = random.Random(2)
    tr = make(rule, lr, mixed=True)
    mp = [answers(rng), answers(rng)]
    pz = [answers(rng), answers(rng)]
    one_step(tr, mp, pz)
    one_step(tr, mp, pz)
    w0 = [p.detach().clone() for p in tr.params]
    silent = [answers(rng, all_wrong=True), answers(rng, all_wrong=True)]
    d = one_step(tr, silent, silent)
    assert tr.t == 3 and d["gH_norm"] == 0.0
    moved = sum(float((p.detach() - w).abs().sum()) for p, w in zip(tr.params, w0))
    assert moved > 0, "momentum carry must move the weights on a silent step"


def test_clipping_matches_torch():
    rng = random.Random(3)
    tr = make("sgd", 1.0, mixed=True)
    mp = [answers(rng, maxlen=30), answers(rng, maxlen=30)]
    pz = [answers(rng, maxlen=30), answers(rng, maxlen=30)]
    ref = copy.deepcopy(tr.model)
    adv, beh = problem_inputs(tr, mp)
    advp, behp = problem_inputs(tr, pz)
    # reference: one summed loss, torch clipping
    for p in ref.parameters():
        p.grad = None
    rt = Trainer(ref, O.OptConfig(rule="sgd", lr=1.0), mixed=False, device=DEV, resident=True)
    for probs, A, B in ((mp, adv, beh), (pz, advp, behp)):
        for prob, a_, b_ in zip(probs, A, B):
            rt.backward_problem(prob, a_, b_)
    total = torch.nn.utils.clip_grad_norm_(rt.params, 1e9)
    tr.task_gradient(mp, adv, beh)
    tr.stash_gH()
    tr.task_gradient(pz, advp, behp)
    d = tr.apply(replay=False)
    assert math.isclose(d["g_norm_preclip"], float(total), rel_tol=1e-5)
    assert math.isclose(d["clip_coef"], min(1.0, 1.0 / (float(total) + 1e-6)), rel_tol=1e-6)


def test_accumulation_equals_summed_loss():
    rng = random.Random(4)
    tr = make("sgd", 0.1, mixed=False)
    prob = answers(rng)
    adv = advantages([float(a["correct"]) for a in prob])
    beh, _ = tr.behavior_logps(prob)
    tr.zero_grad()
    tr.backward_problem(prob, adv, beh)
    g1 = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in tr.params]
    tr.zero_grad()
    tot = 0
    for a, A, b in zip(prob, adv, beh):
        if abs(A) < 1e-12:
            continue
        lp = tr.token_logps(a["prompt_token_ids"], a["token_ids"], grad=True)
        r = torch.exp(lp - b.to(lp.device))
        tot = tot + (-torch.minimum(r * A, torch.clamp(r, 1 - CLIP_EPS, 1 + CLIP_EPS) * A).mean() / LOSS_DIVISOR)
    tot.backward()
    for x, p in zip(g1, tr.params):
        y = p.grad if p.grad is not None else torch.zeros_like(p)
        assert torch.allclose(x, y, atol=1e-7)


@pytest.mark.parametrize("rule,lr", RULES)
def test_attribution_replay_and_identities(rule, lr):
    rng = random.Random(5)
    tr = make(rule, lr, mixed=True)
    for k in range(6):
        mp = [answers(rng), answers(rng)]
        pz = [answers(rng), answers(rng, p=0.7)]
        d = one_step(tr, mp, pz, replay=True)
        rep = d["replay"]
        assert rep["live_resid_sq"] <= 1e-10 * max(rep["live_sq"], 1e-30), rule
        assert rep["fx_decomp_resid_sq"] <= 1e-10 * max(rep["fx_UHR_sq"], 1e-30)
        if rule in ("sgd", "adam") and d.get("uH_norm_attr") is not None:
            # u_H + u_R = u by construction; check the attributed pieces reproduce the update norm
            uu = d["uH_norm_attr"] ** 2 + d["uR_norm_attr"] ** 2 + 2 * d["uH_dot_uR"]
            assert math.isclose(uu, d["u_norm"] ** 2, rel_tol=1e-6, abs_tol=1e-18)
        if rule == "adam" and k > 0:
            assert d["vid_resid_abs_sub"] <= 1e-6 * max(d["v_sum_sub"], 1e-30)


@pytest.mark.parametrize("rule,lr", RULES)
def test_streamed_state_equals_resident(rule, lr):
    rng = random.Random(6)
    a, b = make(rule, lr, mixed=True, resident=True), make(rule, lr, mixed=True, resident=False)
    for _ in range(3):
        mp = [answers(rng), answers(rng)]
        pz = [answers(rng), answers(rng)]
        one_step(a, mp, pz)
        one_step(b, mp, pz)
    for p, q in zip(a.params, b.params):
        assert torch.equal(p, q)


@pytest.mark.parametrize("rule,lr", RULES)
def test_resume_equals_uninterrupted(rule, lr, tmp_path):
    from boi.run import load_ckpt, save_ckpt
    rng = random.Random(7)
    batches = [([answers(rng), answers(rng)], [answers(rng), answers(rng)]) for _ in range(6)]
    a = make(rule, lr, mixed=True)
    for mp, pz in batches:
        one_step(a, mp, pz)
    b = make(rule, lr, mixed=True)
    for mp, pz in batches[:3]:
        one_step(b, mp, pz)
    save_ckpt(tmp_path, b, 3, {})
    c = make(rule, lr, mixed=True, seed=123)        # different init: everything must come from the checkpoint
    load_ckpt(tmp_path, c)
    for mp, pz in batches[3:]:
        one_step(c, mp, pz)
    for p, q in zip(a.params, c.params):
        assert torch.equal(p, q)


def test_probe_drift_zero_then_positive():
    """fp32 probe log-probs are unchanged by a silent step and change after a real update; drift_stats >= 0."""
    from boi.trainer import drift_stats
    rng = random.Random(3)
    tr = make("adam", 1e-3, mixed=False)
    probe = [(list(range(1, 6)), [rng.randrange(1, 50) for _ in range(8)]) for _ in range(3)]
    p0 = tr.probe_logps(probe)
    assert drift_stats(p0, tr.probe_logps(probe))["k3"] == 0.0
    one_step(tr, [answers(rng), answers(rng)], [])
    d = drift_stats(p0, tr.probe_logps(probe))
    assert d["k3"] > 0 and d["abs_lr"] > 0 and d["tokens"] == 24
    lp_default = tr.token_logps(*probe[0], grad=False)
    lp_fp32 = tr.token_logps(*probe[0], grad=False, fp32=True)
    assert torch.equal(lp_default, lp_fp32)      # CPU tests run without autocast: both paths are fp32


def test_ckpt_plan_storage_guard():
    from boi.run import ckpt_plan
    assert ckpt_plan(free_gb=300, existing_gb=0) == "write"          # first checkpoint, ample room
    assert ckpt_plan(free_gb=100, existing_gb=0) == "skip"           # first checkpoint needs 70 + 40 reserve
    assert ckpt_plan(free_gb=110, existing_gb=0) == "write"
    assert ckpt_plan(free_gb=90, existing_gb=43) == "write"          # 43 + 40 <= 90
    assert ckpt_plan(free_gb=60, existing_gb=43) == "replace"        # room only after deleting the old copy
    assert ckpt_plan(free_gb=45, existing_gb=66) == "replace"        # 45 + 66 >= 106
    assert ckpt_plan(free_gb=20, existing_gb=66) == "skip"           # 86 < 106
