"""Phase B code-freeze checks: SOAP fp64 eigh fallback and the full vLLM sync check (CPU only)."""
import torch

from boi import optim as O
from boi.run import _vllm_expected, full_sync_check


def _spd(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(n, n, generator=g)
    return a @ a.T


def test_eigh_basis_unchanged_when_fp32_succeeds():
    M = _spd(12)
    A = M + 1e-30 * torch.eye(12)
    ref = torch.flip(torch.linalg.eigh(A)[1], [1])          # the Phase A formula
    O.EIGH_FALLBACKS.clear()
    assert torch.equal(O._eigh_basis(M), ref) and O.EIGH_FALLBACKS == []


def test_eigh_basis_falls_back_to_fp64(monkeypatch):
    M = _spd(10, 1)
    real = torch.linalg.eigh

    def fail_fp32(x, *k, **kw):
        if x.dtype == torch.float32:
            raise torch.linalg.LinAlgError("simulated: failed to converge")
        return real(x, *k, **kw)
    monkeypatch.setattr(torch.linalg, "eigh", fail_fp32)
    O.EIGH_FALLBACKS.clear()
    Q = O._eigh_basis(M)
    assert Q.dtype == torch.float32 and len(O.EIGH_FALLBACKS) == 1 and O.EIGH_FALLBACKS[0][0] == (10, 10)
    exp = torch.flip(real((M + 1e-30 * torch.eye(10)).double())[1], [1]).float()
    assert torch.equal(Q, exp)
    assert torch.allclose(Q.T @ Q, torch.eye(10), atol=1e-5)  # orthonormal basis
    O.EIGH_FALLBACKS.clear()


class _Fused(torch.nn.Module):
    """vLLM-like naming: fused qkv_proj and gate_up_proj, no 'model.' prefix on layers, tied lm_head absent."""
    def __init__(self, named):
        super().__init__()
        e = _vllm_expected(named)
        self.p = torch.nn.ParameterDict({k.replace(".", "__"): torch.nn.Parameter(v.clone()) for k, v in e.items()})

    def named_parameters(self, *a, **kw):
        for k, v in self.p.items():
            yield k.replace("__", "."), v


def _hf_named():
    g = torch.Generator().manual_seed(3)
    r = lambda *s: torch.randn(*s, generator=g).to(torch.bfloat16)  # noqa: E731
    return [("model.embed_tokens.weight", r(20, 8)),
            ("model.layers.0.self_attn.q_proj.weight", r(8, 8)),
            ("model.layers.0.self_attn.k_proj.weight", r(4, 8)),
            ("model.layers.0.self_attn.v_proj.weight", r(4, 8)),
            ("model.layers.0.self_attn.q_norm.weight", r(8)),
            ("model.layers.0.mlp.gate_proj.weight", r(16, 8)),
            ("model.layers.0.mlp.up_proj.weight", r(16, 8)),
            ("model.layers.0.mlp.down_proj.weight", r(8, 16)),
            ("model.norm.weight", r(8))]


def test_vllm_expected_fuses_in_order():
    named = _hf_named()
    e = _vllm_expected(named)
    d = dict(named)
    assert torch.equal(e["model.layers.0.self_attn.qkv_proj.weight"],
                       torch.cat([d["model.layers.0.self_attn.q_proj.weight"], d["model.layers.0.self_attn.k_proj.weight"],
                                  d["model.layers.0.self_attn.v_proj.weight"]], 0))
    assert e["model.layers.0.mlp.gate_up_proj.weight"].shape == (32, 8)
    assert len(e) == 6        # embed, qkv (fused), q_norm, gate_up (fused), down, norm


def test_full_sync_check_detects_one_changed_element():
    named = _hf_named()
    m = _Fused(named)
    res = full_sync_check(m, named)
    assert res["compared"] == 6 and res["equal"] == 6 and not res["mismatch"] and not res["unmapped"]
    with torch.no_grad():
        dict(m.named_parameters())["model.layers.0.self_attn.qkv_proj.weight"][9, 0] += 1   # inside k_proj
    res = full_sync_check(m, named)
    assert res["mismatch"] == ["model.layers.0.self_attn.qkv_proj.weight"] and res["equal"] == 5
