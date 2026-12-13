"""The four optimizers as per-tensor FUNCTIONS of (state, gradient) -> (update, new state). All state is fp32.

Why functional: the live step and the attribution replays (U(none), U(H), U(R), U(HR)) run the same code on
cloned state, tensor by tensor, so a replay never touches live weights, clocks or RNG and needs only one tensor's
extra memory at a time.

Conventions
  update u = weights before - weights after (so weights_after = weights - u). Every rule returns u.
  step t counts calls, starting at 1 for the first update. The scheduler is a constant learning rate.
  Weight decay is 0 for every rule.

Rules
  sgd    momentum SGD (PyTorch semantics): b = mu*b + g; u = lr*b (nesterov=False). mu = 0.9.
  adam   AdamW, weight decay 0 (PyTorch semantics): m = b1 m + (1-b1) g; v = b2 v + (1-b2) g^2;
         u = lr * (m/bc1) / (sqrt(v)/sqrt(bc2) + eps).
  soap   SOAP (Vyas et al. 2024, reference implementation github.com/nikhilvyas/SOAP): Adam in the eigenbasis
         of Shampoo's preconditioners L = E[g g^T], R = E[g^T g]. A side longer than max_precond_dim uses the
         identity. First call: initialise L, R and the eigenbasis Q from the first gradient and DO NOT update
         (as the reference). Then m (original space) and v (rotated space) as Adam; u = lr*sqrt(bc2)/bc1 *
         Q (Q^T m Q / (sqrt(v)+eps)) Q^T; then L, R absorb g; every `freq` steps Q is refreshed by one QR power
         iteration and v is re-ordered to the new basis (reference behaviour). 1-D tensors: no preconditioner
         (reference default precondition_1d=False), so Adam with SOAP's clock and first-step skip.
  muon   Muon (Jordan et al. 2024) for 2-D hidden matrices: b = lerp(b, g, 1-mu); n = lerp(g, b, mu) (Nesterov);
         O = NewtonSchulz5(n) in fp32; u = lr * 0.2*sqrt(max(rows, cols)) * O (Moonshot RMS matching, so the
         Adam learning rate scale applies). Embedding/LM head (tied) and 1-D tensors fall back to AdamW with
         the Adam settings (`fallback`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

NS_COEF = (3.4445, -4.7750, 2.0315)


@dataclass
class OptConfig:
    rule: str
    lr: float
    momentum: float = 0.9          # sgd
    nesterov: bool = False         # sgd
    betas: tuple = (0.9, 0.999)    # adam, soap, muon fallback
    eps: float = 1e-8
    soap_shampoo_beta: float = 0.95
    soap_freq: int = 10
    soap_max_precond_dim: int = 10000
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    muon_scale: float = 0.2
    fallback_lr: float | None = None   # muon fallback AdamW lr (default: lr)

    def record(self) -> dict:
        return dict(self.__dict__)


# ------------------------------------------------------------------------------------------------
# Which rule applies to a tensor
# ------------------------------------------------------------------------------------------------

def group_of(name: str, p: torch.Tensor, cfg: OptConfig) -> str:
    """'matrix' tensors get the main rule; 'fallback' tensors get AdamW under Muon. For sgd/adam/soap every
    tensor is 'matrix' or 'vector' (diagnostic label only)."""
    if cfg.rule == "muon":
        if p.ndim == 2 and "embed" not in name and "lm_head" not in name:
            return "matrix"
        return "fallback"
    return "matrix" if p.ndim == 2 else "vector"


def init_state(p: torch.Tensor, group: str, cfg: OptConfig, device=None) -> dict:
    dev = device or p.device
    z = lambda: torch.zeros(p.shape, dtype=torch.float32, device=dev)
    if cfg.rule == "sgd":
        return {"b": z()}
    if cfg.rule == "adam" or (cfg.rule == "muon" and group == "fallback"):
        return {"m": z(), "v": z()}
    if cfg.rule == "muon":
        return {"b": z()}
    if cfg.rule == "soap":
        st = {"m": z(), "v": z(), "init": torch.zeros((), dtype=torch.int64, device=dev)}
        if p.ndim == 2:
            for side, d in (("L", p.shape[0]), ("R", p.shape[1])):
                if d <= cfg.soap_max_precond_dim:
                    st["GG" + side] = torch.zeros((d, d), dtype=torch.float32, device=dev)
                    st["Q" + side] = torch.zeros((d, d), dtype=torch.float32, device=dev)
        return st
    raise ValueError(cfg.rule)


def clone_state(st: dict) -> dict:
    return {k: v.clone() for k, v in st.items()}


# ------------------------------------------------------------------------------------------------
# Rules. Each: update(state, g, t, cfg, group) -> u ; mutates `state` in place (pass a clone for replays).
# t = global step count (1-based), shared by all tensors (one clock per run).
# ------------------------------------------------------------------------------------------------

def _adam(st, g, t, b1, b2, eps, lr, aux=None):
    st["m"].mul_(b1).add_(g, alpha=1 - b1)
    st["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
    bc1, bc2 = 1 - b1 ** t, 1 - b2 ** t
    den = (st["v"].sqrt() / math.sqrt(bc2)).add_(eps)
    u = st["m"].div(den).mul_(lr / bc1)
    ua = {k: a.div(den).mul_(lr / bc1) for k, a in (aux or {}).items()}
    return u, ua


def adam_denominator(st, t, b2, eps, pre_step: bool):
    """Bias-corrected RMS + eps. pre_step=True: the denominator BEFORE this step's gradient (clock t-1)."""
    tt = t - 1 if pre_step else t
    if tt < 1:
        return None
    return (st["v"].sqrt() / math.sqrt(1 - b2 ** tt)).add_(eps)


def newton_schulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Orthogonalise G (fp32 throughout; the reference uses bf16). Returns ~U V^T."""
    a, b, c = NS_COEF
    X = G.float()
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X.T if tr else X


def _soap_project(st, x, back=False):
    """Rotate x into the eigenbasis (Q_L^T x Q_R), or back (Q_L x Q_R^T)."""
    if "QL" in st:
        x = (st["QL"] @ x) if back else (st["QL"].T @ x)
    if "QR" in st:
        x = (x @ st["QR"].T) if back else (x @ st["QR"])
    return x


def _soap_update_gg(st, g, beta):
    if "GGL" in st:
        st["GGL"].lerp_(g @ g.T, 1 - beta)
    if "GGR" in st:
        st["GGR"].lerp_(g.T @ g, 1 - beta)


EIGH_FALLBACKS = []    # (shape, error) of each fp64 fallback; run.py logs it. Empty in every Phase A run.


def _eigh_basis(M):
    A = M + 1e-30 * torch.eye(M.shape[0], device=M.device, dtype=M.dtype)
    try:
        _, Q = torch.linalg.eigh(A)
    except RuntimeError as e:          # torch.linalg.LinAlgError (no convergence) subclasses RuntimeError
        # Fallback only where fp32 would crash the run: the same decomposition in fp64, cast back. When fp32
        # succeeds (every Phase A run) the result is bit-identical to before.
        EIGH_FALLBACKS.append((tuple(M.shape), f"{type(e).__name__}: {str(e)[:200]}"))
        _, Q = torch.linalg.eigh(A.double())
        Q = Q.to(M.dtype)
    return torch.flip(Q, [1])


def _soap_refresh(st):
    """One QR power iteration per side (reference get_orthogonal_matrix_QR), re-ordering v to the new basis."""
    v = st["v"]
    for side, dim in (("L", 0), ("R", 1)):
        if "GG" + side not in st:
            continue
        GG, Q = st["GG" + side], st["Q" + side]
        est = torch.diag(Q.T @ GG @ Q)
        order = torch.argsort(est, descending=True)
        Q = Q[:, order]
        v = v.index_select(dim, order)
        power = GG @ Q
        Qn, _ = torch.linalg.qr(power)
        st["Q" + side] = Qn
    st["v"] = v


def update(st: dict, g: torch.Tensor, t: int, cfg: OptConfig, group: str, aux: dict | None = None):
    """Returns (u, aux_u). aux maps names to task momenta that are already updated with the task's gradient
    (Adam/SOAP: EMA with beta1; SGD: mu*b + g). Each aux momentum is mapped to its update through the SAME
    realized transform (denominator, eigenbasis, step size) as the live momentum, so for linear-in-momentum
    rules the task parts add up to u exactly. Muon matrices are nonlinear: aux_u is empty (use replays)."""
    r = cfg.rule
    if r == "sgd":
        st["b"].mul_(cfg.momentum).add_(g)
        if cfg.nesterov:
            return g.add(st["b"], alpha=cfg.momentum).mul(cfg.lr), {}
        return st["b"].mul(cfg.lr), {k: a.mul(cfg.lr) for k, a in (aux or {}).items()}
    if r == "adam":
        return _adam(st, g, t, cfg.betas[0], cfg.betas[1], cfg.eps, cfg.lr, aux)
    if r == "muon":
        if group == "fallback":
            return _adam(st, g, t, cfg.betas[0], cfg.betas[1], cfg.eps, cfg.fallback_lr or cfg.lr, aux)
        st["b"].lerp_(g, 1 - cfg.muon_momentum)
        n = g.lerp(st["b"], cfg.muon_momentum)
        Om = newton_schulz5(n, cfg.muon_ns_steps)
        return Om.mul_(cfg.lr * cfg.muon_scale * math.sqrt(max(g.shape[0], g.shape[1]))), {}
    if r == "soap":     # 1-D tensors: no preconditioner (reference precondition_1d=False), same clock and skip
        b1, b2 = cfg.betas
        if int(st["init"]) == 0:
            _soap_update_gg(st, g, cfg.soap_shampoo_beta)
            for side in ("L", "R"):
                if "GG" + side in st:
                    st["Q" + side] = _eigh_basis(st["GG" + side])
            st["init"].fill_(1)
            return torch.zeros_like(g), {k: torch.zeros_like(g) for k in (aux or {})}
        k = t - 1          # SOAP's own clock starts after the skipped first call
        gp = _soap_project(st, g)
        st["m"].mul_(b1).add_(g, alpha=1 - b1)
        st["v"].mul_(b2).addcmul_(gp, gp, value=1 - b2)
        den = st["v"].sqrt().add_(cfg.eps)
        step = cfg.lr * math.sqrt(1 - b2 ** k) / (1 - b1 ** k)
        u = _soap_project(st, _soap_project(st, st["m"]) / den, back=True).mul_(step)
        ua = {kk: _soap_project(st, _soap_project(st, a) / den, back=True).mul_(step) for kk, a in (aux or {}).items()}
        _soap_update_gg(st, g, cfg.soap_shampoo_beta)
        if k % cfg.soap_freq == 0:
            _soap_refresh(st)
        return u, ua
    raise ValueError(r)


def task_momentum_update(ds: dict, gH: torch.Tensor, cfg: OptConfig, group: str, scale: float = 1.0):
    """Advance the math-only momentum with the clipped math gradient scale*gH, mirroring the live rule."""
    if cfg.rule == "sgd":
        ds["bH"].mul_(cfg.momentum).add_(gH, alpha=scale)
        return ds["bH"]
    if cfg.rule == "muon" and group == "matrix":
        ds["bH"].mul_(cfg.muon_momentum).add_(gH, alpha=(1 - cfg.muon_momentum) * scale)
        return None
    ds["mH"].mul_(cfg.betas[0]).add_(gH, alpha=(1 - cfg.betas[0]) * scale)
    return ds["mH"]


def soap_transform(st: dict, x: torch.Tensor, eps: float) -> torch.Tensor | None:
    """Frozen pre-step SOAP transform of a gradient-like x: rotate, divide by sqrt(v)+eps (rotated space)."""
    if int(st.get("init", torch.tensor(0))) == 0:
        return None
    return _soap_project(st, x) / (st["v"].sqrt() + eps)
