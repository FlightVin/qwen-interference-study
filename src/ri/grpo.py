"""GRPO trainer of study s01, ported from phase 2 (`previous-phases/qwen-interference-study-phase-2/ri/grpo.py`).

Objective per step: L = -(1/32) * sum over attempts of mean_t min(r_t A, clip(r_t, 0.8, 1.2) A),
A = (reward - group mean) / (group std + 1e-6), r_t = pi(token) / pi_old(token); no KL or entropy term.
AdamW (lr 2e-6, betas 0.9/0.999, eps 1e-8, no weight decay); weights and state in fp32; forward and
backward under bf16 autocast.

What is new against phase 2 (PROJECT.md sections 4, 6 and 8):
- The two tasks' gradients are computed by two backward passes and kept apart exactly (fp32), so the hard
  gradient is exact, not "total minus a bf16 copy of the companion gradient".
- `separate=True`: two Adam states (hard, companion) with the same betas and eps. Each task's gradient is
  clipped on its own to `max_norm`, each state steps on its own gradient (zeros included), and the weights
  receive the sum of the two Adam steps. Both states step at every step, so their step counters are equal
  (one shared counter for the bias correction). Because weight decay is 0, the Adam step does not depend on
  the weights, so stepping the two optimizers one after the other applies exactly
  theta <- theta - lr * (mh_hat/(sqrt(vh_hat)+eps) + mc_hat/(sqrt(vc_hat)+eps)).
- `max_norm=None`: no gradient-norm clipping.
- `lr_mult`: the learning rate of a step is base_lr * lr_mult.
- `skip_if_no_hard=True` (arm `hevent`): if no hard group of the step has a gradient, the optimizer is not
  called; weights, moments and step counter stay unchanged.
- Update split: shared state: a running companion first moment m^c (fp32) gives the companion part
  -lr (m^c/bc1)/den and the hard part is the rest (m = m^h + m^c by linearity). Separate states: each state's
  own Adam step. Both are computed from the optimizer state after the step, which is exactly the applied step.
- Hard share (PROJECT.md section 3): cumulative and beta2-weighted, overall and per layer, from the squared
  norms of each task's gradient as it enters the optimizer (after clipping).
- Puzzle direction d_P beside the hard direction d_H.
"""

from __future__ import annotations

import math
import os
import re
import time

LOGP_CHUNK = int(os.environ.get("RI_LOGP_CHUNK", "1024"))
CLIP = 0.2            # PPO ratio clip: 0.8-1.2
LOSS_DIVISOR = 32.0   # in every run, including runs with one task (PROJECT.md section 4)
CHUNK_ELEMS = 1 << 24


def advantages(rewards: list[float]) -> list[float]:
    n = len(rewards)
    mu = sum(rewards) / n
    sd = math.sqrt(sum((r - mu) ** 2 for r in rewards) / n)
    return [(r - mu) / (sd + 1e-6) for r in rewards]


def clip_coef(norm: float, max_norm: float | None) -> float:
    """torch.nn.utils.clip_grad_norm_'s coefficient: min(1, max_norm / (norm + 1e-6))."""
    if max_norm is None:
        return 1.0
    return min(1.0, max_norm / (norm + 1e-6))


def layer_of(name: str) -> str:
    m = re.search(r"layers\.(\d+)\.", name)
    if m:
        return f"L{int(m.group(1)):02d}"
    if "embed" in name:
        return "embed"
    if "lm_head" in name:
        return "head"
    return "norm"


def _flat(x):
    return x.reshape(-1) if x is not None else None


class Trainer:
    def __init__(self, model=None, lr: float = 2e-6, betas=(0.9, 0.999), eps: float = 1e-8,
                 max_norm: float | None = 1.0, separate: bool = False, has_comp: bool = True,
                 device: str | None = None, autocast: bool = True):
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if model is None:
            from transformers import AutoModelForCausalLM

            from ri import config

            model = AutoModelForCausalLM.from_pretrained(config.MODEL_ID, revision=config.MODEL_REVISION,
                                                         dtype=torch.float32)
        self.model = model.to(self.device)
        self.model.gradient_checkpointing_enable()
        self.model.config.use_cache = False
        self.model.train()
        self.named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        self.params = [p for _, p in self.named]
        self.layers = [layer_of(n) for n, _ in self.named]
        self.layer_names = sorted(set(self.layers))
        self.n_weights = sum(p.numel() for p in self.params)
        self.base_lr, self.betas, self.eps = lr, tuple(betas), eps
        self.max_norm, self.separate, self.has_comp = max_norm, separate, has_comp
        fused = self.device == "cuda"
        mk = lambda: torch.optim.AdamW(self.params, lr=lr, betas=tuple(betas), eps=eps, weight_decay=0.0,
                                       fused=fused if fused else None)
        self.opt = mk()                              # shared state, or the hard state when separate
        self.opt_c = mk() if separate else None      # companion state
        self.autocast = autocast and self.device == "cuda"
        self.d_H = self.d_P = None                   # directions (bf16 lists), or None
        self.d_H_round = self.d_P_round = None
        self.dd = {"H": None, "P": None}             # squared norms of the directions, per layer
        self.lik_dir = self.lik_dir_P = None
        self.comp_m = None                           # shared state only: running companion first moment
        # step counter and hard-share accumulators: [cum_h, cum_c, ema_h, ema_c], overall and per layer
        self.acc = {"t": 0, "all": [0.0, 0.0, 0.0, 0.0], "layers": {L: [0.0, 0.0, 0.0, 0.0] for L in self.layer_names}}

    # ---- log-probabilities ---------------------------------------------------------------------
    def _ctx(self):
        import contextlib

        torch = self.torch
        return torch.autocast("cuda", dtype=torch.bfloat16) if self.autocast else contextlib.nullcontext()

    def token_logps(self, prompt_ids: list[int], comp_ids: list[int], grad: bool, entropy: bool = False):
        """Per-token log-probabilities of comp_ids given prompt_ids (fp32 tensor [T]); with
        entropy=True also the summed token entropy (float, no gradient)."""
        torch = self.torch
        from torch.utils.checkpoint import checkpoint

        ids = torch.tensor([list(prompt_ids) + list(comp_ids)], device=self.device)
        tgt = ids[0, len(prompt_ids):]
        P = len(prompt_ids)
        with torch.set_grad_enabled(grad), self._ctx():
            hidden = self.model.model(input_ids=ids).last_hidden_state[0, P - 1:-1]

            def part(h, t):
                lg = self.model.lm_head(h).float()
                return lg.gather(1, t[:, None])[:, 0] - torch.logsumexp(lg, dim=1)

            pieces, ent = [], 0.0
            for s in range(0, hidden.shape[0], LOGP_CHUNK):
                h, t = hidden[s:s + LOGP_CHUNK], tgt[s:s + LOGP_CHUNK]
                pieces.append(checkpoint(part, h, t, use_reentrant=False) if grad else part(h, t))
                if entropy:
                    with torch.no_grad():
                        lg = self.model.lm_head(h.detach()).float()
                        lp = torch.log_softmax(lg, dim=1)
                        ent += float(-(lp.exp() * lp).sum())
            lp = torch.cat(pieces)
        return (lp, ent) if entropy else lp

    # ---- GRPO loss -----------------------------------------------------------------------------
    def _backward_groups(self, groups: list[dict], old: dict | None) -> dict:
        """groups: [{"attempts": [{"prompt_token_ids", "token_ids", "correct"}], "key"}]; backward of
        this part of the loss (adds to .grad). old: {(key, i): old per-token logps} or None (on-policy)."""
        torch = self.torch
        st = {"attempts": 0, "loss": 0.0, "clipped_tokens": 0, "tokens": 0, "ratio_max": 1.0}
        for g in groups:
            A = advantages([float(a["correct"]) for a in g["attempts"]])
            for i, (a, adv) in enumerate(zip(g["attempts"], A)):
                if abs(adv) < 1e-12 or not a["token_ids"]:
                    continue
                lp = self.token_logps(a["prompt_token_ids"], a["token_ids"], grad=True)
                ref = old[(g["key"], i)].to(lp.device) if old is not None else lp.detach()
                ratio = torch.exp(lp - ref)
                surr = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * adv)
                loss = -surr.mean() / LOSS_DIVISOR
                loss.backward()
                st["attempts"] += 1
                st["loss"] += float(loss.detach())
                with torch.no_grad():
                    st["clipped_tokens"] += int(((ratio - 1).abs() > CLIP).sum())
                    st["tokens"] += ratio.numel()
                    st["ratio_max"] = max(st["ratio_max"], float(ratio.max()))
        st["clipped_frac"] = st["clipped_tokens"] / st["tokens"] if st["tokens"] else None
        st["arrived"] = st["attempts"] > 0
        return st

    def old_logps_and_entropy(self, groups: list[dict], want_old: set) -> tuple[dict, dict]:
        """No-grad pass over every attempt: per-attempt mean token entropy for all; per-token
        log-probabilities (CPU) for groups whose key is in want_old."""
        old, ent = {}, {}
        for g in groups:
            for i, a in enumerate(g["attempts"]):
                if not a["token_ids"]:
                    continue
                lp, e = self.token_logps(a["prompt_token_ids"], a["token_ids"], grad=False, entropy=True)
                ent[(g["key"], i)] = e / len(a["token_ids"])
                if g["key"] in want_old:
                    old[(g["key"], i)] = lp.detach().float().cpu()
        return old, ent

    def _take_grads(self):
        """Move the accumulated .grad tensors out (fp32, zeros where None) and clear .grad."""
        torch = self.torch
        g = [p.grad if p.grad is not None else torch.zeros_like(p) for p in self.params]
        for p in self.params:
            p.grad = None
        return g

    # ---- one optimizer step ----------------------------------------------------------------------
    def step(self, comp_groups: list[dict], hard_groups: list[dict], old: dict | None, lr_mult: float = 1.0,
             skip_if_no_hard: bool = False) -> tuple[dict, dict]:
        """One optimizer step on (companion + hard) groups. Returns (diag, per_layer): diag holds the
        scalars of PROJECT.md section 8 for this step; per_layer holds per-layer values (for the
        compressed per-step file)."""
        t0 = time.time()
        for p in self.params:
            p.grad = None
        cs = self._backward_groups(comp_groups, old)
        g_c = self._take_grads() if cs["attempts"] else None
        hs = self._backward_groups(hard_groups, old)
        g_h = self._take_grads() if hs["attempts"] else None
        diag, per_layer = self.apply_gradients(g_h, g_c, lr_mult=lr_mult, skip_if_no_hard=skip_if_no_hard)
        diag["hard"].update(hs)
        diag["comp"].update(cs)
        diag["seconds"] = round(time.time() - t0, 2)
        return diag, per_layer

    def apply_gradients(self, g_h, g_c, lr_mult: float = 1.0, skip_if_no_hard: bool = False):
        """Clip, step the optimizer(s), and measure. g_h, g_c: lists of fp32 tensors (one per parameter)
        or None (no gradient: exactly zero). Used by step() and directly by the unit tests."""
        torch = self.torch
        b1, b2 = self.betas
        pre, extra = self._pre_step_stats(g_h, g_c)   # per layer, from the state before the step
        S = {k: sum(v[k] for v in pre.values()) for k in next(iter(pre.values()))}
        S.update(extra)
        nh, nc = math.sqrt(S["hh"]), math.sqrt(S["cc"])
        if self.separate:
            coef_h, coef_c = clip_coef(nh, self.max_norm), clip_coef(nc, self.max_norm)
            norm_total = math.sqrt(max(S["hh"] + S["cc"] + 2 * S["hc"], 0.0))
        else:
            norm_total = math.sqrt(max(S["hh"] + S["cc"] + 2 * S["hc"], 0.0))
            coef_h = coef_c = clip_coef(norm_total, self.max_norm)
        c = lambda num, a, b: num / math.sqrt(a * b) if a > 0 and b > 0 else None
        diag = {
            "t": self.acc["t"] + 1, "lr": self.base_lr * lr_mult, "lr_mult": lr_mult,
            "hard": {"norm_pre": nh, "coef": coef_h, "sq_in": coef_h ** 2 * S["hh"]},
            "comp": {"norm_pre": nc, "coef": coef_c, "sq_in": coef_c ** 2 * S["cc"]},
            "norm_total_pre": norm_total,
            "cos_hc": c(S["hc"], S["hh"], S["cc"]),
            "cos_hc_adam": c(S["ahc"], S["ahh"], S["acc"]) if S["adam_ok"] else None,
            "cos_h_dH": c(S["hdH"], S["hh"], S["dHdH"]), "cos_c_dH": c(S["cdH"], S["cc"], S["dHdH"]),
            "cos_h_dH_adam": c(S["ahdH"], S["ahh"], S["dHdH"]) if S["adam_ok"] else None,
            "cos_c_dH_adam": c(S["acdH"], S["acc"], S["dHdH"]) if S["adam_ok"] else None,
            "cos_h_dP": c(S["hdP"], S["hh"], S["dPdP"]), "cos_c_dP": c(S["cdP"], S["cc"], S["dPdP"]),
            "skipped": False,
        }
        per_layer = {L: {"gh2": v["hh"], "gc2": v["cc"]} for L, v in pre.items()}
        if skip_if_no_hard and g_h is None:
            # arm hevent: no optimizer call; weights, moments and step counter unchanged
            diag["skipped"] = True
            diag["update"] = None
            diag["share"] = self._share()
            return diag, per_layer

        # hard share accumulators (squared norms as they enter the optimizer)
        self.acc["t"] += 1
        self._accumulate(self.acc["all"], coef_h ** 2 * S["hh"], coef_c ** 2 * S["cc"], b2)
        for L, v in pre.items():
            self._accumulate(self.acc["layers"][L], coef_h ** 2 * v["hh"], coef_c ** 2 * v["cc"], b2)
        diag["share"] = self._share()

        lr = self.base_lr * lr_mult
        for o in (self.opt, self.opt_c):
            if o is not None:
                for grp in o.param_groups:
                    grp["lr"] = lr
        zero = lambda i: torch.zeros_like(self.params[i])
        with torch.no_grad():
            if self.separate:
                for i, p in enumerate(self.params):
                    p.grad = g_h[i].mul_(coef_h) if g_h is not None else zero(i)
                self.opt.step()
                g_h = None
                for i, p in enumerate(self.params):
                    p.grad = g_c[i].mul_(coef_c) if g_c is not None else zero(i)
                self.opt_c.step()
                g_c = None
            else:
                if self.has_comp and self.comp_m is None:
                    self.comp_m = [torch.zeros_like(p) for p in self.params]
                if self.comp_m is not None:   # m^c <- b1 m^c + (1 - b1) * coef * g_c (before g_c is reused)
                    for i, m in enumerate(self.comp_m):
                        m.mul_(b1)
                        if g_c is not None:
                            m.add_(g_c[i], alpha=(1 - b1) * coef_c)
                for i, p in enumerate(self.params):   # total gradient, built in place
                    if g_h is not None and g_c is not None:
                        g = g_h[i].add_(g_c[i])
                        g_c[i] = None
                    elif g_h is not None:
                        g = g_h[i]
                    elif g_c is not None:
                        g = g_c[i]
                    else:
                        g = zero(i)
                    p.grad = g.mul_(coef_h)
                g_h = g_c = None
                self.opt.step()
        for p in self.params:
            p.grad = None
        post = self._post_step_stats(lr)
        U = {k: sum(v[k] for v in post.values()) for k in next(iter(post.values()))}
        diag["update"] = {
            "norm_total": math.sqrt(U["uu"]), "norm_hard": math.sqrt(U["uhuh"]), "norm_comp": math.sqrt(U["ucuc"]),
            "frac_lr_sqrtN": math.sqrt(U["uu"]) / (lr * math.sqrt(self.n_weights)) if lr > 0 else None,
            "cos_hard_comp": c(U["uhuc"], U["uhuh"], U["ucuc"]),
            "dH_total": U["dHuh"] + U["dHuc"], "dH_hard": U["dHuh"], "dH_comp": U["dHuc"],
            "dP_total": U["dPuh"] + U["dPuc"], "dP_hard": U["dPuh"], "dP_comp": U["dPuc"],
            "has_dH": self.d_H is not None, "has_dP": self.d_P is not None,
        }
        diag["adam"] = {"h": {"m_norm": math.sqrt(U["mh2"]), "sqrt_vhat_mean": U["svh"] / self.n_weights}}
        if self.separate:
            diag["adam"]["c"] = {"m_norm": math.sqrt(U["mc2"]), "sqrt_vhat_mean": U["svc"] / self.n_weights}
        elif self.comp_m is not None:
            diag["adam"]["comp_m_norm"] = math.sqrt(U["mc2"])
        for L, v in post.items():
            per_layer[L].update(uh2=v["uhuh"], uc2=v["ucuc"], uu=v["uu"], dHuh=v["dHuh"], dHuc=v["dHuc"])
        return diag, per_layer

    @staticmethod
    def _accumulate(a, eh, ec, b2):
        a[0] += eh
        a[1] += ec
        a[2] = b2 * a[2] + (1 - b2) * eh
        a[3] = b2 * a[3] + (1 - b2) * ec

    def _share(self) -> dict:
        """Hard share now: cumulative and beta2-weighted (the bias correction cancels in the ratio)."""
        def sh(a, i):
            tot = a[i] + a[i + 1]
            return a[i] / tot if tot > 0 else None
        a = self.acc["all"]
        return {"cum": sh(a, 0), "b2": sh(a, 2)}

    def share_per_layer(self) -> dict:
        return {L: [self._sh(a, 0), self._sh(a, 2)] for L, a in self.acc["layers"].items()}

    @staticmethod
    def _sh(a, i):
        tot = a[i] + a[i + 1]
        return a[i] / tot if tot > 0 else None

    def _bc(self, opt, p):
        st = opt.state.get(p, {})
        if "step" not in st:
            return None
        t = float(st["step"])
        b1, b2 = self.betas
        return 1 - b1 ** t, 1 - b2 ** t

    def _pre_step_stats(self, g_h, g_c) -> dict:
        """Per-layer sums before the step: |g_h|^2, |g_c|^2, <g_h,g_c>, projections on d_H and d_P, and the
        same after Adam's per-weight rescaling g / (sqrt(v_hat) + eps) with the state before the step (in
        separate-state runs each task's own state)."""
        torch = self.torch
        eps = self.eps
        K = ("hh", "cc", "hc", "hdH", "cdH", "hdP", "cdP", "ahh", "acc", "ahc", "ahdH", "acdH")
        none = [None] * len(self.params)
        acc = {}
        adam_ok = True
        dot = lambda a, b: torch.dot(a, b).double()
        with torch.no_grad():
            for i, (L, p) in enumerate(zip(self.layers, self.params)):
                a = acc.setdefault(L, {k: torch.zeros((), dtype=torch.float64, device=p.device) for k in K})
                bch = self._bc(self.opt, p)
                bcc = self._bc(self.opt_c, p) if self.separate else bch
                if bch is None or bcc is None:
                    adam_ok = False
                vh = _flat(self.opt.state[p]["exp_avg_sq"]) if bch is not None else None
                vc = (_flat(self.opt_c.state[p]["exp_avg_sq"]) if self.separate else vh) if bcc is not None else None
                GH, GC = _flat((g_h or none)[i]), _flat((g_c or none)[i])
                DH, DP = _flat((self.d_H or none)[i]), _flat((self.d_P or none)[i])
                n = p.numel()
                for s in range(0, n, CHUNK_ELEMS):
                    sl = slice(s, s + CHUNK_ELEMS)
                    gh = GH[sl] if GH is not None else None
                    gc = GC[sl] if GC is not None else None
                    dh = DH[sl].float() if DH is not None else None
                    dp = DP[sl].float() if DP is not None else None
                    if gh is not None:
                        a["hh"] += dot(gh, gh)
                        if dh is not None:
                            a["hdH"] += dot(gh, dh)
                        if dp is not None:
                            a["hdP"] += dot(gh, dp)
                    if gc is not None:
                        a["cc"] += dot(gc, gc)
                        if dh is not None:
                            a["cdH"] += dot(gc, dh)
                        if dp is not None:
                            a["cdP"] += dot(gc, dp)
                    if gh is not None and gc is not None:
                        a["hc"] += dot(gh, gc)
                    if adam_ok and vh is not None:
                        ah = gh / ((vh[sl] / bch[1]).sqrt() + eps) if gh is not None else None
                        ac = gc / ((vc[sl] / bcc[1]).sqrt() + eps) if gc is not None else None
                        if ah is not None:
                            a["ahh"] += dot(ah, ah)
                            if dh is not None:
                                a["ahdH"] += dot(ah, dh)
                        if ac is not None:
                            a["acc"] += dot(ac, ac)
                            if dh is not None:
                                a["acdH"] += dot(ac, dh)
                        if ah is not None and ac is not None:
                            a["ahc"] += dot(ah, ac)
        out = {L: {k: float(v) for k, v in a.items()} for L, a in acc.items()}
        extra = {"dHdH": sum(self.dd["H"].values()) if self.dd["H"] else 0.0,
                 "dPdP": sum(self.dd["P"].values()) if self.dd["P"] else 0.0, "adam_ok": adam_ok}
        return out, extra

    def _post_step_stats(self, lr: float) -> dict:
        """Per-layer sums from the state after the step, which define exactly the applied update
        u = -lr (m/bc1) / (sqrt(v/bc2) + eps) (weight decay 0). Shared: u_c from m^c, u_h = u - u_c.
        Separate: u_h, u_c from each state."""
        torch = self.torch
        eps = self.eps
        K = ("uu", "uhuh", "ucuc", "uhuc", "dHuh", "dHuc", "dPuh", "dPuc", "mh2", "mc2", "svh", "svc")
        none = [None] * len(self.params)
        acc = {}
        dot = lambda a, b: torch.dot(a, b).double()
        with torch.no_grad():
            for i, (L, p) in enumerate(zip(self.layers, self.params)):
                a = acc.setdefault(L, {k: torch.zeros((), dtype=torch.float64, device=p.device) for k in K})
                sh = self.opt.state[p]
                bch = self._bc(self.opt, p)
                Mh, Vh = _flat(sh["exp_avg"]), _flat(sh["exp_avg_sq"])
                if self.separate:
                    sc = self.opt_c.state[p]
                    bcc = self._bc(self.opt_c, p)
                    Mc, Vc = _flat(sc["exp_avg"]), _flat(sc["exp_avg_sq"])
                else:
                    Mc = _flat(self.comp_m[i]) if self.comp_m is not None else None
                DH, DP = _flat((self.d_H or none)[i]), _flat((self.d_P or none)[i])
                for s in range(0, p.numel(), CHUNK_ELEMS):
                    sl = slice(s, s + CHUNK_ELEMS)
                    sv = (Vh[sl] / bch[1]).sqrt()
                    a["svh"] += sv.double().sum()
                    den = sv.add_(eps)
                    m = Mh[sl]
                    a["mh2"] += dot(m, m)
                    if self.separate:
                        svc = (Vc[sl] / bcc[1]).sqrt()
                        a["svc"] += svc.double().sum()
                        uh = (-lr / bch[0]) * m / den
                        mc = Mc[sl]
                        a["mc2"] += dot(mc, mc)
                        uc = (-lr / bcc[0]) * mc / svc.add_(eps)
                        u = uh + uc
                    else:
                        u = (-lr / bch[0]) * m / den
                        if Mc is not None:
                            mc = Mc[sl]
                            a["mc2"] += dot(mc, mc)
                            uc = (-lr / bch[0]) * mc / den
                            uh = u - uc
                        else:
                            uc, uh = None, u
                    a["uu"] += dot(u, u)
                    a["uhuh"] += dot(uh, uh)
                    if uc is not None:
                        a["ucuc"] += dot(uc, uc)
                        a["uhuc"] += dot(uh, uc)
                    if DH is not None:
                        dh = DH[sl].float()
                        a["dHuh"] += dot(dh, uh)
                        if uc is not None:
                            a["dHuc"] += dot(dh, uc)
                    if DP is not None:
                        dp = DP[sl].float()
                        a["dPuh"] += dot(dp, uh)
                        if uc is not None:
                            a["dPuc"] += dot(dp, uc)
        return {L: {k: float(v) for k, v in a.items()} for L, a in acc.items()}

    def update_vectors(self, lr: float):
        """(u_hard, u_comp) as lists of fp32 tensors, from the state after the last step (unit tests)."""
        torch = self.torch
        uh, uc = [], []
        for i, p in enumerate(self.params):
            sh = self.opt.state[p]
            bch = self._bc(self.opt, p)
            den = (sh["exp_avg_sq"] / bch[1]).sqrt() + self.eps
            u = (-lr / bch[0]) * sh["exp_avg"] / den
            if self.separate:
                sc = self.opt_c.state[p]
                bcc = self._bc(self.opt_c, p)
                c = (-lr / bcc[0]) * sc["exp_avg"] / ((sc["exp_avg_sq"] / bcc[1]).sqrt() + self.eps)
                uh.append(u)
                uc.append(c)
            elif self.comp_m is not None:
                c = (-lr / bch[0]) * self.comp_m[i] / den
                uh.append(u - c)
                uc.append(c)
            else:
                uh.append(u)
                uc.append(torch.zeros_like(u))
        return uh, uc

    # ---- directions and likelihood --------------------------------------------------------------
    def direction(self, sols: dict, round_: int, which: str = "H"):
        """sols: {problem_id: [(prompt_ids, answer_ids), ...]}. Sets d_H (which="H") or d_P ("P"): the
        ascent gradient of the mean token log-likelihood of the answers, each problem weighted equally
        (bf16, on this device). Returns the objective's value at the current weights."""
        torch = self.torch
        for p in self.params:
            p.grad = None
        n = len(sols)
        obj = 0.0
        for pid, seqs in sols.items():
            for pr, c in seqs:
                lp = self.token_logps(pr, c, grad=True)
                term = lp.mean() / (n * len(seqs))
                (-term).backward()
                obj += float(term.detach())
        d = [(-p.grad).detach().to(torch.bfloat16).clone() if p.grad is not None else None for p in self.params]
        for p in self.params:
            p.grad = None
        dd = {}
        with torch.no_grad():
            for L, x in zip(self.layers, d):
                if x is not None:
                    xf = x.float().reshape(-1)
                    dd[L] = dd.get(L, 0.0) + float(torch.dot(xf, xf).double())
        if which == "H":
            self.d_H, self.d_H_round, self.lik_dir = d, round_, obj
        else:
            self.d_P, self.d_P_round, self.lik_dir_P = d, round_, obj
        self.dd[which] = dd
        return obj

    def offload_directions(self, to_cpu: bool):
        dev = "cpu" if to_cpu else self.device
        for attr in ("d_H", "d_P"):
            d = getattr(self, attr)
            if d is not None:
                setattr(self, attr, [x.to(dev) if x is not None else None for x in d])

    def likelihood_seqs(self, sols: dict) -> dict:
        """Mean token log-likelihood of every answer: {problem_id: [value per answer]}, no gradient."""
        return {pid: [float(self.token_logps(p, c, grad=False).mean()) for p, c in seqs] for pid, seqs in sols.items()}

    def likelihood(self, sols: dict) -> dict:
        """Mean token log-likelihood per problem (mean over its answers), no gradient."""
        out = {}
        for pid, seqs in sols.items():
            vals = [float(self.token_logps(p, c, grad=False).mean()) for p, c in seqs]
            out[pid] = sum(vals) / len(vals)
        return out

    # ---- weights: distance from base, movement -------------------------------------------------
    def snapshot_weights_cpu(self):
        """fp32 copies of the weights in CPU memory (pinned when possible)."""
        out = []
        for p in self.params:
            x = p.detach().to("cpu", copy=True)
            if self.device == "cuda":
                try:
                    x = x.pin_memory()
                except Exception:
                    pass
            out.append(x)
        return out

    def weight_stats(self, base: list, prev: list) -> dict:
        """|theta - theta_0|, |theta - theta_prev|, and the fraction of weights whose bf16 copy changed since
        prev; then prev <- theta (in place)."""
        torch = self.torch
        d0 = dm = 0.0
        changed = 0
        with torch.no_grad():
            for p, b, q in zip(self.params, base, prev):
                bb = b.to(p.device, non_blocking=True)
                d0 += float(torch.sum((p - bb).double() ** 2))
                qq = q.to(p.device, non_blocking=True)
                dm += float(torch.sum((p - qq).double() ** 2))
                changed += int((p.to(torch.bfloat16) != qq.to(torch.bfloat16)).sum())
                q.copy_(p.detach())
        return {"dist_base": math.sqrt(d0), "move_round": math.sqrt(dm), "frac_bf16_changed": changed / self.n_weights}

    # ---- weights for vLLM, checkpoints ---------------------------------------------------------
    def weights_for_vllm(self):
        for n, p in self.model.named_parameters():
            yield n, p.detach().to(self.torch.bfloat16)

    def save(self, path: str, meta: dict):
        """Exact resumable checkpoint (fp32 weights, optimizer state(s), companion momentum, accumulators,
        RNG). Atomic: written to path + '.tmp', then renamed. torch.save copies GPU storages to the CPU one
        at a time, so no full CPU copy is needed."""
        torch = self.torch
        tmp = path + ".tmp"
        ck = {"model": self.model.state_dict(), "opt": self.opt.state_dict(),
              "opt_c": self.opt_c.state_dict() if self.opt_c is not None else None,
              "comp_m": self.comp_m, "acc": self.acc, "meta": meta,
              "rng": {"torch": torch.get_rng_state(),
                      "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}
        torch.save(ck, tmp)
        os.replace(tmp, path)

    def load(self, path: str) -> dict:
        torch = self.torch
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        except Exception:
            ck = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["opt"])
        if self.opt_c is not None:
            self.opt_c.load_state_dict(ck["opt_c"])
        if ck.get("comp_m") is not None:
            self.comp_m = [x.to(self.device) for x in ck["comp_m"]]
        self.acc = ck["acc"]
        try:
            torch.set_rng_state(ck["rng"]["torch"])
            if ck["rng"].get("cuda") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        except Exception:
            pass
        meta = ck["meta"]
        del ck
        return meta

    def load_from_shared(self, path: str) -> dict:
        """Rescue start (study 02): load a shared-state checkpoint into a separate-state trainer. Weights, step
        counter, hard-share accumulators and RNG as saved; the hard state AND the companion state both start as
        copies of the shared Adam state (first and second moments); the shared-state companion momentum is not
        used by separate states and is dropped."""
        import copy

        torch = self.torch
        assert self.opt_c is not None, "load_from_shared needs separate states"
        ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        assert ck.get("opt_c") is None, "source checkpoint already has separate states"
        self.model.load_state_dict(ck["model"])
        # on a GPU, load_state_dict copies each state tensor to the device, so the two states never share
        # storage; on the CPU (tests) it may keep the given tensors, so each state gets its own deep copy
        own = (lambda x: copy.deepcopy(x)) if self.device == "cpu" else (lambda x: x)
        self.opt.load_state_dict(own(ck["opt"]))
        self.opt_c.load_state_dict(own(ck["opt"]))
        self.comp_m = None
        self.acc = ck["acc"]
        try:
            torch.set_rng_state(ck["rng"]["torch"])
            if ck["rng"].get("cuda") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        except Exception:
            pass
        meta = dict(ck["meta"], init_from=path)
        del ck
        return meta

    def save_bf16(self, path: str):
        from safetensors.torch import save_file

        sd = {n: p.detach().to(self.torch.bfloat16).cpu().contiguous() for n, p in self.model.named_parameters()}
        save_file(sd, path + ".tmp")
        os.replace(path + ".tmp", path)
