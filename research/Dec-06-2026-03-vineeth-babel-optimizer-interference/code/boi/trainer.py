"""GRPO trainer: losses, per-task gradients, one shared optimizer update, and the step diagnostics.

Precision (mandate section 6, "non-negotiable"; same policy as src/ri/grpo.py of the prior studies):
  master weights fp32; forward and backward under torch.autocast(bfloat16) with gradient checkpointing;
  LM-head logits cast to fp32 before log-softmax; log-probabilities, ratios, losses, gradient accumulation,
  clipping, optimizer states and updates in fp32 (diagnostic accumulators fp64 on the host).
  vLLM receives bf16 copies of the fp32 weights.

Objective of one step (per task T with 2 problems x 16 answers):
  A_i = (r_i - mean) / (std_pop + 1e-6) within each problem's 16 answers (all-right/all-wrong groups: A = 0)
  loss_i = - mean over valid response tokens of min(rho_t A_i, clip(rho_t, 0.8, 1.2) A_i),
  rho_t = exp(logp_current - logp_behavior), behavior = the round-start weights (trainer, no-grad pass)
  L_T = (sum of the 32 answer losses) / 32 ;  L = L_H + L_R  (never halved)
Gradients: g_H and g_R by separate backward passes at the same pre-step weights (fp32), per-problem split
recorded for within-task cancellation. Clip: c = min(1, 1/(||g_H+g_R|| + 1e-6)) applied to both. One shared
update with the run's rule (boi.optim) on c*(g_H+g_R); zeros where a task is silent; the step clock advances
on every scheduled step.

Separate-state condition (owner amendment 1, `separate=True`, cond HRsep): one shared network, two optimizer
states S_H and S_R initialised independently. g_H and g_R at the same pre-step weights; each clipped on its own,
g'_T = g_T / max(1, ||g_T||) (global L2, MAX_NORM 1.0); (u_T, S_T) = OptimizerStep(g'_T, S_T) for both tasks at every
scheduled step (zeros for a silent task; one shared clock, so bias corrections match); theta <- theta - u_H - u_R as
one combined update. No clipping of the combined update; no averaging or halving. Every gradient-dependent buffer is
per task, including Muon's AdamW fallback for embeddings and 1-D tensors. Counterfactual shadows (amendment section 6)
on a tensor subset: shared state + shared clip (SS), shared state + independent clip (SI), separate states + shared clip
(PS), each a persistent optimizer state fed the trajectory's own gradient stream (fixed-gradient replay), beside the
live separate + independent update (PI). Shadows never touch the weights.

State placement: every per-tensor buffer (optimizer state, diagnostic state, stored g_H) lives in a Store, on
the GPU (`resident`) or in pinned host memory streamed one tensor at a time. Values are identical either way.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import time
from collections import defaultdict

import torch

from boi import optim as O

LOGP_CHUNK = int(os.environ.get("BOI_LOGP_CHUNK", "1024"))
CLIP_EPS = 0.2
LOSS_DIVISOR = 32.0
MAX_NORM = 1.0
ADV_EPS = 1e-6


_CH = 1 << 22   # fp64 reductions run over chunks of 4M elements: no full-size fp64 temporaries


def _red(fn, *xs) -> float:
    """sum over chunks of fn(*chunks cast to fp64): exact-enough fp64 accumulation without fp64 copies."""
    flat = [x.reshape(-1) for x in xs]
    s = 0.0
    for a in range(0, flat[0].numel(), _CH):
        s += float(fn(*[f[a:a + _CH].double() for f in flat]))
    return s


def sq(x) -> float:
    return _red(lambda a: (a * a).sum(), x)


def dot(x, y) -> float:
    return _red(lambda a, b: (a * b).sum(), x, y)


def drift_stats(prev, cur) -> dict:
    """Per-token divergence of fixed probe sequences between two weight states (lists of fp32 log-prob tensors):
    k3 = mean(exp(d) - 1 - d) with d = cur - prev (>= 0 per token), and mean |d|."""
    d = torch.cat([c - p for p, c in zip(prev, cur)]).double()
    return {"k3": float((torch.exp(d) - 1 - d).mean()), "abs_lr": float(d.abs().mean()), "tokens": int(d.numel())}


def advantages(rewards):
    n = len(rewards)
    mu = sum(rewards) / n
    sd = math.sqrt(sum((r - mu) ** 2 for r in rewards) / n)
    return [(r - mu) / (sd + ADV_EPS) for r in rewards]


def layer_of(name: str) -> str:
    m = re.search(r"layers\.(\d+)\.", name)
    if m:
        return f"L{int(m.group(1)):02d}"
    if "embed" in name or "lm_head" in name:
        return "embed"
    return "norm"


class Store:
    """Per-tensor fp32 buffers, keyed (tensor index, name). resident=True keeps them on the GPU."""

    def __init__(self, device, resident: bool):
        self.device, self.resident = device, resident
        self.d: dict[int, dict] = {}

    def put(self, i: int, st: dict):
        if self.resident:
            self.d[i] = st
            return
        cur = self.d.get(i)
        if cur is None or set(cur) != set(st) or any(cur[k].shape != v.shape for k, v in st.items()):
            pin = torch.cuda.is_available()
            self.d[i] = {k: (v.detach().to("cpu", copy=True).pin_memory() if pin else v.detach().to("cpu", copy=True))
                         for k, v in st.items()}
        else:
            for k, v in st.items():
                cur[k].copy_(v, non_blocking=True)

    def get(self, i: int) -> dict | None:
        st = self.d.get(i)
        if st is None or self.resident:
            return st
        return {k: v.to(self.device, non_blocking=True, copy=True) for k, v in st.items()}

    def state_dict(self):
        return {i: {k: v.cpu() for k, v in st.items()} for i, st in self.d.items()}

    def load_state_dict(self, sd):
        self.d = {}
        for i, st in sd.items():
            self.put(int(i), {k: v.to(self.device) for k, v in st.items()})

    def nbytes(self):
        return sum(v.numel() * v.element_size() for st in self.d.values() for v in st.values())


class Trainer:
    def __init__(self, model, cfg: O.OptConfig, mixed: bool, device="cuda", resident: bool = False,
                 vcross_layers=("L00", "L13", "L27"), separate: bool = False, cf_layers=None):
        self.model = model.to(device)
        self.model.gradient_checkpointing_enable()
        self.model.config.use_cache = False
        self.model.train()
        self.device, self.cfg, self.mixed = device, cfg, mixed
        # unique trainable tensors (tied embedding/LM head appears once)
        seen, named = set(), []
        for n, p in self.model.named_parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                named.append((n, p))
        self.named = named
        self.params = [p for _, p in named]
        self.layer = [layer_of(n) for n, _ in named]
        self.group = [O.group_of(n, p, cfg) for n, p in named]
        self.tied = getattr(self.model, "lm_head", None) is not None and \
            self.model.lm_head.weight is self.model.get_input_embeddings().weight
        self.n_weights = sum(p.numel() for p in self.params)
        self.t = 0                                          # optimizer clock (scheduled steps taken)
        self.opt = Store(device, resident)
        self.diag = Store(device, resident)                 # m_H/b_H, v_H, v_R, v_cross (subset)
        self.gstore = Store(device, resident)               # stored g_H while g_R is computed
        self.vcross_idx = {i for i, L in enumerate(self.layer) if L in set(vcross_layers)}
        assert mixed or not separate, "separate states need two tasks"
        self.separate = separate
        self.optR = Store(device, resident)                 # S_R (separate-state condition only)
        self.cf = Store(device, resident)                   # counterfactual shadow states (separate condition)
        if cf_layers is None:      # first, middle and last decoder layer + final norm (any depth)
            nl = 1 + max([int(L[1:]) for L in self.layer if L.startswith("L")] or [0])
            cf_layers = (f"L{0:02d}", f"L{nl // 2:02d}", f"L{nl - 1:02d}", "norm")
        self.cf_idx = {i for i, L in enumerate(self.layer) if L in set(cf_layers)} if separate else set()
        self.autocast = device == "cuda"
        # scalar EMAs of task energies (all optimizers): fp64 host
        self.ema = {"H": 0.0, "R": 0.0, "X": 0.0, "Hl": defaultdict(float), "Rl": defaultdict(float)}

    # ------------------------------------------------------------------ coverage / dtype audit
    def audit(self) -> dict:
        dt = {str(p.dtype) for p in self.params}
        return {"n_tensors": len(self.params), "n_weights": self.n_weights, "tied_embedding_lm_head": bool(self.tied),
                "param_dtypes": sorted(dt), "groups": {g: sum(p.numel() for p, gg in zip(self.params, self.group) if gg == g)
                                                       for g in sorted(set(self.group))},
                "opt_store_bytes": self.opt.nbytes(), "diag_store_bytes": self.diag.nbytes(),
                "resident": self.opt.resident, "separate": self.separate,
                "optR_store_bytes": self.optR.nbytes(), "cf_store_bytes": self.cf.nbytes(),
                "cf_weights": sum(self.params[i].numel() for i in self.cf_idx),
                "cf_layers": sorted({self.layer[i] for i in self.cf_idx})}

    # ------------------------------------------------------------------ log-probabilities
    def _ctx(self, fp32: bool = False):
        if fp32:     # measurement forward: no autocast and no TF32 (bf16 rounding of activations sets a KL floor)
            return contextlib.ExitStack() if not self.autocast else torch.autocast("cuda", enabled=False)
        return torch.autocast("cuda", dtype=torch.bfloat16) if self.autocast else contextlib.nullcontext()

    def token_logps(self, prompt_ids, comp_ids, grad: bool, entropy: bool = False, fp32: bool = False):
        from torch.utils.checkpoint import checkpoint
        ids = torch.tensor([list(prompt_ids) + list(comp_ids)], device=self.device)
        tgt = ids[0, len(prompt_ids):]
        P = len(prompt_ids)
        if fp32 and torch.cuda.is_available():
            assert not torch.backends.cuda.matmul.allow_tf32, "TF32 must be off for the fp32 measurement forward"
        with torch.set_grad_enabled(grad), self._ctx(fp32):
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
                        lp = torch.log_softmax(self.model.lm_head(h.detach()).float(), dim=1)
                        ent += float(-(lp.exp() * lp).sum())
            lp = torch.cat(pieces)
        return (lp, ent) if entropy else lp

    @torch.no_grad()
    def behavior_logps(self, answers):
        """answers: list of dicts with prompt_token_ids, token_ids. Returns ([cpu fp32 tensor], [mean entropy])."""
        lps, ents = [], []
        for a in answers:
            if not a["token_ids"]:
                lps.append(None)
                ents.append(None)
                continue
            lp, e = self.token_logps(a["prompt_token_ids"], a["token_ids"], grad=False, entropy=True)
            lps.append(lp.float().cpu())
            ents.append(e / len(a["token_ids"]))
        return lps, ents

    @torch.no_grad()
    def probe_logps(self, probe):
        """fp32 per-token log-probs of fixed probe sequences [(prompt_ids, comp_ids)] (drift measurement)."""
        return [self.token_logps(p, c, grad=False, fp32=True).float().cpu() for p, c in probe]

    # ------------------------------------------------------------------ one task's backward
    def backward_problem(self, answers, adv, beh) -> dict:
        """Backward of one problem's 16 answers (adds to .grad). beh: behavior per-token logps (cpu) per answer."""
        st = {"answers": len(answers), "nonzero": 0, "empty": 0, "loss": 0.0, "tokens": 0, "clip_frac_ratio": 0,
              "clip_active": 0, "k3_sum": 0.0, "ratio_max": 0.0, "ratio_min": float("inf"), "ratio_gt2": 0,
              "logratio_abs_sum": 0.0, "ent_sum": 0.0}
        for a, A, b in zip(answers, adv, beh):
            if not a["token_ids"]:
                st["empty"] += 1
                continue
            if abs(A) < 1e-12:
                continue
            lp, ent = self._logp_grad_entropy(a)
            ref = b.to(lp.device)
            lr_ = lp - ref
            ratio = torch.exp(lr_)
            unclipped = ratio * A
            clipped = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * A
            surr = torch.minimum(unclipped, clipped)
            loss = -surr.mean() / LOSS_DIVISOR
            loss.backward()
            with torch.no_grad():
                n = ratio.numel()
                st["nonzero"] += 1
                st["loss"] += float(loss)
                st["tokens"] += n
                st["clip_frac_ratio"] += int(((ratio - 1).abs() > CLIP_EPS).sum())
                st["clip_active"] += int((clipped < unclipped).sum())       # surrogate actually clipped
                st["k3_sum"] += float((ratio - 1 - lr_).sum())               # KL(behavior||current) estimator
                st["logratio_abs_sum"] += float(lr_.abs().sum())
                st["ratio_max"] = max(st["ratio_max"], float(ratio.max()))
                st["ratio_min"] = min(st["ratio_min"], float(ratio.min()))
                st["ratio_gt2"] += int((ratio > 2).sum())
                st["ent_sum"] += ent
        return st

    def _logp_grad_entropy(self, a):
        lp, ent = self.token_logps(a["prompt_token_ids"], a["token_ids"], grad=True, entropy=True)
        return lp, ent

    # ------------------------------------------------------------------ gradient bookkeeping
    def _grad(self, i):
        p = self.params[i]
        return p.grad if p.grad is not None else torch.zeros_like(p)

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def task_gradient(self, problems, adv, beh) -> tuple[dict, dict]:
        """Backward both problems of one task. Leaves the task gradient in .grad. Returns (stats, cancellation)
        where cancellation holds ||g1||^2, ||g2||^2 and g1.g2 (fp64) for within-task cancellation."""
        self.zero_grad()
        s1 = self.backward_problem(problems[0], adv[0], beh[0])
        n1 = 0.0
        g1 = {}
        if s1["nonzero"]:
            for i, p in enumerate(self.params):
                if p.grad is not None:
                    n1 += sq(p.grad)
                    g1[i] = p.grad.detach().to("cpu", copy=True) if not self.opt.resident else p.grad.detach().clone()
            self.zero_grad()
        s2 = self.backward_problem(problems[1], adv[1], beh[1])
        n2 = d12 = 0.0
        for i, p in enumerate(self.params):
            if p.grad is not None:
                n2 += sq(p.grad)
                if i in g1:
                    gi = g1[i].to(self.device, non_blocking=True)
                    d12 += dot(p.grad, gi)
                    p.grad.add_(gi)
            elif i in g1:
                p.grad = g1[i].to(self.device)
        st = {k: s1[k] + s2[k] for k in s1 if k not in ("ratio_max", "ratio_min")}
        st["ratio_max"] = max(s1["ratio_max"], s2["ratio_max"])
        st["ratio_min"] = min(s1["ratio_min"], s2["ratio_min"])
        return st, {"n1": n1, "n2": n2, "d12": d12}

    def stash_gH(self):
        for i in range(len(self.params)):
            self.gstore.put(i, {"g": self._grad(i).detach().clone()})
        self.zero_grad()

    # ------------------------------------------------------------------ the shared update
    @torch.no_grad()
    def apply(self, replay: bool) -> dict:
        """Clip, update, measure. Before the call: mixed -> g_H in gstore and g_R in .grad; alone -> g_H in .grad.
        replay=True also evaluates U(S) for S in {none, H, R, HR} from cloned pre-step state, with the fixed joint
        clip coefficient (fx_) and with each subset's own clip coefficient (rc_)."""
        if self.separate:
            return self._apply_sep(replay)
        cfg, mixed = self.cfg, self.mixed
        self.t += 1
        t = self.t
        P = len(self.params)
        b1, b2 = cfg.betas

        def gH_raw(i):
            return self.gstore.get(i)["g"] if mixed else self._grad(i)

        # ---- pass 1: norms and dot products
        L = defaultdict(lambda: defaultdict(float))
        tot = defaultdict(float)
        for i in range(P):
            gH = gH_raw(i)
            hh = sq(gH)
            tot["hh"] += hh
            L[self.layer[i]]["hh"] += hh
            if mixed:
                gR = self._grad(i)
                rr, hr = sq(gR), dot(gH, gR)
                tot["rr"] += rr
                tot["hr"] += hr
                tot["abs_hr"] += _red(lambda a, b: (a * b).abs().sum(), gH, gR)
                tot["neg_coords"] += _red(lambda a, b: ((a * b) < 0).sum(), gH, gR)
                tot["nz_coords"] += _red(lambda a, b: ((a * b) != 0).sum(), gH, gR)
                L[self.layer[i]]["rr"] += rr
                L[self.layer[i]]["hr"] += hr
        nH, nR = math.sqrt(tot["hh"]), math.sqrt(tot["rr"])
        nJ = math.sqrt(max(tot["hh"] + tot["rr"] + 2 * tot["hr"], 0.0))
        c = min(1.0, MAX_NORM / (nJ + 1e-6))
        cH = min(1.0, MAX_NORM / (nH + 1e-6))
        cR = min(1.0, MAX_NORM / (nR + 1e-6))
        D = {"t": t, "gH_norm": nH, "g_norm_preclip": nJ, "clip_coef": c, "clipped": c < 1.0,
             "clip_coef_H_alone": cH, "g_norm_postclip": nJ * c}
        if mixed:
            D.update({"gR_norm": nR, "clip_coef_R_alone": cR, "dot_HR": tot["hr"], "cross_term": 2 * tot["hr"],
                      "cos_HR": tot["hr"] / (nH * nR) if nH > 0 and nR > 0 else None,
                      "abs_overlap_HR": tot["abs_hr"] / (nH * nR) if nH > 0 and nR > 0 else None,
                      "neg_coord_frac": tot["neg_coords"] / tot["nz_coords"] if tot["nz_coords"] else None,
                      "share_sq_H": tot["hh"] / (tot["hh"] + tot["rr"]) if tot["hh"] + tot["rr"] > 0 else None,
                      "share_norm_H": nH / (nH + nR) if nH + nR > 0 else None})
        # scalar energy EMAs on the clipped inputs, beta2 clock (sum form of Adam's v; defined for every rule)
        self.ema["H"] = b2 * self.ema["H"] + (1 - b2) * c * c * tot["hh"]
        self.ema["R"] = b2 * self.ema["R"] + (1 - b2) * c * c * tot["rr"]
        self.ema["X"] = b2 * self.ema["X"] + (1 - b2) * c * c * tot["hr"]
        for k, v in L.items():
            self.ema["Hl"][k] = b2 * self.ema["Hl"][k] + (1 - b2) * c * c * v["hh"]
            self.ema["Rl"][k] = b2 * self.ema["Rl"][k] + (1 - b2) * c * c * v["rr"]
        if mixed:
            s = self.ema["H"] + self.ema["R"]
            D["ema_share_H"] = self.ema["H"] / s if s > 0 else None
            D["ema_cross"] = self.ema["X"]

        # ---- pass 2: the update
        A = defaultdict(float)
        AL = defaultdict(lambda: defaultdict(float))
        AG = defaultdict(lambda: defaultdict(float))
        rep = defaultdict(float)
        for i in range(P):
            p, lay, grp = self.params[i], self.layer[i], self.group[i]
            # raw (unclipped) task gradients; the clipped inputs are c*gH and c*gR. Only g is materialised.
            gH = gH_raw(i)
            gR = self._grad(i) if mixed else None
            g = gH * c + gR * c if mixed else gH * c
            st = self.opt.get(i)
            if st is None:
                st = O.init_state(p, grp, cfg, device=self.device)
            adam_like = cfg.rule == "adam" or (cfg.rule == "muon" and grp == "fallback")
            soap_first = cfg.rule == "soap" and int(st["init"]) == 0

            # frozen pre-step transform: the same transform applied to both task gradients
            if mixed:
                if adam_like:
                    den = O.adam_denominator(st, t, b2, cfg.eps, pre_step=True)
                    if den is not None:
                        self._acc_pair(A, AL[lay], "pre", gH / den, gR / den)
                elif cfg.rule == "soap":
                    th = O.soap_transform(st, gH, cfg.eps)
                    if th is not None:
                        self._acc_pair(A, AL[lay], "pre", th, O.soap_transform(st, gR, cfg.eps))
                elif cfg.rule == "sgd":
                    self._acc_pair(A, AL[lay], "pre", gH, gR)       # identity transform

            Ufull = None
            if replay:
                Ufull = self._replay(i, st, gH, gR, c, cH, cR, t, rep, p, grp)

            # live update with the math momentum mapped through the same transform
            aux = None
            ds = None
            if mixed:
                ds = self.diag.get(i)
                if ds is None:
                    ds = self._init_diag(i, p, grp)
                if not soap_first:
                    mh = O.task_momentum_update(ds, gH, cfg, grp, scale=c)
                    aux = {"H": mh} if mh is not None else None
                if "vH" in ds:
                    ds["vH"].mul_(b2).addcmul_(gH, gH, value=(1 - b2) * c * c)
                    ds["vR"].mul_(b2).addcmul_(gR, gR, value=(1 - b2) * c * c)
                    if "vX" in ds:
                        ds["vX"].mul_(b2).addcmul_(gH, gR, value=(1 - b2) * c * c)
            u, ua = O.update(st, g, t, cfg, grp, aux)
            if mixed:
                if "vH" in ds:
                    self._adam_v_diag(A, AL[lay], grp, st, ds)
                self.diag.put(i, ds)
            self.opt.put(i, st)
            if Ufull is not None:     # the replay of the full step must reproduce the live update
                rep["live_resid_sq"] += _red(lambda a, b: ((a - b) ** 2).sum(), u, Ufull)
                rep["live_sq"] += sq(u)
                del Ufull
            p.sub_(u)

            uH = ua.get("H") if mixed else u
            del g
            # dot products with the UNclipped task gradients (gradients of L_H and L_R)
            vals = {"uu": sq(u), "pp": sq(p), "gH_u": dot(gH, u), "n": p.numel()}
            if mixed:
                vals["gR_u"] = dot(gR, u)
                if uH is not None:
                    uR = u - uH
                    vals.update({"uHuH": sq(uH), "uRuR": sq(uR), "uHuR": dot(uH, uR), "gH_uH": dot(gH, uH),
                                 "gH_uR": dot(gH, uR), "gR_uR": dot(gR, uR), "gR_uH": dot(gR, uH), "attr_n": p.numel()})
                    del uR
                if ds is not None and "bH" in ds:   # sgd / muon matrices: math momentum energy share
                    bR = st["b"] - ds["bH"]
                    vals.update({"bHbH": sq(ds["bH"]), "bRbR": sq(bR), "bHbR": dot(ds["bH"], bR)})
                    del bR
            for acc in (A, AL[lay], AG[grp]):
                for k, v in vals.items():
                    acc[k] += v
            del u, ua, uH, gH, gR, st, ds
        self.zero_grad()
        if mixed:
            self.gstore.d.clear()

        # ---- step summary (dot products with the UNclipped task gradients: divide by c)
        D.update({"u_norm": math.sqrt(A["uu"]), "w_norm": math.sqrt(A["pp"]),
                  "rel_motion": math.sqrt(A["uu"] / A["pp"]) if A["pp"] > 0 else None,
                  "gH_dot_u": A["gH_u"]})
        if mixed:
            D["gR_dot_u"] = A["gR_u"]
            if A["attr_n"]:
                D.update({"uH_norm_attr": math.sqrt(A["uHuH"]), "uR_norm_attr": math.sqrt(A["uRuR"]),
                          "uH_dot_uR": A["uHuR"], "attr_coverage": A["attr_n"] / self.n_weights,
                          "cos_uH_uR": A["uHuR"] / math.sqrt(A["uHuH"] * A["uRuR"]) if A["uHuH"] > 0 and A["uRuR"] > 0 else None,
                          "gH_dot_uH": A["gH_uH"], "gH_dot_uR": A["gH_uR"],
                          "gR_dot_uR": A["gR_uR"], "gR_dot_uH": A["gR_uH"]})
            if A["pre_hh"] > 0 and A["pre_rr"] > 0:
                D["pre_cos"] = A["pre_hr"] / math.sqrt(A["pre_hh"] * A["pre_rr"])
            if A["bHbH"] + A["bRbR"] > 0:
                D["mom_share_H"] = A["bHbH"] / (A["bHbH"] + A["bRbR"])
                D["mom_cos_HR"] = A["bHbR"] / math.sqrt(A["bHbH"] * A["bRbR"]) if A["bHbH"] > 0 and A["bRbR"] > 0 else None
            for k in ("vH_sum", "vR_sum", "v_sum", "vX_derived_sum", "vX_derived_abs", "vX_sum_sub", "vX_abs_sub",
                      "vXd_sum_sub", "vid_resid_abs_sub", "v_sum_sub"):
                if k in A:
                    D[k] = A[k]
            if A["vH_sum"] + A["vR_sum"] > 0:
                D["s_coord"] = A["vH_sum"] / (A["vH_sum"] + A["vR_sum"])
        D["groups"] = {g: dict(v) for g, v in AG.items()}
        D["layers"] = {k: {**dict(L.get(k, {})), **dict(AL.get(k, {}))} for k in sorted(set(L) | set(AL))}
        if replay:
            D["replay"] = dict(rep)
        return D

    # ------------------------------------------------------------------ helpers
    def _acc_pair(self, A, AL, pre, x, y):
        xx, yy, xy = sq(x), sq(y), dot(x, y)
        for acc in (A, AL):
            acc[pre + "_hh"] += xx
            acc[pre + "_rr"] += yy
            acc[pre + "_hr"] += xy

    def _init_diag(self, i, p, grp):
        z = lambda: torch.zeros(p.shape, dtype=torch.float32, device=self.device)
        r = self.cfg.rule
        if r == "sgd" or (r == "muon" and grp == "matrix"):
            return {"bH": z()}
        d = {"mH": z()}
        if r == "adam" or (r == "muon" and grp == "fallback"):
            d.update({"vH": z(), "vR": z()})
            if i in self.vcross_idx:
                d["vX"] = z()
        return d

    def _adam_v_diag(self, A, AL, grp, st, ds):
        v, vH, vR = st["v"], ds["vH"], ds["vR"]
        sv, sh, sr = _red(lambda a: a.sum(), v), _red(lambda a: a.sum(), vH), _red(lambda a: a.sum(), vR)
        xd_sum = _red(lambda a, b, c: ((a - b - c) / 2).sum(), v, vH, vR)
        xd_abs = _red(lambda a, b, c: ((a - b - c) / 2).abs().sum(), v, vH, vR)
        sub = {}
        if "vX" in ds:
            vX = ds["vX"]
            sub = {"v_sum_sub": sv, "vX_sum_sub": _red(lambda a: a.sum(), vX), "vX_abs_sub": _red(lambda a: a.abs().sum(), vX),
                   "vXd_sum_sub": xd_sum,
                   "vid_resid_abs_sub": _red(lambda a, b, c, d: (a - b - c - 2 * d).abs().sum(), v, vH, vR, vX)}
        for acc in (A, AL):
            acc["v_sum"] += sv
            acc["vH_sum"] += sh
            acc["vR_sum"] += sr
            acc["vX_derived_sum"] += xd_sum
            acc["vX_derived_abs"] += xd_abs
            for k, val in sub.items():
                acc[k] += val

    def _replay(self, i, st, gH_raw, gR_raw, c, cH, cR, t, rep, p, grp):
        """U(S) from cloned pre-step state (fp32; reductions in chunked fp64). Live state is untouched.
        Returns U(HR) (or U(H) for single-task runs) for the live-update check."""
        cfg = self.cfg
        U = lambda g: O.update(O.clone_state(st), g, t, cfg, grp)[0]
        U0 = U(torch.zeros_like(gH_raw))
        if gR_raw is None:
            UH = U(gH_raw * c)
            phiH = UH - U0
            for k, v in (("carry_sq", sq(U0)), ("UH_sq", sq(UH)), ("phiH_sq", sq(phiH)), ("gH_phiH", dot(gH_raw, phiH)),
                         ("gH_carry", dot(gH_raw, U0)), ("phiH_carry", dot(phiH, U0))):
                rep["fx_" + k] += v
            rep["n_tensors"] += 1
            return UH
        UHR = U(gH_raw * c + gR_raw * c)      # same arithmetic as the live step
        variants = {"fx": (c, c), "rc": (cH, cR)}
        for name, (kh, kr) in variants.items():
            UH = U(gH_raw * kh)
            UR = U(gR_raw * kr)
            vals = {"carry_sq": sq(U0), "UH_sq": sq(UH), "UR_sq": sq(UR), "UHR_sq": sq(UHR), "gH_carry": dot(gH_raw, U0)}
            I = UHR - UH - UR + U0
            vals.update({"I_sq": sq(I), "gH_I": dot(gH_raw, I)})
            del I
            phiH = (UH - U0 + UHR - UR) / 2
            phiR = (UR - U0 + UHR - UH) / 2
            del UH, UR
            vals.update({"phiH_sq": sq(phiH), "phiR_sq": sq(phiR), "phiH_phiR": dot(phiH, phiR),
                         "gH_phiH": dot(gH_raw, phiH), "gH_phiR": dot(gH_raw, phiR), "gR_phiR": dot(gR_raw, phiR),
                         "gR_phiH": dot(gR_raw, phiH),
                         "decomp_resid_sq": _red(lambda a, b, c_, d: ((a + b + c_ - d) ** 2).sum(), U0, phiH, phiR, UHR)})
            del phiH, phiR
            for k, v in vals.items():
                rep[f"{name}_{k}"] += v
        rep["n_tensors"] += 1
        del U0
        return UHR


    # ------------------------------------------------------------------ separate states (owner amendment 1)
    @torch.no_grad()
    def _apply_sep(self, replay: bool = False) -> dict:
        """Before the call: g_H in gstore and g_R in .grad (both raw, at the same pre-step weights)."""
        cfg = self.cfg
        self.t += 1
        t = self.t
        P = len(self.params)
        b1, b2 = cfg.betas
        L = defaultdict(lambda: defaultdict(float))
        tot = defaultdict(float)
        for i in range(P):
            gH, gR = self.gstore.get(i)["g"], self._grad(i)
            hh, rr, hr = sq(gH), sq(gR), dot(gH, gR)
            tot["hh"] += hh
            tot["rr"] += rr
            tot["hr"] += hr
            tot["abs_hr"] += _red(lambda a, b: (a * b).abs().sum(), gH, gR)
            tot["neg_coords"] += _red(lambda a, b: ((a * b) < 0).sum(), gH, gR)
            tot["nz_coords"] += _red(lambda a, b: ((a * b) != 0).sum(), gH, gR)
            for k, v in (("hh", hh), ("rr", rr), ("hr", hr)):
                L[self.layer[i]][k] += v
        nH, nR = math.sqrt(tot["hh"]), math.sqrt(tot["rr"])
        nJ = math.sqrt(max(tot["hh"] + tot["rr"] + 2 * tot["hr"], 0.0))
        cH = MAX_NORM / max(MAX_NORM, nH)            # amendment: g' = g / max(1, ||g||), each task on its own
        cR = MAX_NORM / max(MAX_NORM, nR)
        c = min(1.0, MAX_NORM / (nJ + 1e-6))        # counterfactual shared coefficient (formula of the shared runs)
        ch, cr = cH * nH, cR * nR
        post = math.sqrt(max(cH * cH * tot["hh"] + cR * cR * tot["rr"] + 2 * cH * cR * tot["hr"], 0.0))
        D = {"t": t, "separate": True, "gH_norm": nH, "gR_norm": nR, "g_norm_preclip": nJ,
             "clip_coef_H": cH, "clip_coef_R": cR, "clipped_H": cH < 1.0, "clipped_R": cR < 1.0,
             "clip_coef_shared_cf": c, "clip_coef_H_alone": min(1.0, MAX_NORM / (nH + 1e-6)),
             "clip_coef_R_alone": min(1.0, MAX_NORM / (nR + 1e-6)),
             "gH_norm_clipped": ch, "gR_norm_clipped": cr, "g_norm_postclip": post,
             "dot_HR": tot["hr"], "cos_HR": tot["hr"] / (nH * nR) if nH > 0 and nR > 0 else None,
             "abs_overlap_HR": tot["abs_hr"] / (nH * nR) if nH > 0 and nR > 0 else None,
             "neg_coord_frac": tot["neg_coords"] / tot["nz_coords"] if tot["nz_coords"] else None,
             "share_sq_H": tot["hh"] / (tot["hh"] + tot["rr"]) if tot["hh"] + tot["rr"] > 0 else None,
             "share_norm_H": nH / (nH + nR) if nH + nR > 0 else None,
             "share_sq_H_clipped": ch * ch / (ch * ch + cr * cr) if ch + cr > 0 else None,
             "share_norm_H_clipped": ch / (ch + cr) if ch + cr > 0 else None}
        self.ema["H"] = b2 * self.ema["H"] + (1 - b2) * cH * cH * tot["hh"]
        self.ema["R"] = b2 * self.ema["R"] + (1 - b2) * cR * cR * tot["rr"]
        self.ema["X"] = b2 * self.ema["X"] + (1 - b2) * cH * cR * tot["hr"]
        for k, v in L.items():
            self.ema["Hl"][k] = b2 * self.ema["Hl"][k] + (1 - b2) * cH * cH * v["hh"]
            self.ema["Rl"][k] = b2 * self.ema["Rl"][k] + (1 - b2) * cR * cR * v["rr"]
        s_ = self.ema["H"] + self.ema["R"]
        D["ema_share_H"] = self.ema["H"] / s_ if s_ > 0 else None
        D["ema_cross"] = self.ema["X"]

        A = defaultdict(float)
        AL = defaultdict(lambda: defaultdict(float))
        AG = defaultdict(lambda: defaultdict(float))
        C = defaultdict(float)                                   # counterfactual sums (subset)
        for i in range(P):
            p, lay, grp = self.params[i], self.layer[i], self.group[i]
            gH, gR = self.gstore.get(i)["g"], self._grad(i)
            stH = self.opt.get(i)
            stH = O.init_state(p, grp, cfg, device=self.device) if stH is None else stH
            stR = self.optR.get(i)
            stR = O.init_state(p, grp, cfg, device=self.device) if stR is None else stR
            adam_like = cfg.rule == "adam" or (cfg.rule == "muon" and grp == "fallback")
            # each task's gradient through its own frozen pre-step transform
            if adam_like:
                dH = O.adam_denominator(stH, t, b2, cfg.eps, pre_step=True)
                dR = O.adam_denominator(stR, t, b2, cfg.eps, pre_step=True)
                if dH is not None and dR is not None:
                    self._acc_pair(A, AL[lay], "pre", gH / dH, gR / dR)
                del dH, dR
            elif cfg.rule == "soap":
                th, tr_ = O.soap_transform(stH, gH, cfg.eps), O.soap_transform(stR, gR, cfg.eps)
                if th is not None and tr_ is not None:
                    self._acc_pair(A, AL[lay], "pre", th, tr_)
                del th, tr_
            elif cfg.rule == "sgd":
                self._acc_pair(A, AL[lay], "pre", gH, gR)
            cfo = self._cf_step(i, p, grp, gH, gR, c, cH, cR, t) if i in self.cf_idx else None
            carry = None
            if replay:     # momentum carry U_T(0) of each task's own state (mandate: contribution after removing carry)
                carry = (O.update(O.clone_state(stH), torch.zeros_like(gH), t, cfg, grp)[0],
                         O.update(O.clone_state(stR), torch.zeros_like(gR), t, cfg, grp)[0])
            uH, _ = O.update(stH, gH * cH, t, cfg, grp)
            uR, _ = O.update(stR, gR * cR, t, cfg, grp)
            u = uH + uR                                          # one combined update
            vals = {}
            for nm, st in (("H", stH), ("R", stR)):
                for k in ("m", "v", "b"):
                    if k in st:
                        vals[f"st{nm}_{k}_sq"] = sq(st[k])
                if "v" in st:
                    vals[f"v{nm}_sum"] = _red(lambda a: a.sum(), st["v"])
            if "b" in stH:
                vals["bHbR"] = dot(stH["b"], stR["b"])
            if "m" in stH:
                vals["mHmR"] = dot(stH["m"], stR["m"])
            self.opt.put(i, stH)
            self.optR.put(i, stR)
            pf, uf, res = p.data.view(-1), u.view(-1), 0.0
            for a_ in range(0, pf.numel(), _CH):
                p0 = pf[a_:a_ + _CH].clone()
                pf[a_:a_ + _CH].sub_(uf[a_:a_ + _CH])
                res += float((((p0 - pf[a_:a_ + _CH]) - uf[a_:a_ + _CH]).double() ** 2).sum())
                del p0
            vals["disp_resid_sq"] = res
            vals.update({"uu": sq(u), "pp": sq(p), "n": p.numel(), "uHuH": sq(uH), "uRuR": sq(uR), "uHuR": dot(uH, uR),
                         "gH_u": dot(gH, u), "gR_u": dot(gR, u), "gH_uH": dot(gH, uH), "gH_uR": dot(gH, uR),
                         "gR_uR": dot(gR, uR), "gR_uH": dot(gR, uH)})
            for acc in (A, AL[lay], AG[grp]):
                for k, v in vals.items():
                    acc[k] += v
            if carry is not None:
                for nm, cr_, ut, gt in (("H", carry[0], uH, gH), ("R", carry[1], uR, gR)):
                    phi = ut - cr_
                    for k, v in ((f"carry{nm}_sq", sq(cr_)), (f"g{nm}_carry{nm}", dot(gt, cr_)),
                                 (f"phi{nm}_sq", sq(phi)), (f"g{nm}_phi{nm}", dot(gt, phi)),
                                 (f"gH_phi{nm}" if nm == "R" else "gR_phiH", dot(gH if nm == "R" else gR, phi))):
                        A["rep_" + k] += v
                    del phi
                A["rep_n"] += 1
            if cfo is not None:
                self._cf_compare(i, cfo, u, uH, gH, gR, C)
            del u, uH, uR, gH, gR, stH, stR, cfo, carry
        self.zero_grad()
        self.gstore.d.clear()

        sqrt_ = lambda x: math.sqrt(max(x, 0.0))
        cos = lambda xy, xx, yy: xy / math.sqrt(xx * yy) if xx > 0 and yy > 0 else None
        D.update({"u_norm": sqrt_(A["uu"]), "w_norm": sqrt_(A["pp"]),
                  "rel_motion": sqrt_(A["uu"] / A["pp"]) if A["pp"] > 0 else None,
                  "gH_dot_u": A["gH_u"], "gR_dot_u": A["gR_u"],
                  # exact per-task updates (named as the shared runs' attributed parts, for the same analyses)
                  "uH_norm_attr": sqrt_(A["uHuH"]), "uR_norm_attr": sqrt_(A["uRuR"]), "uH_dot_uR": A["uHuR"],
                  "attr_coverage": 1.0, "attr_exact": True, "cos_uH_uR": cos(A["uHuR"], A["uHuH"], A["uRuR"]),
                  "gH_dot_uH": A["gH_uH"], "gH_dot_uR": A["gH_uR"], "gR_dot_uR": A["gR_uR"], "gR_dot_uH": A["gR_uH"],
                  # signed cross-task projections: the part of one task's update along the other's gradient
                  "proj_uR_on_gH": A["gH_uR"] / nH if nH > 0 else None,
                  "proj_uH_on_gR": A["gR_uH"] / nR if nR > 0 else None,
                  "disp_resid_rel": sqrt_(A["disp_resid_sq"] / A["uu"]) if A["uu"] > 0 else None})
        if A["pre_hh"] > 0 and A["pre_rr"] > 0:
            D["pre_cos"] = A["pre_hr"] / math.sqrt(A["pre_hh"] * A["pre_rr"])
        for nm in ("H", "R"):
            for k in ("m", "v", "b"):
                if f"st{nm}_{k}_sq" in A:
                    D[f"state{nm}_{k}_norm"] = sqrt_(A[f"st{nm}_{k}_sq"])
        if "stH_b_sq" in A:
            D["mom_share_H"] = A["stH_b_sq"] / (A["stH_b_sq"] + A["stR_b_sq"]) if A["stH_b_sq"] + A["stR_b_sq"] > 0 else None
            D["mom_cos_HR"] = cos(A["bHbR"], A["stH_b_sq"], A["stR_b_sq"])
        if "stH_m_sq" in A:
            D["m_cos_HR"] = cos(A["mHmR"], A["stH_m_sq"], A["stR_m_sq"])
        if "vH_sum" in A:
            D["vH_sum"], D["vR_sum"] = A["vH_sum"], A["vR_sum"]
            D["s_coord"] = A["vH_sum"] / (A["vH_sum"] + A["vR_sum"]) if A["vH_sum"] + A["vR_sum"] > 0 else None
        D["groups"] = {g: dict(v) for g, v in AG.items()}
        D["layers"] = {k: {**dict(L.get(k, {})), **dict(AL.get(k, {}))} for k in sorted(set(L) | set(AL))}
        if C:
            D["cf"] = dict(C)
        if replay:
            D["replay"] = {k[4:]: v for k, v in A.items() if k.startswith("rep_")}
        return D

    # counterfactual shadows: keys "<cfg>.<state key>" in one per-tensor dict
    _CF = ("SS", "SI", "PSH", "PSR")

    def _cf_step(self, i, p, grp, gH, gR, c, cH, cR, t) -> dict:
        cfg = self.cfg
        flat = self.cf.get(i)
        if flat is None:
            flat = {}
            for name in self._CF:
                for k, v in O.init_state(p, grp, cfg, device=self.device).items():
                    flat[f"{name}.{k}"] = v
            for name in ("SS", "SI"):       # math momentum inside the shared shadows (attribution, linear rules)
                if not (cfg.rule == "muon" and grp == "matrix"):
                    flat[f"{name}.aux"] = torch.zeros(p.shape, dtype=torch.float32, device=self.device)
            for name in ("SS", "SI", "PS", "PI"):
                flat[f"D.{name}"] = torch.zeros(p.shape, dtype=torch.float32, device=self.device)
        sub = lambda name: {k.split(".", 1)[1]: v for k, v in flat.items() if k.startswith(name + ".")}
        out = {}
        for name, kh, kr in (("SS", c, c), ("SI", cH, cR)):
            st = sub(name)
            aux = None
            if f"{name}.aux" in flat and not (cfg.rule == "soap" and int(st["init"]) == 0):
                mh = flat[f"{name}.aux"]
                if cfg.rule == "sgd":
                    mh.mul_(cfg.momentum).add_(gH, alpha=kh)
                else:
                    mh.mul_(cfg.betas[0]).add_(gH, alpha=(1 - cfg.betas[0]) * kh)
                aux = {"H": mh}
            u, ua = O.update(st, gH * kh + gR * kr, t, cfg, grp, aux)
            out[name], out[name + "_H"] = u, ua.get("H")
            for k, v in st.items():
                flat[f"{name}.{k}"] = v
        for name, g, k_ in (("PSH", gH, c), ("PSR", gR, c)):
            st = sub(name)
            out[name] = O.update(st, g * k_, t, cfg, grp)[0]
            for k, v in st.items():
                flat[f"{name}.{k}"] = v
        out["PS"] = out["PSH"] + out["PSR"]
        out["flat"] = flat
        return out

    def _cf_compare(self, i, o, u, uH, gH, gR, C):
        flat = o.pop("flat")
        ups = {"SS": o["SS"], "SI": o["SI"], "PS": o["PS"], "PI": u}
        for name, x in ups.items():
            flat[f"D.{name}"].add_(x)
            C[f"{name}_uu"] += sq(x)
            C[f"{name}_uPI"] += dot(x, u)
            C[f"{name}_gH"] += dot(gH, x)
            C[f"{name}_gR"] += dot(gR, x)
            C[f"cum_{name}_sq"] += sq(flat[f"D.{name}"])
            C[f"cum_{name}_DPI"] += dot(flat[f"D.{name}"], flat["D.PI"]) if name != "PI" else 0.0
        mparts = {"SS": o.get("SS_H"), "SI": o.get("SI_H"), "PS": o["PSH"], "PI": uH}
        for name, x in mparts.items():
            if x is not None:
                C[f"{name}_H_sq"] += sq(x)
                C[f"{name}_H_gH"] += dot(gH, x)
                C[f"{name}_H_n"] += x.numel()     # Muon matrices have no linear math part in SS/SI
        # effects: clipping (state fixed), separation (clip fixed), interaction; immediate and cumulative
        eff = {"clip_shared": ("SI", "SS"), "clip_separate": ("PI", "PS"),
               "sep_sharedclip": ("PS", "SS"), "sep_indepclip": ("PI", "SI")}
        for name, (a, b) in eff.items():
            d = ups[a] - ups[b]
            C[f"eff_{name}_sq"] += sq(d)
            C[f"eff_{name}_gH"] += dot(gH, d)
            C[f"eff_{name}_gR"] += dot(gR, d)
            dc = flat[f"D.{a}"] - flat[f"D.{b}"]
            C[f"cum_eff_{name}_sq"] += sq(dc)
            del d, dc
        it = ups["PI"] - ups["PS"] - ups["SI"] + ups["SS"]
        C["eff_interaction_sq"] += sq(it)
        C["eff_interaction_gH"] += dot(gH, it)
        itc = flat["D.PI"] - flat["D.PS"] - flat["D.SI"] + flat["D.SS"]
        C["cum_eff_interaction_sq"] += sq(itc)
        C["n"] += u.numel()
        del it, itc
        self.cf.put(i, flat)
