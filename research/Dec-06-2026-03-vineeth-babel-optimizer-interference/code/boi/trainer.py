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
        return {k: v.to(self.device, non_blocking=True) for k, v in st.items()}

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
                 vcross_layers=("L00", "L13", "L27", "embed")):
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
                "resident": self.opt.resident}

    # ------------------------------------------------------------------ log-probabilities
    def _ctx(self):
        return torch.autocast("cuda", dtype=torch.bfloat16) if self.autocast else contextlib.nullcontext()

    def token_logps(self, prompt_ids, comp_ids, grad: bool, entropy: bool = False):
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
                    n1 += float(p.grad.double().pow(2).sum())
                    g1[i] = p.grad.detach().to("cpu", copy=True) if not self.opt.resident else p.grad.detach().clone()
            self.zero_grad()
        s2 = self.backward_problem(problems[1], adv[1], beh[1])
        n2 = d12 = 0.0
        for i, p in enumerate(self.params):
            if p.grad is not None:
                n2 += float(p.grad.double().pow(2).sum())
                if i in g1:
                    gi = g1[i].to(self.device, non_blocking=True)
                    d12 += float((p.grad.double() * gi.double()).sum())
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
            gH = gH_raw(i).double()
            hh = float(gH.pow(2).sum())
            tot["hh"] += hh
            L[self.layer[i]]["hh"] += hh
            if mixed:
                gR = self._grad(i).double()
                rr, hr = float(gR.pow(2).sum()), float((gH * gR).sum())
                tot["rr"] += rr
                tot["hr"] += hr
                tot["abs_hr"] += float((gH * gR).abs().sum())
                tot["neg_coords"] += float(((gH * gR) < 0).sum())
                tot["nz_coords"] += float(((gH * gR) != 0).sum())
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
            gH = gH_raw(i).mul(c)
            gR = self._grad(i).mul(c) if mixed else None
            g = gH + gR if mixed else gH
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
                Ufull = self._replay(i, st, gH_raw(i), self._grad(i) if mixed else None, c, cH, cR, t, rep, p, grp)

            # live update with the math momentum mapped through the same transform
            aux = None
            ds = None
            if mixed:
                ds = self.diag.get(i)
                if ds is None:
                    ds = self._init_diag(i, p, grp)
                if not soap_first:
                    mh = O.task_momentum_update(ds, gH, cfg, grp)
                    aux = {"H": mh} if mh is not None else None
                if "vH" in ds:
                    ds["vH"].mul_(b2).addcmul_(gH, gH, value=1 - b2)
                    ds["vR"].mul_(b2).addcmul_(gR, gR, value=1 - b2)
                    if "vX" in ds:
                        ds["vX"].mul_(b2).addcmul_(gH, gR, value=1 - b2)
            u, ua = O.update(st, g, t, cfg, grp, aux)
            if mixed:
                if "vH" in ds:
                    self._adam_v_diag(A, AL[lay], grp, st, ds)
                self.diag.put(i, ds)
            self.opt.put(i, st)
            if Ufull is not None:     # the replay of the full step must reproduce the live update
                rep["live_resid_sq"] += float((u.double() - Ufull).pow(2).sum())
                rep["live_sq"] += float(u.double().pow(2).sum())
            p.sub_(u)

            uH = ua.get("H") if mixed else u
            ud = u.double()
            gHd = gH.double()
            pp = float(p.double().pow(2).sum())
            for acc in (A, AL[lay], AG[grp]):
                acc["uu"] += float(ud.pow(2).sum())
                acc["pp"] += pp
                acc["gH_u"] += float((gHd * ud).sum())
                acc["n"] += p.numel()
            if mixed:
                gRd = gR.double()
                for acc in (A, AL[lay], AG[grp]):
                    acc["gR_u"] += float((gRd * ud).sum())
                if uH is not None:
                    uHd = uH.double()
                    uRd = ud - uHd
                    for acc in (A, AL[lay], AG[grp]):
                        acc["uHuH"] += float(uHd.pow(2).sum())
                        acc["uRuR"] += float(uRd.pow(2).sum())
                        acc["uHuR"] += float((uHd * uRd).sum())
                        acc["gH_uH"] += float((gHd * uHd).sum())
                        acc["gH_uR"] += float((gHd * uRd).sum())
                        acc["gR_uR"] += float((gRd * uRd).sum())
                        acc["gR_uH"] += float((gRd * uHd).sum())
                        acc["attr_n"] += p.numel()
                if ds is not None and "bH" in ds:   # sgd / muon matrices: math momentum energy share
                    bH = ds["bH"].double()
                    bR = st["b"].double() - bH
                    for acc in (A, AL[lay], AG[grp]):
                        acc["bHbH"] += float(bH.pow(2).sum())
                        acc["bRbR"] += float(bR.pow(2).sum())
                        acc["bHbR"] += float((bH * bR).sum())
        self.zero_grad()
        if mixed:
            self.gstore.d.clear()

        # ---- step summary (dot products with the UNclipped task gradients: divide by c)
        D.update({"u_norm": math.sqrt(A["uu"]), "w_norm": math.sqrt(A["pp"]),
                  "rel_motion": math.sqrt(A["uu"] / A["pp"]) if A["pp"] > 0 else None,
                  "gH_dot_u": A["gH_u"] / c})
        if mixed:
            D["gR_dot_u"] = A["gR_u"] / c
            if A["attr_n"]:
                D.update({"uH_norm_attr": math.sqrt(A["uHuH"]), "uR_norm_attr": math.sqrt(A["uRuR"]),
                          "uH_dot_uR": A["uHuR"], "attr_coverage": A["attr_n"] / self.n_weights,
                          "cos_uH_uR": A["uHuR"] / math.sqrt(A["uHuH"] * A["uRuR"]) if A["uHuH"] > 0 and A["uRuR"] > 0 else None,
                          "gH_dot_uH": A["gH_uH"] / c, "gH_dot_uR": A["gH_uR"] / c,
                          "gR_dot_uR": A["gR_uR"] / c, "gR_dot_uH": A["gR_uH"] / c})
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
        x, y = x.double(), y.double()
        xx, yy, xy = float(x.pow(2).sum()), float(y.pow(2).sum()), float((x * y).sum())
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
        v, vH, vR = st["v"].double(), ds["vH"].double(), ds["vR"].double()
        sv, sh, sr = float(v.sum()), float(vH.sum()), float(vR.sum())
        xd = (v - vH - vR) / 2
        for acc in (A, AL):
            acc["v_sum"] += sv
            acc["vH_sum"] += sh
            acc["vR_sum"] += sr
            acc["vX_derived_sum"] += float(xd.sum())
            acc["vX_derived_abs"] += float(xd.abs().sum())
            if "vX" in ds:
                vX = ds["vX"].double()
                acc["v_sum_sub"] += sv
                acc["vX_sum_sub"] += float(vX.sum())
                acc["vX_abs_sub"] += float(vX.abs().sum())
                acc["vXd_sum_sub"] += float(xd.sum())
                acc["vid_resid_abs_sub"] += float((v - vH - vR - 2 * vX).abs().sum())

    def _replay(self, i, st, gH_raw, gR_raw, c, cH, cR, t, rep, p, grp):
        """U(S) from cloned pre-step state. Live state is untouched (clones only)."""
        cfg = self.cfg
        U = lambda g: O.update(O.clone_state(st), g, t, cfg, grp)[0].double()
        z = torch.zeros_like(gH_raw)
        U0 = U(z)
        gHd = gH_raw.double()
        variants = {"fx": (c, c)} if gR_raw is None else {"fx": (c, c), "rc": (cH, cR)}
        if gR_raw is None:
            UH = U(gH_raw * c)
            phiH = UH - U0
            for k, v in (("carry_sq", U0.pow(2).sum()), ("UH_sq", UH.pow(2).sum()), ("phiH_sq", phiH.pow(2).sum()),
                         ("gH_phiH", (gHd * phiH).sum()), ("gH_carry", (gHd * U0).sum()), ("phiH_carry", (phiH * U0).sum())):
                rep["fx_" + k] += float(v)
            rep["n_tensors"] += 1
            return UH
        gRd = gR_raw.double()
        UHR = U(gH_raw * c + gR_raw * c)      # same arithmetic as the live step
        for name, (kh, kr) in variants.items():
            UH, UR = U(gH_raw * kh), U(gR_raw * kr)
            I = UHR - UH - UR + U0
            phiH = (UH - U0 + UHR - UR) / 2
            phiR = (UR - U0 + UHR - UH) / 2
            vals = {"carry_sq": U0.pow(2).sum(), "UH_sq": UH.pow(2).sum(), "UR_sq": UR.pow(2).sum(), "UHR_sq": UHR.pow(2).sum(),
                    "I_sq": I.pow(2).sum(), "phiH_sq": phiH.pow(2).sum(), "phiR_sq": phiR.pow(2).sum(),
                    "phiH_phiR": (phiH * phiR).sum(), "gH_phiH": (gHd * phiH).sum(), "gH_phiR": (gHd * phiR).sum(),
                    "gR_phiR": (gRd * phiR).sum(), "gR_phiH": (gRd * phiH).sum(), "gH_carry": (gHd * U0).sum(),
                    "gH_I": (gHd * I).sum(), "decomp_resid_sq": (U0 + phiH + phiR - UHR).pow(2).sum()}
            for k, v in vals.items():
                rep[f"{name}_{k}"] += float(v)
        rep["n_tensors"] += 1
        return UHR
