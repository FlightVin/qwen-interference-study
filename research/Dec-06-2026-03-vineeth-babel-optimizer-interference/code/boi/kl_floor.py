"""Measurement check for the policy-drift statistic (GPU, ~10 min). Read-only on study data.

python -m boi.kl_floor --phase A --results DIR

Question: the LR pilots show per-token k3 KL(behavior||current) of ~4e-4 at step positions 2-4 for Adam and Muon at
both 1e-6 and 2e-6, flat across positions and LRs. Is that a floor of the measurement (bf16 autocast forward of fp32
master weights) rather than policy motion?
Method: the original weights w0 (fp32), 8 baseline answers of selected math train items (completions cut to 768
tokens). Direction d = -sign(grad of the summed answer log-probs) (an Adam-like first step) and a random-sign
direction. For each step size s: weights w0 + s*d; per-token log-probs under (a) bf16 autocast, as the trainer, and
(b) full fp32; k3 against the same precision's log-probs at w0; fraction of weights whose bf16 cast changes.
Expectation without a floor: k3 grows ~ s^2 in both precisions.
"""

import argparse
import gzip
import json
import time
from pathlib import Path

import torch

from boi.common import MODELS, PHASES, PROJ_DATA, save_json

STEPS = [0.0, 1e-8, 1e-7, 3e-7, 1e-6, 2e-6, 4e-6, 1e-5, 3e-5, 1e-4]
CUT = 768


def logps(model, ids, P, bf16):
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else torch.autocast("cuda", enabled=False)
    with torch.no_grad(), ctx:
        h = model.model(input_ids=ids).last_hidden_state[0, P - 1:-1]
        lg = model.lm_head(h).float()
        return lg.gather(1, ids[0, P:][:, None])[:, 0] - torch.logsumexp(lg, dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="A")
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ph = PHASES[a.phase]
    rev = MODELS[ph.model]
    tok = AutoTokenizer.from_pretrained(ph.model, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(ph.model, revision=rev, dtype=torch.float32).cuda()
    model.eval()
    pdir = PROJ_DATA / f"phase{a.phase}"
    sel = {x["id"]: x for x in json.loads((pdir / "selected" / "math_train.json").read_text())["items"]}
    seqs = []
    for gz in sorted((pdir / "baseline" / "math" / "texts").glob("*.jsonl.gz")):
        for l in gzip.open(gz, "rt"):
            r = json.loads(l)
            if r["id"] in sel and len(seqs) < 8:
                it = sel[r["id"]]
                p = tok(tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=ph.thinking),
                        add_special_tokens=False)["input_ids"]
                c = tok(r["texts"][0]["text"], add_special_tokens=False)["input_ids"][:CUT]
                seqs.append((torch.tensor([p + c], device="cuda"), len(p)))
        if len(seqs) >= 8:
            break
    params = [p for p in model.parameters()]
    w0 = [p.detach().clone() for p in params]
    # gradient of the summed log-probs (bf16 autocast, like the trainer)
    model.zero_grad(set_to_none=True)
    for ids, P in seqs:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.model(input_ids=ids).last_hidden_state[0, P - 1:-1]
            lg = model.lm_head(h).float()
            lp = (lg.gather(1, ids[0, P:][:, None])[:, 0] - torch.logsumexp(lg, dim=1)).sum()
        lp.backward()
    dirs = {"grad_sign": [(-torch.sign(p.grad)).to(torch.int8) for p in params]}
    g = torch.Generator(device="cuda").manual_seed(0)
    dirs["random_sign"] = [(torch.randint(0, 2, p.shape, device="cuda", generator=g, dtype=torch.int8) * 2 - 1)
                           for p in params]
    model.zero_grad(set_to_none=True)
    base = {bf: [logps(model, ids, P, bf) for ids, P in seqs] for bf in (True, False)}
    n_tok = sum(int(x.numel()) for x in base[True])
    out = {"n_answers": len(seqs), "tokens": n_tok, "bf16_vs_fp32_k3_at_w0": None, "rows": []}
    d = torch.cat([b - f for b, f in zip(base[True], base[False])])
    out["bf16_vs_fp32_k3_at_w0"] = float((torch.exp(d) - 1 - d).mean())
    for name, D in dirs.items():
        for s in STEPS:
            t0 = time.time()
            changed = 0
            with torch.no_grad():
                for p, w, dd in zip(params, w0, D):
                    p.copy_(w + s * dd.float())
                    changed += int((p.to(torch.bfloat16) != w.to(torch.bfloat16)).sum())
            row = {"dir": name, "step": s, "bf16_changed_frac": changed / sum(p.numel() for p in params)}
            for bf in (True, False):
                lr_ = torch.cat([logps(model, ids, P, bf) for ids, P in seqs]) - torch.cat(base[bf])
                row["k3_bf16" if bf else "k3_fp32"] = float((torch.exp(lr_) - 1 - lr_).mean())
                row["abs_logratio_bf16" if bf else "abs_logratio_fp32"] = float(lr_.abs().mean())
            row["seconds"] = time.time() - t0
            out["rows"].append(row)
            print(json.dumps(row), flush=True)
    with torch.no_grad():
        for p, w in zip(params, w0):
            p.copy_(w)
    save_json(Path(a.results) / "kl_floor.json", out)


if __name__ == "__main__":
    main()
