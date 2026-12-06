"""GPU smoke test: engine start, effective decoding, chat templates, a throughput sample, grading round trip."""

import argparse
import json
import time

from boi.common import PHASES, PROMPT_PREFIX, save_json, vllm_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase", default="A")
    ap.add_argument("--n", type=int, default=256)
    a = ap.parse_args()
    from boi.engine import Engine
    from boi.grading import grade
    ph = PHASES[a.phase]
    t0 = time.time()
    eng = Engine(ph)
    res = {"engine_start_s": time.time() - t0, "effective": eng.effective_config()}
    from transformers import AutoTokenizer
    tok = eng.tok
    on = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    off = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    res["template_on"], res["template_off"] = on, off
    q = (f"{PROMPT_PREFIX}\n\nLet $S$ be the set of positive integers $n \\le 1000$ such that $n^2+1$ is divisible by 5. "
         "How many elements does $S$ have?")
    pid = eng.chat_ids(q)
    reqs = [(pid, vllm_seed("smoke", d)) for d in range(a.n)]
    t0 = time.time()
    outs = eng.generate(reqs)
    dt = time.time() - t0
    ntok = sum(len(o.token_ids) for o in outs)
    g = [grade({"type": "math", "gold": "400"}, o.text, o.finish_reason == "length", ph.thinking) for o in outs]
    res.update({"gen_seconds": dt, "gen_tokens": ntok, "tok_per_s": ntok / dt, "mean_len": ntok / len(outs),
                "max_len": max(len(o.token_ids) for o in outs), "truncated": sum(o.finish_reason == "length" for o in outs),
                "correct": sum(x[0] for x in g), "status": {s: sum(1 for x in g if x[2] == s) for s in {x[2] for x in g}},
                "sample_text": outs[0].text[-600:], "finish_reasons": sorted({o.finish_reason for o in outs})})
    # determinism of a seeded draw: same seed, alone vs in the batch
    again = eng.generate([reqs[3]])[0]
    res["seed_repeat_identical_alone_vs_batch"] = list(again.token_ids) == list(outs[3].token_ids)
    save_json(a.out, res)
    print(json.dumps({k: v for k, v in res.items() if k not in ("sample_text", "template_on", "template_off")}, indent=1))


if __name__ == "__main__":
    main()
