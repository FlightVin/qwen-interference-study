"""Rough model of the rescue's hard-math step (report-final Appendix B.6), exploratory. Reads the shared-state runs'
per-step records (read-only) to estimate kappa: the memory-weighted ratio of hard-math squared gradient as it entered
the shared state (global clip) to what clipping hard math on its own would give, over steps 1-256. Then evaluates
ratio(n) = sqrt[(1 - b2^(256+n)) / (b2^n (1 - b2^256) kappa / s + 1 - b2^n)], with s the memory-weighted hard-math
share in rounds 57-64 (Table A.2). Usage: python rescue_model.py"""
import json
from pathlib import Path

RES = Path(__file__).resolve().parents[2] / "artifacts" / "results"
B2 = 0.999
SHARE = {2: 0.052, 3: 0.069}   # memory-weighted share, rounds 57-64 (appx_f_recovery.json)


def kappa(seed):
    st = []
    for line in (RES / f"s01-u-s{seed}-x64" / "rounds.jsonl").read_text().splitlines():
        for s in json.loads(line)["steps"]:
            h = s["hard"]
            if h.get("arrived") and h["norm_pre"] > 0:
                own = min(1.0, 1.0 / h["norm_pre"])
                st.append((s["t"], h["coef"] ** 2 * h["norm_pre"] ** 2, own ** 2 * h["norm_pre"] ** 2))
    T = max(t for t, _, _ in st)
    return sum(B2 ** (T - t) * a for t, a, _ in st) / sum(B2 ** (T - t) * b for t, _, b in st)


def ratio(n, s, k):
    return ((1 - B2 ** (256 + n)) / (B2 ** n * (1 - B2 ** 256) * k / s + 1 - B2 ** n)) ** 0.5


if __name__ == "__main__":
    for seed, s in SHARE.items():
        k = kappa(seed)
        print(f"seed {seed}: kappa {k:.2f}; predicted step at round 72 {ratio(32, s, k):.2f}, at round 128 "
              f"{ratio(256, s, k):.2f}; with kappa = 1: {ratio(32, s, 1):.2f}, {ratio(256, s, 1):.2f}; "
              f"weight of pre-switch steps in v-hat at round 128 {B2**256*(1-B2**256)/(1-B2**512):.2f}")
