"""Toy check for report-final Appendix B.5 (exploratory): what skipping Adam's empty steps does to step sizes when a
task has a gradient on a fraction f of steps. Independent Gaussian gradients (mean 0.1, unit noise) in 20,000 weights,
192 steps, the study's Adam settings (beta1 0.9, beta2 0.999, eps 1e-8, bias correction). Compares "skip empty steps"
with "step every time" on: mean update norm on gradient-carrying steps (per-gradient ratio), summed update norm,
distance from the start, and movement along the true mean direction. Usage: python skip_toy.py"""
import numpy as np


def run(skip, f=0.4, T=192, d=20000, seed=0, b1=0.9, b2=0.999, mu=0.1):
    r = np.random.default_rng(seed)
    arr = r.random(T) < f
    m, v, th, t = np.zeros(d), np.zeros(d), np.zeros(d), 0
    per_grad, summed = [], 0.0
    for k in range(T):
        g = (mu + r.standard_normal(d)) if arr[k] else np.zeros(d)
        if skip and not arr[k]:
            continue
        t += 1
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        u = (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + 1e-8)
        n = np.linalg.norm(u)
        summed += n
        th -= u
        if arr[k]:
            per_grad.append(n)
    return np.mean(per_grad), summed, np.linalg.norm(th), th.mean()


if __name__ == "__main__":
    for seed in range(3):
        a, s = run(False, seed=seed), run(True, seed=seed)
        print(f"seed {seed}: per-gradient {s[0]/a[0]:.2f}; summed {s[1]/a[1]:.2f}; distance {s[2]/a[2]:.2f}; "
              f"along the mean direction {s[3]/a[3]:.2f}")
