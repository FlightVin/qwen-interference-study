"""Arithmetic check of the 'shared normalizer' claims. Two tasks with ORTHOGONAL expected gradients.
Hard: rare arrivals (f_h), small norm. Companion: frequent arrivals, norm RHO x larger, goes quiet
after step T_SAT (it is 'solved'). No feedback: arrival rates are fixed, so this isolates the optimizer.
Metric: displacement along the hard task's true direction, as a fraction of the hard-only run."""
import numpy as np

D, T, LR, B1, EPS = 4096, 192, 1.0, 0.9, 1e-12
RHO, F_H, SNR, CLIP = 4.0, 0.4, 0.5, 1.0

def stream(seed, f_c_early=1.0, f_c_late=0.3, t_sat=64, rho=RHO, f_h=F_H):
    r = np.random.default_rng(seed)
    mu_h = r.choice([-1, 1], D) / np.sqrt(D)          # unit vector
    mu_c = r.choice([-1, 1], D) / np.sqrt(D)          # ~orthogonal to mu_h
    gh, gc = np.zeros((T, D)), np.zeros((T, D))
    for t in range(T):
        if r.random() < f_h:
            gh[t] = 0.5 * (SNR * mu_h + r.normal(0, 1 / np.sqrt(D), D)) / np.sqrt(1 + SNR**2)
        if r.random() < (f_c_early if t < t_sat else f_c_late):
            gc[t] = 0.5 * rho * (SNR * mu_c + r.normal(0, 1 / np.sqrt(D), D)) / np.sqrt(1 + SNR**2)
    return mu_h, mu_c, gh, gc

class Adam:
    def __init__(s, b2=0.999): s.m = np.zeros(D); s.v = np.zeros(D); s.t = 0; s.b2 = b2
    def step(s, g):
        s.t += 1
        s.m = B1 * s.m + (1 - B1) * g; s.v = s.b2 * s.v + (1 - s.b2) * g * g
        return -LR * (s.m / (1 - B1**s.t)) / (np.sqrt(s.v / (1 - s.b2**s.t)) + EPS)

def clip(g, c=CLIP):
    n = np.linalg.norm(g); return g if n <= c or c is None else g * c / n

def run(kind, mu_h, mu_c, gh, gc, b2=0.999):
    ph = pc = 0.0
    if kind == "hard_only":
        o = Adam(b2)
        for t in range(T): ph += -o.step(clip(gh[t])) @ mu_h
    elif kind in ("shared", "shared_noclip"):
        o = Adam(b2)
        for t in range(T):
            g = gh[t] + gc[t]; u = o.step(g if kind == "shared_noclip" else clip(g)); ph += -u @ mu_h; pc += -u @ mu_c
    elif kind == "alternate":                      # task 1: one dataset per step, ONE optimizer state
        o = Adam(b2)
        for t in range(T):
            for g in (gh[t], gc[t]):
                u = o.step(clip(g)); ph += -u @ mu_h; pc += -u @ mu_c
        ph /= 2; pc /= 2          # two optimizer steps per data step: report at a matched step budget
    elif kind in ("per_task", "per_task_event"):   # task 3 (and task 4: step a state only on its own arrivals)
        oh, oc = Adam(b2), Adam(b2)
        for t in range(T):
            for o, g in ((oh, gh[t]), (oc, gc[t])):
                if kind == "per_task_event" and not g.any(): continue
                u = o.step(clip(g)); ph += -u @ mu_h; pc += -u @ mu_c
    elif kind == "energy_eq":                      # scalar per-task scale, shared Adam, lr * sqrt(2)
        o = Adam(b2); eh = ec = 1e-12; n = 0
        for t in range(T):
            n += 1; eh = max(eh + (gh[t] @ gh[t] - eh) / n, 1e-12); ec = max(ec + (gc[t] @ gc[t] - ec) / n, 1e-12)
            u = np.sqrt(2) * o.step(gh[t] / np.sqrt(eh) + gc[t] / np.sqrt(ec)); ph += -u @ mu_h; pc += -u @ mu_c
    elif kind == "comp_only":
        o = Adam(b2)
        for t in range(T): pc += -o.step(clip(gc[t])) @ mu_c
    return ph, pc

def table(title, kw, kinds, b2s=(0.999,)):
    print(f"\n{title}")
    res = {}
    for seed in range(12):
        s = stream(seed, **kw)
        base_h = run("hard_only", *s)[0]; base_c = run("comp_only", *s)[1]
        for k in kinds:
            for b2 in b2s:
                ph, pc = run(k, *s, b2=b2)
                res.setdefault((k, b2), []).append((ph / base_h, pc / base_c))
    for (k, b2), v in res.items():
        a = np.array(v)
        print(f"  {k:16} b2={b2:<6} hard progress {a[:,0].mean():5.2f} (sd {a[:,0].std():.2f})   companion progress {a[:,1].mean():5.2f}")

kinds = ["shared", "shared_noclip", "alternate", "energy_eq", "per_task", "per_task_event"]
table("A. Easy companion, 4x larger gradient, goes quiet at step 64 of 192 (hard-only = 1.00)",
      dict(f_c_early=1.0, f_c_late=0.3, t_sat=64), kinds, (0.999, 0.95))
table("B. Hard companion: rare arrivals forever (f_c = 0.4), 4x larger gradient",
      dict(f_c_early=0.4, f_c_late=0.4, t_sat=0), kinds)
table("C. Same-size companion (rho = 1), like the related set", dict(rho=1.0), ["shared", "per_task"])
table("D. Companion 4x SMALLER (as if long answers dominated): who is taxed flips", dict(rho=0.25), ["shared", "per_task"])

print("\nE. Hard-only: progress vs arrival rate f (relative to f = 1). sqrt(f) and f for comparison")
for f in (1.0, 0.5, 0.25, 0.1):
    out = {k: [] for k in ("wall", "event")}
    for seed in range(12):
        s = stream(seed, f_h=f)
        out["wall"].append(run("hard_only", *s)[0])
        oh = Adam(); ph = 0.0
        for t in range(T):
            if s[2][t].any(): ph += -oh.step(clip(s[2][t])) @ s[0]
        out["event"].append(ph)
    if f == 1.0: ref = {k: np.mean(v) for k, v in out.items()}
    print(f"  f={f:4}: standard Adam {np.mean(out['wall'])/ref['wall']:.2f}   step-only-on-arrival {np.mean(out['event'])/ref['event']:.2f}   sqrt(f)={np.sqrt(f):.2f}  f={f:.2f}")

print("\nF. Hard progress per 32-step window, easy companion that goes quiet at step 64 (hard-only = 1.00)")
W = 32
for b2 in (0.999, 0.95):
    acc = np.zeros((2, T // W))
    for seed in range(12):
        mu_h, mu_c, gh, gc = stream(seed, 1.0, 0.1, 64)
        for i, kind in enumerate(("hard_only", "shared")):
            o = Adam(b2)
            for t in range(T):
                g = gh[t] + (gc[t] if kind == "shared" else 0)
                acc[i, t // W] += -o.step(clip(g)) @ mu_h
    print(f"  b2={b2}: " + "  ".join(f"{x:.2f}" for x in acc[1] / acc[0]))
