"""Additional optimization analyses.

1. Paired comparison of the allocations of optimization.csv: every plan is
   evaluated on the same 10^6 draws (common random numbers); the difference
   J(method) - J(CF) is reported with a 95% batch-means interval
   (100 batches of 10^4 draws).
2. Variability of the SAA solutions across training seeds (5 seeds, N=100k).
3. A decision in which the higher moments can matter: each threat can be
   mitigated by reducing its probability, p_i0 exp(-x_i/c_i), or by reducing
   the spread of its impact, sigma_i0 exp(-y_i/d_i) with the median kept
   fixed. Budget B, objective J = spend + q_alpha, alpha in {0.90, 0.99}.
   CF and normal approximation solved with SLSQP; each plan evaluated on
   common draws.
Writes results/opt_paired.csv, results/opt_saa_seeds.csv,
results/opt_spread.csv, results/opt_spread_alloc.csv.
"""
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import optimize_mitigation as om
from cfmodel import aggregate, z_cf, complex_step_grad

OUT = om.OUT
N_EVAL = 1_000_000
N_BATCH = 100
EVAL_SEED = 2718
REGS = [("baseline", "risk_register_baseline.csv"),
        ("highunc", "risk_register_high_uncertainty.csv")]
B = 40_000


# ---------------------------------------------------------------- evaluation
def draws(k, seed=EVAL_SEED, chunk=100_000):
    """Yield (U, Z) chunks; identical for every plan (common random numbers)."""
    for c in range(N_EVAL // chunk):
        rng = np.random.default_rng([seed, c])
        yield rng.random((chunk, k)), rng.standard_normal((chunk, k))


def outcomes(p, mu, sigma, s):
    xs = []
    for U, Z in draws(len(p)):
        xs.append(((U < p) * np.exp(mu + sigma * Z) * s).sum(axis=1))
    return np.concatenate(xs)


def q_of(X, alpha):
    i = int(np.ceil(alpha * len(X))) - 1
    return np.partition(X, i)[i]


def batch_q(X, alpha):
    return np.array([q_of(b, alpha) for b in np.split(X, N_BATCH)])


def paired(Xa, Xb, alpha, extra=0.0):
    """J(a) - J(b) on common draws; extra = spend(a) - spend(b)."""
    d = q_of(Xa, alpha) - q_of(Xb, alpha) + extra
    bd = batch_q(Xa, alpha) - batch_q(Xb, alpha) + extra
    half = 1.984 * bd.std(ddof=1) / np.sqrt(N_BATCH)
    return d, d - half, d + half


# --------------------------------------------------------- 1. paired diffs
def part1():
    al = pd.read_csv(OUT / "optimization_alloc.csv")
    rows = []
    for key, fname in REGS:
        P = om.setup(fname)
        X, spend = {}, {}
        for m in ["CF", "Normal", "SAA-20k", "SAA-100k"]:
            x = al[(al.register == key) & (al.method == m)].x.to_numpy()
            X[m] = outcomes(om.probs(P, x), P["mu"], P["sigma"], P["s"])
            spend[m] = x.sum()
        for m in ["Normal", "SAA-20k", "SAA-100k"]:
            d, lo, hi = paired(X[m], X["CF"], om.ALPHA, spend[m] - spend["CF"])
            rows.append(dict(register=key, method=m, diff=d, lo=lo, hi=hi))
            print(key, m, round(d), round(lo), round(hi))
    pd.DataFrame(rows).to_csv(OUT / "opt_paired.csv", index=False)


# --------------------------------------------------------- 2. SAA seeds
def part2():
    al = pd.read_csv(OUT / "optimization_alloc.csv")
    rows = []
    for key, fname in REGS:
        P = om.setup(fname)
        xcf = al[(al.register == key) & (al.method == "CF")].x.to_numpy()
        Xcf = outcomes(om.probs(P, xcf), P["mu"], P["sigma"], P["s"])
        for seed in [11, 22, 33, 44, 55]:
            x, t, nfev, ok = om.solve_saa(P, B, 100_000, seed)
            X = outcomes(om.probs(P, x), P["mu"], P["sigma"], P["s"])
            d, lo, hi = paired(X, Xcf, om.ALPHA, x.sum() - xcf.sum())
            rows.append(dict(register=key, seed=seed, spend=x.sum(), diff=d,
                             lo=lo, hi=hi, runtime_s=t, evaluations=nfev))
            print(key, seed, round(x.sum()), round(d), round(lo), round(hi), round(t, 1))
    pd.DataFrame(rows).to_csv(OUT / "opt_saa_seeds.csv", index=False)


# --------------------------------------------------------- 3. spread lever
def spread_setup(fname):
    P = om.setup(fname)
    thr = P["thr"]
    ed = np.exp(P["mu"] + P["sigma"] ** 2 / 2)
    rng = np.random.default_rng(om.SEED + 1)
    P["d"] = ed[thr] * rng.uniform(0.05, 0.25, len(thr))
    return P


def params(P, v):
    n = len(P["thr"])
    x, y = v[:n], v[n:]
    cplx = np.iscomplexobj(v)
    p = P["p0"].astype(complex if cplx else float).copy()
    sg = P["sigma"].astype(complex if cplx else float).copy()
    p[P["thr"]] = P["p0"][P["thr"]] * np.exp(-x / P["c"])
    sg[P["thr"]] = P["sigma"][P["thr"]] * np.exp(-y / P["d"])
    return p, sg


def q_approx(P, v, alpha, kind):
    p, sg = params(P, v)
    mean, sd, g1, g2 = aggregate(p, P["mu"], sg, P["s"])
    if kind == "CF":
        return mean + sd * z_cf(alpha, g1, g2)
    return mean + sd * NormalDist().inv_cdf(alpha)


def solve(P, alpha, kind):
    n2 = 2 * len(P["thr"])
    f = lambda v: (v.sum() + q_approx(P, v, alpha, kind)).real
    g = lambda v: complex_step_grad(lambda z: z.sum() + q_approx(P, z, alpha, kind), v)
    cons = [{"type": "ineq", "fun": lambda v: B - v.sum(), "jac": lambda v: -np.ones(n2)}]
    best = None
    rng = np.random.default_rng(7)
    t0 = time.perf_counter()
    for k in range(5):
        v0 = np.zeros(n2) if k == 0 else rng.dirichlet(np.ones(n2)) * B * rng.uniform(0.2, 1)
        r = minimize(f, v0, jac=g, method="SLSQP", bounds=[(0, B)] * n2,
                     constraints=cons, options={"maxiter": 1000, "ftol": 1e-10})
        if best is None or r.fun < best.fun:
            best = r
    return best.x, time.perf_counter() - t0


def part3():
    rows, alloc = [], []
    for key, fname in REGS:
        P = spread_setup(fname)
        n = len(P["thr"])
        for alpha in [0.90, 0.99]:
            sol, X = {}, {}
            for kind in ["CF", "Normal"]:
                v, t = solve(P, alpha, kind)
                sol[kind] = v
                p, sg = params(P, v)
                X[kind] = outcomes(p, P["mu"], sg, P["s"])
                rows.append(dict(register=key, alpha=alpha, method=kind,
                                 spend=v.sum(), spend_prob=v[:n].sum(),
                                 spend_spread=v[n:].sum(),
                                 J_approx=float(v.sum() + q_approx(P, v, alpha, kind).real),
                                 J_mc=v.sum() + q_of(X[kind], alpha), runtime_s=t))
                for j, i in enumerate(P["thr"]):
                    alloc.append(dict(register=key, alpha=alpha, method=kind,
                                      risk=P["df"]["ID"][i], x_prob=v[j], y_spread=v[n + j]))
            d, lo, hi = paired(X["Normal"], X["CF"], alpha,
                               sol["Normal"].sum() - sol["CF"].sum())
            dist = np.abs(sol["Normal"] - sol["CF"]).sum() / (2 * B)
            rows.append(dict(register=key, alpha=alpha, method="Normal-CF",
                             diff=d, lo=lo, hi=hi, dist=dist))
            print(key, alpha, {k: (round(sol[k][:n].sum()), round(sol[k][n:].sum())) for k in sol},
                  "diff", round(d), round(lo), round(hi), "dist", round(dist, 3))
    pd.DataFrame(rows).to_csv(OUT / "opt_spread.csv", index=False)
    pd.DataFrame(alloc).to_csv(OUT / "opt_spread_alloc.csv", index=False)


# ------------------------------------------- 4. SAA polish of the spread plans
def part4():
    """Well-resolved benchmark: start a sample-average optimisation (N=100k,
    COBYLA) from the CF and normal plans and from zero; evaluate every result
    on the common evaluation draws."""
    sp = pd.read_csv(OUT / "opt_spread_alloc.csv")
    rows = []
    for key, fname in REGS:
        P = spread_setup(fname)
        n = len(P["thr"])
        k = len(P["p0"])
        rng = np.random.default_rng(99)
        U = rng.random((100_000, k))
        Z = rng.standard_normal((100_000, k))
        for alpha in [0.90, 0.99]:
            idx = int(np.ceil(alpha * len(U))) - 1

            def f(v):
                v = np.clip(v, 0, None)
                p, sg = params(P, v)
                X = ((U < p) * np.exp(P["mu"] + sg * Z) * P["s"]).sum(axis=1)
                return v.sum() + np.partition(X, idx)[idx]

            cons = [{"type": "ineq", "fun": lambda v: B - v.sum()}] + [
                {"type": "ineq", "fun": (lambda v, j=j: v[j])} for j in range(2 * n)]
            starts = {}
            for kind in ["CF", "Normal"]:
                a = sp[(sp.register == key) & (sp.alpha == alpha) & (sp.method == kind)]
                starts[kind] = np.concatenate([a.x_prob.to_numpy(), a.y_spread.to_numpy()])
            p, sg = params(P, starts["CF"])
            Xcf = outcomes(p, P["mu"], sg, P["s"])
            Jcf = starts["CF"].sum() + q_of(Xcf, alpha)
            for name, v0 in [("zero", np.zeros(2 * n)), ("from CF", starts["CF"]),
                             ("from Normal", starts["Normal"])]:
                t0 = time.perf_counter()
                r = minimize(f, v0, method="COBYLA", constraints=cons,
                             options={"maxiter": 4000, "rhobeg": 500.0, "tol": 0.01})
                v = np.clip(r.x, 0, None)
                if v.sum() > B:
                    v *= B / v.sum()
                p, sg = params(P, v)
                X = outcomes(p, P["mu"], sg, P["s"])
                d, lo, hi = paired(X, Xcf, alpha, v.sum() - starts["CF"].sum())
                rows.append(dict(register=key, alpha=alpha, start=name, J_mc=v.sum() + q_of(X, alpha),
                                 J_mc_cf=Jcf, diff_vs_cf=d, lo=lo, hi=hi,
                                 spend_prob=v[:n].sum(), spend_spread=v[n:].sum(),
                                 runtime_s=time.perf_counter() - t0, evals=r.nfev))
                print(key, alpha, name, round(d), round(lo), round(hi), round(v[:n].sum()), round(v[n:].sum()),
                      round(time.perf_counter() - t0), r.nfev)
    pd.DataFrame(rows).to_csv(OUT / "opt_spread_saa.csv", index=False)


if __name__ == "__main__":
    import sys
    parts = sys.argv[1:] or ["1", "2", "3", "4"]
    if "1" in parts:
        part1()
    if "3" in parts:
        part3()
    if "4" in parts:
        part4()   # reads the plans written by part 3
    if "2" in parts:
        part2()
