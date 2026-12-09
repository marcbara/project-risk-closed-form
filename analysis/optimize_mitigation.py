"""Mitigation-budget allocation example (first problem, Section 7).

Decision: spend x_i >= 0 on threat i, which lowers its probability to
p_i(x_i) = p_i0 * exp(-x_i / c_i). Objective: the alpha-confidence total
budget J(x) = sum(x) + q_alpha(X(x)) (mitigation spend + expected risk
cost + contingency reserve), subject to sum(x) <= B.

Methods compared on the same problem:
  CF      closed-form q_alpha, SLSQP with exact complex-step gradients
  Normal  normal approximation of q_alpha, SLSQP (no skewness/kurtosis)
  SAA-N   sample-average approximation of q_alpha on N common random
          numbers, derivative-free COBYLA (simulation-based optimisation)
Every solution is then evaluated by an independent 10^6-draw simulation.
Writes results/optimization.csv and results/optimization_alloc.csv.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from cfmodel import (aggregate, z_cf, lognormal_params, simulate,
                     complex_step_grad)
from statistics import NormalDist

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "analysis" / "results"
ALPHA = 0.90
EVAL_SIMS = 1_000_000
SEED = 4242


def load(fname):
    df = pd.read_csv(DATA / fname)
    p = df["Probability"].to_numpy(float)
    mu, sigma = lognormal_params(df["P10"], df["P90"])
    s = np.where(df["Type"].str.lower() == "threat", 1.0, -1.0)
    return df, p, mu, sigma, s


def setup(fname):
    df, p0, mu, sigma, s = load(fname)
    thr = np.where(s > 0)[0]
    ed = np.exp(mu + sigma**2 / 2)
    rng = np.random.default_rng(SEED)
    # cost of cutting the probability by a factor e: 5%-25% of E[D_i]
    c = ed[thr] * rng.uniform(0.05, 0.25, len(thr))
    return dict(df=df, p0=p0, mu=mu, sigma=sigma, s=s, thr=thr, c=c)


def probs(P, x):
    p = P["p0"].astype(complex if np.iscomplexobj(x) else float).copy()
    p[P["thr"]] = P["p0"][P["thr"]] * np.exp(-x / P["c"])
    return p


def q_cf(P, x, alpha=ALPHA):
    mean, sd, g1, g2 = aggregate(probs(P, x), P["mu"], P["sigma"], P["s"])
    return mean + sd * z_cf(alpha, g1, g2)


def q_norm(P, x, alpha=ALPHA):
    mean, sd, _, _ = aggregate(probs(P, x), P["mu"], P["sigma"], P["s"])
    return mean + sd * NormalDist().inv_cdf(alpha)


class SAA:
    def __init__(self, P, n, seed):
        rng = np.random.default_rng(seed)
        k = len(P["p0"])
        self.U = rng.random((n, k))
        self.D = np.exp(P["mu"] + P["sigma"] * rng.standard_normal((n, k)))
        self.P = P
        self.idx = int(np.ceil(ALPHA * n)) - 1
        self.evals = 0

    def q(self, x):
        self.evals += 1
        p = probs(self.P, x)
        X = ((self.U < p) * self.D * self.P["s"]).sum(axis=1)
        return np.partition(X, self.idx)[self.idx]


def solve_smooth(P, qfun, B):
    n = len(P["thr"])
    f = lambda x: (x.sum() + qfun(P, x)).real
    g = lambda x: complex_step_grad(lambda z: z.sum() + qfun(P, z), x)
    cons = [{"type": "ineq", "fun": lambda x: B - x.sum(),
             "jac": lambda x: -np.ones(n)}]
    t0 = time.perf_counter()
    res = minimize(f, np.zeros(n), jac=g, method="SLSQP",
                   bounds=[(0, B)] * n, constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-10})
    return res.x, time.perf_counter() - t0, res.nfev, res.success


def solve_saa(P, B, n_sims, seed):
    n = len(P["thr"])
    saa = SAA(P, n_sims, seed)
    f = lambda x: x.sum() + saa.q(np.clip(x, 0, None))
    cons = [{"type": "ineq", "fun": lambda x: B - x.sum()}] + [
        {"type": "ineq", "fun": (lambda x, j=j: x[j])} for j in range(n)]
    t0 = time.perf_counter()
    res = minimize(f, np.zeros(n), method="COBYLA", constraints=cons,
                   options={"maxiter": 20000, "rhobeg": 1000.0, "tol": 0.01})
    x = np.clip(res.x, 0, None)
    if x.sum() > B:
        x *= B / x.sum()
    return x, time.perf_counter() - t0, saa.evals, res.success


def evaluate(P, x, seed):
    rng = np.random.default_rng(seed)
    p = probs(P, x)
    X = simulate(p, P["mu"], P["sigma"], P["s"], EVAL_SIMS, rng)
    X.sort()
    i = int(np.ceil(ALPHA * EVAL_SIMS)) - 1
    half = 1.96 * np.sqrt(EVAL_SIMS * ALPHA * (1 - ALPHA))
    lo = X[int(np.floor(i - half))]
    hi = X[int(np.ceil(i + half))]
    return x.sum() + X[i], x.sum() + lo, x.sum() + hi


def main():
    rows, alloc = [], []
    for key, fname, B in [("baseline", "risk_register_baseline.csv", 40_000),
                          ("highunc", "risk_register_high_uncertainty.csv", 40_000)]:
        P = setup(fname)
        n = len(P["thr"])
        zero = np.zeros(n)
        runs = {"none": (zero, 0.0, 0, True)}
        runs["CF"] = solve_smooth(P, q_cf, B)
        runs["Normal"] = solve_smooth(P, q_norm, B)
        for N in (20_000, 100_000):
            runs[f"SAA-{N//1000}k"] = solve_saa(P, B, N, seed=99)
        for m, (x, t, nfev, ok) in runs.items():
            j, jlo, jhi = evaluate(P, x, seed=123456)
            rows.append(dict(register=key, method=m, budget=B, spend=x.sum(),
                             J_cf=float(x.sum() + q_cf(P, x)),
                             J_mc=j, J_mc_lo=jlo, J_mc_hi=jhi,
                             runtime_s=t, evaluations=nfev, success=ok))
            for i, xi in zip(P["thr"], x):
                alloc.append(dict(register=key, method=m,
                                  risk=P["df"]["ID"][i], x=xi,
                                  c=P["c"][list(P["thr"]).index(i)],
                                  p0=P["p0"][i]))
            print(f"{key:9s} {m:9s} spend={x.sum():9.0f} J_cf={rows[-1]['J_cf']:10.0f} "
                  f"J_mc={j:10.0f} [{jlo:.0f},{jhi:.0f}] t={t:7.2f}s evals={nfev}")
    pd.DataFrame(rows).to_csv(OUT / "optimization.csv", index=False)
    pd.DataFrame(alloc).to_csv(OUT / "optimization_alloc.csv", index=False)


if __name__ == "__main__":
    main()
