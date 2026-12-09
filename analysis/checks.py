"""Additional checks requested in review:
  1. closed-form sensitivities dCR/dp_i versus simulation (common random
     numbers, central differences) for the three most influential risks;
  2. multi-start SLSQP on the mitigation problem (local-optimum check);
  3. reserve-scale error of the CF objective at the CF optimum.
Writes results/checks_sens.csv, results/checks_multistart.csv,
results/checks_opt_reserve.csv."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from cfmodel import cf_reserve, lognormal_params, complex_step_grad, aggregate
import optimize_mitigation as om

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
DATA = om.DATA


def sensitivities():
    df = pd.read_csv(DATA / "risk_register_baseline.csv")
    p = df.Probability.to_numpy(float)
    mu, sg = lognormal_params(df.P10, df.P90)
    s = np.where(df.Type.str.lower() == "threat", 1.0, -1.0)
    g = complex_step_grad(lambda pp: cf_reserve(0.90, pp, mu, sg, s), p)
    cr = float(cf_reserve(0.90, p, mu, sg, s))
    top = np.argsort(-np.abs(g * p / cr))[:3]
    N, h = 2_000_000, 0.02
    rng = np.random.default_rng(555)
    U = rng.random((N, len(p)))
    D = np.exp(mu + sg * rng.standard_normal((N, len(p))))
    idx = int(np.ceil(0.90 * N)) - 1

    def reserve(pp):
        X = ((U < pp) * D * s).sum(axis=1)
        mean = aggregate(pp, mu, sg, s)[0]
        return np.partition(X, idx)[idx] - mean

    rows = []
    for i in top:
        up, dn = p.copy(), p.copy()
        up[i] += h
        dn[i] -= h
        fd = (reserve(up) - reserve(dn)) / (2 * h)
        rows.append(dict(risk=df.ID[i], name=df.Name[i], p=p[i],
                         dCR_dp_cf=g[i], dCR_dp_mc=fd))
    pd.DataFrame(rows).to_csv(RES / "checks_sens.csv", index=False)
    print(pd.DataFrame(rows))


def multistart():
    rows = []
    for key, fname in [("baseline", "risk_register_baseline.csv"),
                       ("highunc", "risk_register_high_uncertainty.csv")]:
        P = om.setup(fname)
        n = len(P["thr"])
        B = 40_000
        f = lambda x: (x.sum() + om.q_cf(P, x)).real
        g = lambda x: complex_step_grad(lambda z: z.sum() + om.q_cf(P, z), x)
        cons = [{"type": "ineq", "fun": lambda x: B - x.sum(),
                 "jac": lambda x: -np.ones(n)}]
        rng = np.random.default_rng(2024)
        for k in range(20):
            x0 = np.zeros(n) if k == 0 else rng.dirichlet(np.ones(n)) * B * rng.uniform(0, 1)
            r = minimize(f, x0, jac=g, method="SLSQP", bounds=[(0, B)] * n,
                         constraints=cons, options={"maxiter": 500, "ftol": 1e-10})
            rows.append(dict(register=key, start=k, J_cf=r.fun, success=r.success))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "checks_multistart.csv", index=False)
    print(df.groupby("register").J_cf.agg(["min", "max"]))


def opt_reserve():
    op = pd.read_csv(RES / "optimization.csv")
    al = pd.read_csv(RES / "optimization_alloc.csv")
    rows = []
    for key, fname in [("baseline", "risk_register_baseline.csv"),
                       ("highunc", "risk_register_high_uncertainty.csv")]:
        P = om.setup(fname)
        a = al[(al.register == key) & (al.method == "CF")]
        x = a.x.to_numpy()
        mean = float(aggregate(om.probs(P, x), P["mu"], P["sigma"], P["s"])[0])
        r = op[(op.register == key) & (op.method == "CF")].iloc[0]
        cr_cf = r.J_cf - r.spend - mean
        cr_mc = r.J_mc - r.spend - mean
        rows.append(dict(register=key, cr_cf=cr_cf, cr_mc=cr_mc,
                         err=(cr_cf - cr_mc) / cr_mc))
    pd.DataFrame(rows).to_csv(RES / "checks_opt_reserve.csv", index=False)
    print(pd.DataFrame(rows))


if __name__ == "__main__":
    sensitivities()
    multistart()
    opt_reserve()
