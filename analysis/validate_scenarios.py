"""Validation on the six named registers: reserve error, coverage, MC CIs,
normal-approximation benchmark and timings. Writes results/scenarios.csv
and results/timing.csv."""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cfmodel import (aggregate, cf_reserve, normal_reserve, simulate,
                     quantile_ci, lognormal_params, np2_reserve,
                     tgamma_reserve)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "analysis" / "results"
OUT.mkdir(exist_ok=True)

SCENARIOS = [
    ("baseline", "Baseline", "risk_register_baseline.csv"),
    ("small", "Small register", "risk_register_small.csv"),
    ("large", "Large register", "risk_register_large.csv"),
    ("hetero", "High heterogeneity", "risk_register_heterogeneous.csv"),
    ("balanced", "Balanced", "risk_register_balanced.csv"),
    ("highunc", "High uncertainty", "risk_register_high_uncertainty.csv"),
]
ALPHAS = [0.80, 0.90, 0.95, 0.99]
N_SIMS = 1_000_000
SEED = 20261209


def load(fname):
    df = pd.read_csv(DATA / fname)
    p = df["Probability"].to_numpy(float)
    mu, sigma = lognormal_params(df["P10"], df["P90"])
    s = np.where(df["Type"].str.lower() == "threat", 1.0, -1.0)
    return df, p, mu, sigma, s


def main():
    rows, timing = [], []
    for k, (key, label, fname) in enumerate(SCENARIOS):
        df, p, mu, sigma, s = load(fname)
        mean, sd, g1, g2 = aggregate(p, mu, sigma, s)
        m, v, _, _ = __import__("cfmodel").risk_cumulants(p, mu, sigma, s)
        maxshare = float(v.max() / v.sum())

        t0 = time.perf_counter()
        for _ in range(1000):
            cf_reserve(0.90, p, mu, sigma, s)
        t_cf = (time.perf_counter() - t0) / 1000

        rng = np.random.default_rng(SEED + k)
        t0 = time.perf_counter()
        x = simulate(p, mu, sigma, s, N_SIMS, rng)
        x.sort()
        q_mc90 = x[int(np.ceil(0.90 * N_SIMS)) - 1]
        t_mc = time.perf_counter() - t0
        timing.append(dict(key=key, n=len(p), t_cf_s=t_cf, t_mc_s=t_mc))

        for a in ALPHAS:
            q_mc = x[int(np.ceil(a * N_SIMS)) - 1]
            lo, hi = quantile_ci(x, a)
            r_mc = q_mc - mean
            r_cf = float(cf_reserve(a, p, mu, sigma, s))
            r_n = float(normal_reserve(a, p, mu, sigma, s))
            r_np2 = float(np2_reserve(a, p, mu, sigma, s))
            r_tg = float(tgamma_reserve(a, p, mu, sigma, s))
            cov_cf = np.searchsorted(x, mean + r_cf, side="right") / N_SIMS
            cov_n = np.searchsorted(x, mean + r_n, side="right") / N_SIMS
            rows.append(dict(
                key=key, label=label, n=len(p),
                n_threats=int((s > 0).sum()), n_opps=int((s < 0).sum()),
                mean=mean, sd=sd, g1=g1, g2=g2, max_var_share=maxshare,
                mc_mean=x.mean(), alpha=a,
                q_mc=q_mc, q_mc_lo=lo, q_mc_hi=hi,
                r_mc=r_mc, r_mc_lo=lo - mean, r_mc_hi=hi - mean,
                r_cf=r_cf, r_norm=r_n,
                err_cf_q=(mean + r_cf - q_mc) / abs(q_mc),
                err_cf_r=(r_cf - r_mc) / r_mc,
                err_n_r=(r_n - r_mc) / r_mc,
                err_np2_r=(r_np2 - r_mc) / r_mc,
                err_tg_r=(r_tg - r_mc) / r_mc,
                ci_half_r=(hi - lo) / 2 / r_mc,
                cov_cf=cov_cf, cov_norm=cov_n,
            ))
        print(f"{label:20s} g1={g1:.2f} g2={g2:.2f} "
              + " ".join(f"{r['alpha']:.2f}:{100*r['err_cf_r']:+.1f}%"
                         for r in rows if r['key'] == key))
    pd.DataFrame(rows).to_csv(OUT / "scenarios.csv", index=False)
    pd.DataFrame(timing).to_csv(OUT / "timing.csv", index=False)


if __name__ == "__main__":
    main()
