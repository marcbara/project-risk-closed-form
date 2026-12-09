"""Randomised register study: many registers per design family, reserve
error of CF, NP2 (three-cumulant), translated gamma and normal approximation
at four confidence levels.
  python random_registers.py            -> results/random_registers.csv
  python random_registers.py --holdout  -> results/random_registers_holdout.csv
  python random_registers.py --sparse   -> results/random_registers_sparse.csv
The hold-out design differs from the main one (wider probabilities, more
opportunities, impact sizes over three orders of magnitude) and is used only
to check the accuracy thresholds derived from the main design. The sparse
design (few risks, low probabilities, many opportunities) stresses the case
in which the aggregate has a large probability mass at zero."""
import sys
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from cfmodel import (aggregate, cf_reserve, normal_reserve, simulate,
                     lognormal_params, risk_cumulants, np2_reserve,
                     tgamma_reserve)

OUT = Path(__file__).resolve().parent / "results"
SIZES = [5, 10, 20, 30, 50, 100]
UNCERTAINTY = {"moderate": (2.5, 4.0), "high": (6.0, 10.0)}
DOMINANT = [False, True]
REPS = 40
ALPHAS = [0.80, 0.90, 0.95, 0.99]
N_SIMS = 200_000
MASTER_SEED = 777
HOLDOUT = "--holdout" in sys.argv
HO_SIZES = [10, 20, 50, 100]
HO_REPS = 60
HO_SEED = 31337
SPARSE = "--sparse" in sys.argv
SP_SIZES = [3, 5, 8, 12]
SP_REPS = 60
SP_SEED = 4711


def make_register(rng, n, unc, dominant):
    lo, hi = UNCERTAINTY[unc]
    n_opp = int(round(0.2 * n))
    s = np.array([1.0] * (n - n_opp) + [-1.0] * n_opp)
    p = rng.uniform(0.05, 0.60, n)
    median = np.exp(rng.uniform(np.log(5_000), np.log(100_000), n))
    ratio = rng.uniform(lo, hi, n)
    q10 = median / np.sqrt(ratio)
    q90 = median * np.sqrt(ratio)
    if dominant:
        # risk 0 (a threat): p in [0.5, 0.9], expected impact equal to the
        # summed expected impact of all other risks
        mu, sigma = lognormal_params(q10, q90)
        ed = np.exp(mu + sigma**2 / 2)
        p[0] = rng.uniform(0.5, 0.9)
        target = (p[1:] * ed[1:]).sum()
        scale = target / (p[0] * ed[0])
        q10[0] *= scale
        q90[0] *= scale
    return p, q10, q90, s


def make_holdout_register(rng, n):
    n_opp = int(round(0.4 * n))
    s = np.array([1.0] * (n - n_opp) + [-1.0] * n_opp)
    p = rng.uniform(0.05, 0.90, n)
    median = np.exp(rng.uniform(np.log(1_000), np.log(1_000_000), n))
    ratio = rng.uniform(2.5, 6.0, n)
    return p, median / np.sqrt(ratio), median * np.sqrt(ratio), s


def make_sparse_register(rng, n):
    n_opp = int(round(0.4 * n))
    s = np.array([1.0] * (n - n_opp) + [-1.0] * n_opp)
    p = rng.uniform(0.05, 0.30, n)
    median = np.exp(rng.uniform(np.log(5_000), np.log(100_000), n))
    ratio = rng.uniform(2.5, 4.0, n)
    return p, median / np.sqrt(ratio), median * np.sqrt(ratio), s


def run_one(args):
    fam_id, rep, n, unc, dominant = args
    if unc == "sparse":
        rng = np.random.default_rng([SP_SEED, fam_id, rep])
        p, q10, q90, s = make_sparse_register(rng, n)
    elif unc == "holdout":
        rng = np.random.default_rng([HO_SEED, fam_id, rep])
        p, q10, q90, s = make_holdout_register(rng, n)
    else:
        rng = np.random.default_rng([MASTER_SEED, fam_id, rep])
        p, q10, q90, s = make_register(rng, n, unc, dominant)
    mu, sigma = lognormal_params(q10, q90)
    mean, sd, g1, g2 = aggregate(p, mu, sigma, s)
    _, v, _, _ = risk_cumulants(p, mu, sigma, s)
    x = simulate(p, mu, sigma, s, N_SIMS, rng)
    x.sort()
    atom0 = float(np.prod(1 - p))              # P(no risk occurs) = P(X = 0) mass
    no_threat = float(np.prod(1 - p[s > 0]))   # lower bound of P(X <= 0)
    p_le0 = np.searchsorted(x, 0.0, side="right") / N_SIMS
    rows = []
    for a in ALPHAS:
        idx = int(np.ceil(a * N_SIMS)) - 1
        r_mc = x[idx] - mean
        half = 1.96 * np.sqrt(N_SIMS * a * (1 - a))
        lo = x[max(int(np.floor(N_SIMS * a - half)), 0)]
        hi = x[min(int(np.ceil(N_SIMS * a + half)), N_SIMS - 1)]
        r_cf = float(cf_reserve(a, p, mu, sigma, s))
        r_n = float(normal_reserve(a, p, mu, sigma, s))
        r_np2 = float(np2_reserve(a, p, mu, sigma, s))
        r_tg = float(tgamma_reserve(a, p, mu, sigma, s))
        rows.append(dict(
            r_np2=r_np2, r_tg=r_tg,
            err_np2=(r_np2 - r_mc) / r_mc, err_tg=(r_tg - r_mc) / r_mc,
            n=n, uncertainty=unc, dominant=dominant, rep=rep, alpha=a,
            g1=g1, g2=g2, max_var_share=float(v.max() / v.sum()),
            r_mc=r_mc, r_cf=r_cf, r_norm=r_n,
            err_cf=(r_cf - r_mc) / r_mc, err_norm=(r_n - r_mc) / r_mc,
            ci_half=(hi - lo) / 2 / r_mc,
            cov_cf=np.searchsorted(x, mean + r_cf, side="right") / N_SIMS,
            cov_tg=np.searchsorted(x, mean + r_tg, side="right") / N_SIMS,
            sd=float(sd), err_cf_sd=(r_cf - r_mc) / float(sd),
            err_tg_sd=(r_tg - r_mc) / float(sd), err_norm_sd=(r_n - r_mc) / float(sd),
            atom0=atom0, no_threat=no_threat, p_le0=p_le0,
        ))
    return rows


def main():
    jobs = []
    if SPARSE:
        for fam_id, n in enumerate(SP_SIZES):
            for rep in range(SP_REPS):
                jobs.append((fam_id, rep, n, "sparse", False))
    elif HOLDOUT:
        for fam_id, n in enumerate(HO_SIZES):
            for rep in range(HO_REPS):
                jobs.append((fam_id, rep, n, "holdout", False))
    else:
        for fam_id, (n, unc, dom) in enumerate(
                itertools.product(SIZES, UNCERTAINTY, DOMINANT)):
            for rep in range(REPS):
                jobs.append((fam_id, rep, n, unc, dom))
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 2)) as ex:
        for r in ex.map(run_one, jobs, chunksize=4):
            rows.extend(r)
    df = pd.DataFrame(rows)
    name = ("random_registers_sparse.csv" if SPARSE else
            "random_registers_holdout.csv" if HOLDOUT else "random_registers.csv")
    df.to_csv(OUT / name, index=False)
    print(len(df) // len(ALPHAS), "registers")


if __name__ == "__main__":
    main()
