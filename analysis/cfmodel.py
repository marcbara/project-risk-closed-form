"""Closed-form moments, Cornish-Fisher reserve and Monte Carlo reference
for the Bernoulli--log-normal risk register.

Self-contained revision of repo/src/risk_analysis.py (same formulas; the
published code already aggregated fourth cumulants correctly).
Works with complex inputs so that complex-step derivatives are exact.
"""
from __future__ import annotations

import numpy as np
from statistics import NormalDist

Z90 = NormalDist().inv_cdf(0.90)


def lognormal_params(q10, q90):
    q10 = np.asarray(q10, dtype=float)
    q90 = np.asarray(q90, dtype=float)
    if np.any(q10 <= 0) or np.any(q90 <= q10):
        raise ValueError("need 0 < q10 < q90 for every risk")
    mu = 0.5 * (np.log(q10) + np.log(q90))
    sigma = (np.log(q90) - np.log(q10)) / (2 * Z90)
    return mu, sigma


def risk_cumulants(p, mu, sigma, s):
    """First four cumulants of X_i = B_i D_i S_i (vectorised over risks)."""
    M1 = np.exp(mu + sigma**2 / 2)
    M2 = np.exp(2 * mu + 2 * sigma**2)
    M3 = np.exp(3 * mu + 4.5 * sigma**2)
    M4 = np.exp(4 * mu + 8 * sigma**2)
    m = s * p * M1
    e2 = p * M2
    e3 = s * p * M3
    e4 = p * M4
    v = e2 - m**2
    nu3 = e3 - 3 * m * e2 + 2 * m**3
    nu4 = e4 - 4 * m * e3 + 6 * m**2 * e2 - 3 * m**4
    k4 = nu4 - 3 * v**2
    return m, v, nu3, k4


def aggregate(p, mu, sigma, s):
    m, v, k3, k4 = risk_cumulants(p, mu, sigma, s)
    mean = m.sum()
    var = v.sum()
    sd = np.sqrt(var)
    g1 = k3.sum() / sd**3
    g2 = k4.sum() / var**2
    return mean, sd, g1, g2


def cf_coefficients(alpha):
    z = NormalDist().inv_cdf(alpha)
    return z, (z**2 - 1) / 6, (z**3 - 3 * z) / 24, -(2 * z**3 - 5 * z) / 36


def z_cf(alpha, g1, g2):
    z, a1, a2, a11 = cf_coefficients(alpha)
    return z + a1 * g1 + a2 * g2 + a11 * g1**2


def cf_reserve(alpha, p, mu, sigma, s):
    """Cornish-Fisher margin M_alpha = q_alpha - E[X] (the approximated part).
    The contingency reserve is CR_alpha = q_alpha = E[X] + M_alpha."""
    mean, sd, g1, g2 = aggregate(p, mu, sigma, s)
    return sd * z_cf(alpha, g1, g2)


def normal_reserve(alpha, p, mu, sigma, s):
    mean, sd, g1, g2 = aggregate(p, mu, sigma, s)
    return sd * NormalDist().inv_cdf(alpha)


def np2_reserve(alpha, p, mu, sigma, s):
    """Three-cumulant (Normal Power / skewness-only Cornish-Fisher) reserve."""
    mean, sd, g1, g2 = aggregate(p, mu, sigma, s)
    z, a1, _, _ = cf_coefficients(alpha)
    return sd * (z + a1 * g1)


def tgamma_reserve(alpha, p, mu, sigma, s):
    """Translated-gamma reserve matching mean, variance and skewness.
    For negative skewness the gamma is fitted to -X; near zero, normal."""
    from scipy.stats import gamma
    mean, sd, g1, g2 = aggregate(p, mu, sigma, s)
    g1 = float(g1)
    if abs(g1) < 1e-6:
        return float(sd) * NormalDist().inv_cdf(alpha)
    k = 4.0 / g1**2
    theta = float(sd) * abs(g1) / 2.0
    if g1 > 0:
        return theta * gamma.ppf(alpha, k) - k * theta
    return k * theta - theta * gamma.ppf(1 - alpha, k)


def simulate(p, mu, sigma, s, n_sims, rng, chunk=200_000):
    """Monte Carlo draws of the aggregate impact X."""
    n_risks = len(p)
    out = np.empty(n_sims)
    done = 0
    while done < n_sims:
        k = min(chunk, n_sims - done)
        b = rng.random((k, n_risks)) < p
        d = np.exp(mu + sigma * rng.standard_normal((k, n_risks)))
        out[done:done + k] = (b * d * s).sum(axis=1)
        done += k
    return out


def quantile_ci(sorted_x, alpha, level=0.95):
    """Distribution-free (order-statistic) confidence interval for q_alpha."""
    n = len(sorted_x)
    zc = NormalDist().inv_cdf(0.5 + level / 2)
    half = zc * np.sqrt(n * alpha * (1 - alpha))
    lo = int(np.floor(n * alpha - half))
    hi = int(np.ceil(n * alpha + half))
    return sorted_x[max(lo, 0)], sorted_x[min(hi, n - 1)]


def complex_step_grad(f, x, h=1e-30):
    """Exact (to machine precision) gradient of a real-analytic f."""
    x = np.asarray(x, dtype=float)
    g = np.empty_like(x)
    for j in range(len(x)):
        xc = x.astype(complex)
        xc[j] += 1j * h
        g[j] = f(xc).imag / h
    return g
