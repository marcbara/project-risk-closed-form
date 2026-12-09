"""Risk-response selection on a published case (Section 7).

Case: Shoar and Nazari (2019), Scientia Iranica E 26(3), 1763-1777,
Tables 1-3: a 5.6 M$ office building, 10 critical risks, response actions
with cost, and the probability interval and cost-impact category of each
risk before and after each action; response budget 225,000 $.
Data transcribed in repo/data/case_shoar_nazari_2019_{risks,actions}.csv.

Mapping to the Bernoulli--log-normal register (stated in the paper):
  probability interval k (of 10)    -> p = (k - 0.5) / 10
  cost-impact category              -> P10 and P90 as fractions of 5.6 M$
      L (<5%) 1-5%, M 5-10%, H 10-15%, VH (>15%) 15-25%
  A19 has no published cost and is not used.
At most one action per risk (as in the source), total cost <= budget.

Decision: choose the action set a minimising J(a) = cost(a) + q_alpha(X(a)),
the response cost plus the contingency reserve of the mitigated register.
All feasible sets are enumerated, so every method returns its exact optimum:
  CF       q_alpha from the Cornish-Fisher closed form
  Normal   q_alpha from the normal approximation
  SAA-N    q_alpha as the empirical quantile of N common draws (two N)
Every chosen set is evaluated on an independent sample of 10^6 draws,
which also gives the best set by simulation (the reference); differences
use common random numbers and 100 batches of 10^4 draws.
A second mapping (L 0.5-5%, VH 15-30%) checks the sensitivity to the
mapping. Writes results/case_*.csv.
"""
import itertools
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from cfmodel import aggregate, z_cf, lognormal_params

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "analysis" / "results"
BASE = 5.6e6
BUDGET = 225_000
ALPHAS = (0.90, 0.95, 0.99)
MAPS = {
    "main": {"L": (0.01, 0.05), "M": (0.05, 0.10), "H": (0.10, 0.15), "VH": (0.15, 0.25)},
    "alt": {"L": (0.005, 0.05), "M": (0.05, 0.10), "H": (0.10, 0.15), "VH": (0.15, 0.30)},
}
N_EVAL, N_BATCH = 1_000_000, 100
SAA_N = (10_000, 100_000)


def options(cmap):
    """Per risk: list of (action id, cost, p, mu, sigma); 'none' first."""
    rk = pd.read_csv(DATA / "case_shoar_nazari_2019_risks.csv")
    ac = pd.read_csv(DATA / "case_shoar_nazari_2019_actions.csv")
    ac = ac[ac.Cost.notna()]
    opts = []
    for _, r in rk.iterrows():
        rows = [("none", 0.0, r.ProbInterval, r.CostImpact)]
        rows += [(a.ID, float(a.Cost), a.ProbInterval, a.CostImpact)
                 for _, a in ac[ac.Risk == r.ID].iterrows()]
        o = []
        for aid, c, k, cat in rows:
            lo, hi = cmap[cat]
            mu, sg = lognormal_params(lo * BASE, hi * BASE)
            o.append((aid, c, (k - 0.5) / 10, float(mu), float(sg)))
        opts.append(o)
    return rk, opts


def feasible_sets(opts):
    sets = [c for c in itertools.product(*[range(len(o)) for o in opts])
            if sum(opts[i][j][1] for i, j in enumerate(c)) <= BUDGET]
    return np.array(sets, dtype=np.int16)


def params(opts, sets):
    """Arrays (n_sets, n_risks) of p, mu, sigma and the cost of each set."""
    P = np.array([[opts[i][j][2] for i, j in enumerate(c)] for c in sets])
    M = np.array([[opts[i][j][3] for i, j in enumerate(c)] for c in sets])
    S = np.array([[opts[i][j][4] for i, j in enumerate(c)] for c in sets])
    C = np.array([sum(opts[i][j][1] for i, j in enumerate(c)) for c in sets])
    return P, M, S, C


def closed_forms(P, M, S, alpha):
    one = np.ones(P.shape[1])
    cf, nm, g2, share, pi0 = [], [], [], [], []
    zn = NormalDist().inv_cdf(alpha)
    for p, mu, sg in zip(P, M, S):
        mean, sd, a1, a2 = aggregate(p, mu, sg, one)
        cf.append(mean + sd * z_cf(alpha, a1, a2))
        nm.append(mean + sd * zn)
        # screen statistics (Algorithm 1)
        ed2 = np.exp(2 * mu + 2 * sg**2)
        ed = np.exp(mu + sg**2 / 2)
        v = p * ed2 - (p * ed) ** 2
        g2.append(float(a2))
        share.append(float(v.max() / v.sum()))
        pi0.append(float(np.prod(1 - p)))
    return np.array(cf), np.array(nm), np.array(g2), np.array(share), np.array(pi0)


def option_columns(opts, n, seed):
    """Common random numbers: one uniform and one normal per risk and draw;
    each option of risk i reuses them, so sets differ only through options."""
    rng = np.random.default_rng(seed)
    cols = []
    for o in opts:
        u = rng.random(n)
        z = rng.standard_normal(n)
        cols.append(np.stack([(u < p) * np.exp(mu + sg * z) for _, _, p, mu, sg in o]).astype(np.float64))
    return cols


def sample_quantiles(cols, sets, alphas, n_batch=None):
    """Empirical quantiles of X for every set (and per batch, if asked)."""
    n = cols[0].shape[1]
    ks = [int(np.ceil(a * n)) - 1 for a in alphas]
    out = np.empty((len(sets), len(alphas)))
    bq = None if n_batch is None else np.empty((len(sets), len(alphas), n_batch))
    # partial sums over blocks of risks to save additions
    blocks = [list(range(0, 3)), list(range(3, 6)), list(range(6, len(cols)))]
    cache = [dict() for _ in blocks]
    for s_i, c in enumerate(sets):
        x = None
        for b, idx in enumerate(blocks):
            key = tuple(int(c[i]) for i in idx)
            if key not in cache[b]:
                cache[b][key] = sum(cols[i][c[i]] for i in idx)
            x = cache[b][key] if x is None else x + cache[b][key]
        out[s_i] = np.partition(x, ks)[ks]
        if n_batch is not None:
            xb = x.reshape(n_batch, -1)
            m = xb.shape[1]
            kb = [int(np.ceil(a * m)) - 1 for a in alphas]
            bq[s_i] = np.partition(xb, kb, axis=1)[:, kb].T
    return out, bq


def run(mapname):
    rk, opts = options(MAPS[mapname])
    sets = feasible_sets(opts)
    P, M, S, C = params(opts, sets)
    rows, plans = [], []
    t0 = time.perf_counter()
    res = {a: closed_forms(P, M, S, a) for a in ALPHAS}
    t_cf = (time.perf_counter() - t0) / len(ALPHAS)
    ev, evb = sample_quantiles(option_columns(opts, N_EVAL, 777), sets, ALPHAS, N_BATCH)
    saa = {}
    for n in SAA_N:
        t0 = time.perf_counter()
        saa[n] = sample_quantiles(option_columns(opts, n, 31 + n), sets, ALPHAS)[0]
        saa[(n, "t")] = time.perf_counter() - t0
    for ai, a in enumerate(ALPHAS):
        cf, nm, g2, share, pi0 = res[a]
        J_sim = C + ev[:, ai]
        Jb = C[:, None] + evb[:, ai, :]
        best = int(np.argmin(J_sim))
        cand = {"CF": int(np.argmin(C + cf)), "Normal": int(np.argmin(C + nm)),
                "Simulation (reference)": best}
        for n in SAA_N:
            cand[f"SAA-{n // 1000}k"] = int(np.argmin(C + saa[n][:, ai]))
        none = int(np.where((sets == 0).all(axis=1))[0][0])
        for meth, k in cand.items():
            d = Jb[k] - Jb[best]
            se = d.std(ddof=1) / np.sqrt(N_BATCH)
            acts = [opts[i][j][0] for i, j in enumerate(sets[k]) if j > 0]
            rows.append(dict(map=mapname, alpha=a, method=meth, actions=" ".join(acts),
                             cost=C[k], J_cf=C[k] + cf[k], J_normal=C[k] + nm[k], J_sim=J_sim[k],
                             reserve_sim=ev[k, ai], gap=J_sim[k] - J_sim[best],
                             gap_lo=d.mean() - 1.96 * se, gap_hi=d.mean() + 1.96 * se,
                             rank=int((J_sim < J_sim[k]).sum()) + 1,
                             err_res_cf=(cf[k] - ev[k, ai]),
                             g2=g2[k], share=share[k], pi0=pi0[k]))
        rows.append(dict(map=mapname, alpha=a, method="No response", actions="", cost=0.0,
                         J_cf=cf[none], J_normal=nm[none], J_sim=J_sim[none], reserve_sim=ev[none, ai],
                         gap=J_sim[none] - J_sim[best], rank=int((J_sim < J_sim[none]).sum()) + 1,
                         err_res_cf=cf[none] - ev[none, ai], g2=g2[none], share=share[none], pi0=pi0[none]))
        # accuracy of the closed form over all feasible sets
        mean = np.array([aggregate(p, mu, sg, np.ones(P.shape[1]))[0] for p, mu, sg in zip(P, M, S)])
        marg = ev[:, ai] - mean
        plans.append(dict(map=mapname, alpha=a, n_sets=len(sets),
                          err_cf_p90=np.quantile(np.abs(cf - ev[:, ai]) / marg, .9),
                          err_cf_max=np.max(np.abs(cf - ev[:, ai]) / marg),
                          err_n_p90=np.quantile(np.abs(nm - ev[:, ai]) / marg, .9),
                          g2_max=g2.max(), share_max=share.max(), pi0_max=pi0.max(),
                          t_cf_all=t_cf, t_saa10k=saa[(10_000, "t")], t_saa100k=saa[(100_000, "t")]))
    return pd.DataFrame(rows), pd.DataFrame(plans)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    out = [run(m) for m in MAPS]
    r = pd.concat([o[0] for o in out])
    s = pd.concat([o[1] for o in out])
    r.to_csv(OUT / "case_plans.csv", index=False)
    s.to_csv(OUT / "case_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(r[["map", "alpha", "method", "actions", "cost", "J_sim", "gap", "gap_lo", "gap_hi", "rank"]])
    print(s)
