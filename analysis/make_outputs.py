"""Builds every number, table body and figure quoted in the revised paper
from the persisted results in analysis/results/. Output: analysis/generated/
  numbers.tex   \\newcommand macros
  tab_*.tex     table bodies (rows only)
Sources: results/scenarios.csv, timing.csv, random_registers.csv,
case_plans.csv, case_summary.csv; sensitivity computed here from
data/risk_register_baseline.csv (closed form, deterministic)."""
from pathlib import Path

import numpy as np
import pandas as pd

from cfmodel import (cf_coefficients, cf_reserve, lognormal_params,
                     complex_step_grad)

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
GEN = HERE / "generated"
GEN.mkdir(exist_ok=True)
DATA = HERE.parent / "data"

macros = []


def mac(name, value):
    macros.append(f"\\newcommand{{\\{name}}}{{{value}}}")


def pct(x, d=1, sign=False):
    if round(100 * x, d) == 0:
        return f"{0:.{d}f}"
    s = f"{100*x:+.{d}f}" if sign else f"{100*x:.{d}f}"
    return s.replace("-", "$-$") if sign else s


def thou(x):
    s = f"{x:,.0f}"
    return "\\ensuremath{-}" + s[1:] if s.startswith("-") else s


# --------------------------------------------------------------- scenarios
sc = pd.read_csv(RES / "scenarios.csv")
order = ["baseline", "small", "large", "hetero", "balanced", "highunc"]
names = {"baseline": "Baseline", "small": "Small", "large": "Large",
         "hetero": "Heterogeneous", "balanced": "Balanced",
         "highunc": "High uncertainty"}
rows1, rows2 = [], []
for k in order:
    s = sc[(sc.key == k)]
    s90 = s[s.alpha == 0.90].iloc[0]
    rows1.append(
        f"{names[k]} & {int(s90.n)} & {int(s90.n_threats)}/{int(s90.n_opps)} & "
        f"{s90.g1:.2f} & {s90.g2:.2f} & {100*s90.max_var_share:.0f} & "
        f"{thou(s90["mean"])} & {thou(s90["mean"] + s90.r_mc)} & {thou(s90.r_mc)} \\\\")
(GEN / "tab_scenarios.tex").write_text("\n".join(rows1) + "\n")
for part, alist in [("a", [0.80, 0.90]), ("b", [0.95, 0.99])]:
    rows2 = []
    for k in order:
        s = sc[(sc.key == k)]
        cells = []
        for a in alist:
            r = s[np.isclose(s.alpha, a)].iloc[0]
            cells += [pct(r.err_cf_r, 1, True), pct(r.err_tg_r, 1, True),
                      pct(r.err_np2_r, 1, True), pct(r.err_n_r, 1, True)]
        rows2.append(f"{names[k]} & " + " & ".join(cells) + " \\\\")
    (GEN / f"tab_scenario_errors_{part}.tex").write_text("\n".join(rows2) + "\n")

def scen(k, a):
    return sc[(sc.key == k) & np.isclose(sc.alpha, a)].iloc[0]

for k, tag in [("baseline", "Base"), ("hetero", "Het"), ("highunc", "Hu"),
               ("small", "Small"), ("large", "Large"), ("balanced", "Bal")]:
    for a, at in [(0.80, "Eighty"), (0.90, "Ninety"), (0.95, "NinetyFive"), (0.99, "NinetyNine")]:
        r = scen(k, a)
        mac(f"err{tag}CF{at}", pct(r.err_cf_r, 1, True))
        mac(f"err{tag}N{at}", pct(r.err_n_r, 1, True))
        mac(f"err{tag}TG{at}", pct(r.err_tg_r, 1, True))
        mac(f"err{tag}NPtwo{at}", pct(r.err_np2_r, 1, True))
        mac(f"abserr{tag}CF{at}", pct(abs(r.err_cf_r), 1))
        mac(f"abserr{tag}N{at}", pct(abs(r.err_n_r), 1))
        mac(f"cov{tag}CF{at}", f"{100*r.cov_cf:.1f}")
    mac(f"gammaOne{tag}", f"{scen(k,0.9).g1:.2f}")
    mac(f"gammaTwo{tag}", f"{scen(k,0.9).g2:.2f}")
    mac(f"qerr{tag}CFNinety", pct(scen(k, 0.9).err_cf_q, 1, True))

typical = sc[sc.key.isin(["baseline", "small", "large", "balanced"])]
mac("maxAbsErrTypicalCF", pct(typical.err_cf_r.abs().max(), 1))
mac("maxAbsErrTypicalN", pct(typical.err_n_r.abs().max(), 1))
mac("maxCIhalf", pct(sc.ci_half_r.max(), 1))
mac("maxAbsErrHuTG", pct(sc[sc.key == "highunc"].err_tg_r.abs().max(), 1))
mac("nSimsRef", "1{,}000{,}000")

tm = pd.read_csv(RES / "timing.csv")
mac("timeCFmicro", f"{1e6*tm.t_cf_s.max():.0f}")
mac("timeMCmin", f"{tm.t_mc_s.min():.1f}")
mac("timeMCmax", f"{tm.t_mc_s.max():.1f}")
mac("timeMCBase", f"{tm[tm.key=='baseline'].t_mc_s.iloc[0]:.1f}")
mac("speedupBase", thou(tm[tm.key=='baseline'].t_mc_s.iloc[0] / tm[tm.key=='baseline'].t_cf_s.iloc[0]))

# --------------------------------------------------------- random registers
rr = pd.read_csv(RES / "random_registers.csv")
rr["a_cf"] = rr.err_cf.abs()
rr["a_n"] = rr.err_norm.abs()
rr["a_tg"] = rr.err_tg.abs()
rr["a_np2"] = rr.err_np2.abs()
n_reg = len(rr) // 4
mac("nRegisters", f"{n_reg:,}".replace(",", "{,}"))
mac("nFamilies", str(rr.groupby(["n", "uncertainty", "dominant"]).ngroups))
mac("repsPerFamily", str(rr.rep.nunique()))
mac("nSimsRandom", "200{,}000")
bins = [(-np.inf, 0.5, "$\\gamma_2 \\le 0.5$"), (0.5, 1, "$0.5 < \\gamma_2 \\le 1$"),
        (1, 2, "$1 < \\gamma_2 \\le 2$"), (2, 4, "$2 < \\gamma_2 \\le 4$"),
        (4, 8, "$4 < \\gamma_2 \\le 8$"), (8, np.inf, "$\\gamma_2 > 8$")]
for part, alist in [("a", [0.80, 0.90]), ("b", [0.95, 0.99])]:
    rows3 = []
    for lo, hi, lab in bins:
        b = rr[(rr.g2 > lo) & (rr.g2 <= hi)]
        cells = [str(len(b) // 4)]
        for a in alist:
            ba = b[np.isclose(b.alpha, a)]
            cells += [f"{100*ba.a_cf.median():.1f}", f"{100*ba.a_cf.quantile(.9):.1f}",
                      f"{100*ba.a_tg.quantile(.9):.1f}", f"{100*ba.a_n.quantile(.9):.1f}"]
        rows3.append(lab + " & " + " & ".join(cells) + " \\\\")
    (GEN / f"tab_random_{part}.tex").write_text("\n".join(rows3) + "\n")

low = rr[rr.g2 <= 2]
mac("nLowKurt", str(len(low) // 4))
mac("pNinetyLowKurtCFmax", pct(low.groupby("alpha").a_cf.quantile(.9).max(), 1))
mac("pNinetyLowKurtNNinetyNine", pct(low[np.isclose(low.alpha, .99)].a_n.quantile(.9), 1))
mac("pNinetyLowKurtCFNinetyNine", pct(low[np.isclose(low.alpha, .99)].a_cf.quantile(.9), 1))
mac("shareCFbetterLowKurtNinetyNine", f"{100*(low[np.isclose(low.alpha,.99)].a_cf < low[np.isclose(low.alpha,.99)].a_n).mean():.0f}")
mac("maxCIhalfLowKurt", pct(low.ci_half.max(), 1))
mac("maxCIhalfAll", pct(rr.ci_half.max(), 1))
mid = rr[(rr.g2 > 2) & (rr.g2 <= 4)]
for a, at in [(0.80, "Eighty"), (0.90, "Ninety"), (0.99, "NinetyNine")]:
    for nm, sub in [("Mid", mid), ("High", rr[rr.g2 > 4]), ("Low", low)]:
        sa = sub[np.isclose(sub.alpha, a)]
        mac(f"pNinety{nm}CF{at}", pct(sa.a_cf.quantile(.9), 1))
        mac(f"pNinety{nm}TG{at}", pct(sa.a_tg.quantile(.9), 1))
        mac(f"pNinety{nm}N{at}", pct(sa.a_n.quantile(.9), 1))
        mac(f"pNinety{nm}NPtwo{at}", pct(sa.a_np2.quantile(.9), 1))
hi4 = rr[rr.g2 > 4]
mac("pNinetyHighTGmax", pct(hi4.groupby("alpha").a_tg.quantile(.9).max(), 1))
mac("pNinetyHighTGmin", pct(hi4.groupby("alpha").a_tg.quantile(.9).min(), 1))
mac("pNinetyMidTGmax", pct(mid.groupby("alpha").a_tg.quantile(.9).max(), 1))
mac("pNinetyLowTGmax", pct(low.groupby("alpha").a_tg.quantile(.9).max(), 1))
lowd = low[low.dominant]
lown = low[~low.dominant]
mac("pNinetyLowDomCFmax", pct(lowd.groupby("alpha").a_cf.quantile(.9).max(), 1))
mac("pNinetyLowNoDomCFmax", pct(lown.groupby("alpha").a_cf.quantile(.9).max(), 1))
mac("medShareDom", f"{100*rr[rr.dominant].max_var_share.median():.0f}")
# hold-out design
ho = pd.read_csv(RES / "random_registers_holdout.csv")
for c in ["cf", "tg", "norm", "np2"]:
    ho["a_" + c] = ho["err_" + c].abs()
mac("nHoldout", str(len(ho) // 4))
hl = ho[ho.g2 <= 2]
mac("nHoldoutLow", str(len(hl) // 4))
mac("pNinetyHoldLowCFmax", pct(hl.groupby("alpha").a_cf.quantile(.9).max(), 1))
mac("pNinetyHoldLowNNinetyNine", pct(hl[np.isclose(hl.alpha, .99)].a_norm.quantile(.9), 1))
hm = ho[(ho.g2 > 2) & (ho.g2 <= 4)]
mac("nHoldoutMid", str(len(hm) // 4))
mac("pNinetyHoldMidCFmax", pct(hm.groupby("alpha").a_cf.quantile(.9).max(), 1))
mac("pNinetyHoldMidTGmax", pct(hm.groupby("alpha").a_tg.quantile(.9).max(), 1))
mac("nHoldoutHigh", str(len(ho[ho.g2 > 4]) // 4))
vlow = rr[rr.g2 <= 1]
mac("maxLowKurtOneCF", pct(vlow.a_cf.max(), 1))
high = rr[rr.g2 > 4]
mac("nHighKurt", str(len(high) // 4))
mac("shareNbetterHighKurtNinety", f"{100*(high[np.isclose(high.alpha,.9)].a_n < high[np.isclose(high.alpha,.9)].a_cf).mean():.0f}")
hu100 = rr[(rr.uncertainty == "high") & (rr.n == 100) & (~rr.dominant)]
mac("medGammaTwoHighUncHundred", f"{hu100.g2.median():.1f}")
hu = rr[rr.uncertainty == "high"]
mac("shareHighUncAboveTwo", f"{100*(hu.groupby(['n','dominant','rep']).g2.first() > 2).mean():.0f}")
mod = rr[(rr.uncertainty == "moderate")]
mac("shareModerateBelowTwo", f"{100*(mod.groupby(['n','dominant','rep']).g2.first() <= 2).mean():.0f}")
mac("maxCIhalfRandom", pct(rr.ci_half.max(), 1))

# monotonicity of the CF quantile map, globally and on z in [0, z_0.995]
from statistics import NormalDist as _ND
def _glob(g1, g2):
    A = g2 / 8 - g1**2 / 6; B = g1 / 3; C = 1 - g2 / 8 + 5 * g1**2 / 36
    return (A > 0) & (B**2 < 4 * A * C)
_zs = np.linspace(0, _ND().inv_cdf(0.995), 400)
def _loc(g1, g2):
    return bool(np.all(1 + _zs / 3 * g1 + (3 * _zs**2 - 3) / 24 * g2 - (6 * _zs**2 - 5) / 36 * g1**2 > 0))
r1 = rr[np.isclose(rr.alpha, 0.90)].copy()
r1["glob"] = _glob(r1.g1, r1.g2)
r1["loc"] = [_loc(a, b) for a, b in zip(r1.g1, r1.g2)]
mac("shareGlobalNonMonoLowKurt", f"{100*(~r1[r1.g2 <= 2].glob).mean():.0f}")
mac("nLocalNonMonoUpToEight", str(int((~r1[r1.g2 <= 8]["loc"]).sum())))
mac("nLocalNonMonoUpToEightWord", {0: "no register", 1: "only one register"}.get(int((~r1[r1.g2 <= 8]["loc"]).sum()), str(int((~r1[r1.g2 <= 8]["loc"]).sum())) + " registers"))
mac("shareLocalNonMonoAboveEight", f"{100*(~r1[r1.g2 > 8]['loc']).mean():.0f}")
mac("nNegKurt", str(int((r1.g2 < 0).sum())))

# ------------------------------------------------------ CF coefficients
rows5 = []
for a in [0.75, 0.80, 0.85, 0.90, 0.95, 0.99]:
    z, a1, a2, a11 = cf_coefficients(a)
    f = lambda v: f"{v:+.4f}".replace("-", "$-$")
    rows5.append(f"{a:.2f} & {z:.4f} & {f(a1)} & {f(a2)} & {f(a11)} \\\\")
(GEN / "tab_cfcoef.tex").write_text("\n".join(rows5) + "\n")
z, a1, a2, a11 = cf_coefficients(0.90)
mac("zNinety", f"{z:.5f}")
mac("cfNinetyOne", f"{a1:.5f}")
mac("cfNinetyTwo", f"{abs(a2):.5f}")
mac("cfNinetyOneOne", f"{a11:.5f}")

# ------------------------------------------- sensitivity to p_i (baseline)
df = pd.read_csv(DATA / "risk_register_baseline.csv")
p = df.Probability.to_numpy(float)
mu, sg = lognormal_params(df.P10, df.P90)
s = np.where(df.Type.str.lower() == "threat", 1.0, -1.0)
# CR = q_alpha = E[X] + margin; dE[X]/dp_i = S_i E[D_i] (exact)
ed = np.exp(mu + sg**2 / 2)
gm = complex_step_grad(lambda pp: cf_reserve(0.90, pp, mu, sg, s), p)   # margin
g = gm + s * ed                                                        # reserve
mean0 = float((s * p * ed).sum())
marg = float(cf_reserve(0.90, p, mu, sg, s))
cr = mean0 + marg
el = g * p / cr
top = np.argsort(-np.abs(g))[:3]
mac("crBase", thou(cr))
mac("marginBase", thou(marg))
mac("meanBase", thou(mean0))
for rank, i in enumerate(top, 1):
    w = ["One", "Two", "Three"][rank - 1]
    mac(f"sensRisk{w}", df.Name[i])
    mac(f"sensRiskId{w}", df.ID[i])
    mac(f"sensDeriv{w}", thou(g[i] / 100))          # reserve change per +0.01 in p_i
    mac(f"sensElast{w}", f"{el[i]:.3f}")
mac("sensSumElastPos", f"{el[s > 0].sum():.2f}")
e1 = 0.01 * (np.arange(len(p)) == top[0])
mac("sensDerivOneFinite", thou(float((s * (p + e1) * ed).sum() + cf_reserve(0.90, p + e1, mu, sg, s)) - cr))

# ---------------------------------------------------------- additional checks
ck = pd.read_csv(RES / "checks_sens.csv").set_index("risk")
idx = {r: i for i, r in enumerate(df.ID)}
ck["exact_mean"] = [s[idx[r]] * ed[idx[r]] for r in ck.index]
mac("sensMCRisk", df.Name[idx[ck.index[0]]])
mac("sensMCDerivMarginCF", thou(ck.dCR_dp_cf.iloc[0] / 100))
mac("sensMCDerivMarginMC", thou(ck.dCR_dp_mc.iloc[0] / 100))
mac("sensMaxRelDiff", pct((ck.dCR_dp_cf / ck.dCR_dp_mc - 1).abs().max(), 0))
mac("sensMaxRelDiffReserve", pct(((ck.dCR_dp_cf + ck.exact_mean) / (ck.dCR_dp_mc + ck.exact_mean) - 1).abs().max(), 1))
mac("topIsCheck", "yes" if df.ID[top[0]] == ck.index[0] else "no")
lg = pd.read_csv(DATA / "risk_register_large.csv")
mac("largeRatioMin", f"{(lg.P90/lg.P10).min():.1f}")
mac("largeRatioMax", f"{(lg.P90/lg.P10).max():.1f}")


# ---------------------------------------------------------- screen (Alg. 1)
ATOM_MAX = 0.05
def screen(d):
    return d[(d.g2 <= 2) & (d.max_var_share <= 0.5) & (d.atom0 <= ATOM_MAX)]

rows5 = []
for tag, f, lab in [("Main", "random_registers.csv", "Main design"),
                    ("Hold", "random_registers_holdout.csv", "Hold-out design")]:
    d = pd.read_csv(RES / f)
    sc = screen(d)
    mac(f"nPass{tag}", str(len(sc) // 4))
    mac(f"nAll{tag}", str(len(d) // 4))
    first = True
    for a in [0.80, 0.90, 0.95, 0.99]:
        sa = sc[np.isclose(sc.alpha, a)]
        e = sa.err_cf
        lead = f"{lab} ({len(sa)})" if first else ""
        first = False
        rows5.append(f"{lead} & P{int(round(100*a))} & {100*e.abs().quantile(.9):.1f} & {100*e.abs().max():.1f} & "
                     f"{100*(e.abs() > .05).mean():.0f} & {100*(e.abs() > .10).mean():.0f} & {100*(e > 0).mean():.0f} & "
                     f"{100*sa.cov_cf.min():.1f} & {100*sa.err_tg.abs().quantile(.9):.1f} & {100*sa.err_norm.abs().quantile(.9):.1f} \\\\")
        at = {0.80: "Eighty", 0.90: "Ninety", 0.95: "NinetyFive", 0.99: "NinetyNine"}[a]
        mac(f"scr{tag}CovMin{at}", f"{100*sa.cov_cf.min():.1f}")
        mac(f"scr{tag}Over{at}", f"{100*(e > 0).mean():.0f}")
    mac(f"scr{tag}PNinetyMax", pct(sc.groupby("alpha").err_cf.apply(lambda x: x.abs().quantile(.9)).max(), 1))
    mac(f"scr{tag}AbsMax", pct(sc.err_cf.abs().max(), 1))
    mac(f"scr{tag}GtTenMax", f"{100*sc.groupby('alpha').err_cf.apply(lambda x: (x.abs() > .10).mean()).max():.0f}")
    if tag == "Main":
        rows5.append("\\midrule")
(GEN / "tab_screen.tex").write_text("\n".join(rows5) + "\n")
_all = pd.concat([screen(pd.read_csv(RES / "random_registers.csv")),
                  screen(pd.read_csv(RES / "random_registers_holdout.csv"))])
mac("scrAllAbsMax", pct(_all.err_cf.abs().max(), 1))
mac("scrAllCovMinEighty", f"{100*_all[np.isclose(_all.alpha,.8)].cov_cf.min():.1f}")
mac("scrAllCovMinNinety", f"{100*_all[np.isclose(_all.alpha,.9)].cov_cf.min():.1f}")

sp = pd.read_csv(RES / "random_registers_sparse.csv")
mac("nSparse", str(len(sp) // 4))
mac("nSparseAtomFlag", str((sp.atom0 > ATOM_MAX).sum() // 4))
spg = sp[(sp.g2 <= 2) & (sp.max_var_share <= 0.5)]
mac("nSparsePassNoAtom", str(len(spg) // 4))
mac("nSparsePassNoAtomFlagged", str((spg.atom0 > ATOM_MAX).sum() // 4))
mac("pNinetySparseNoAtomMax", pct(spg.groupby("alpha").err_cf.apply(lambda x: x.abs().quantile(.9)).max(), 1))
mac("shareSparseQuantileAtZero", f"{100*(sp[np.isclose(sp.alpha,.8)].p_le0 >= .8).mean():.0f}")
rm = pd.read_csv(RES / "random_registers.csv")
mac("nMainAtomFlag", str((rm.atom0 > ATOM_MAX).sum() // 4))
mac("atomMaxRef", f"{np.ceil(1000 * max(np.prod(1 - pd.read_csv(DATA / f).Probability.to_numpy()) for f in ['risk_register_baseline.csv','risk_register_small.csv','risk_register_large.csv','risk_register_heterogeneous.csv','risk_register_balanced.csv','risk_register_high_uncertainty.csv'])) / 1000:.3f}")

# ---------------------------------------------------------- gradient timing
gt = pd.read_csv(RES / "checks_gradtime.csv").iloc[0]
mac("gradParams", str(int(gt.n_params)))
mac("gradTimeMs", f"{1000*gt.t_grad_s:.1f}")

# ---------------------------------------------------------- risk-response case (Section 7)
cp = pd.read_csv(RES / "case_plans.csv").fillna({"actions": ""})
cs = pd.read_csv(RES / "case_summary.csv")
mlab = {"CF": "Cornish--Fisher", "Normal": "Normal approx.", "SAA-10k": "SAA, $N=10^4$",
        "SAA-100k": "SAA, $N=10^5$", "No response": "No response"}
lvl = {0.90: "Ninety", 0.95: "NinetyFive", 0.99: "NinetyNine"}
rows7 = []
for a in [0.90, 0.95, 0.99]:
    q = cp[(cp["map"] == "main") & np.isclose(cp.alpha, a)].set_index("method")
    first = True
    for meth in ["No response", "CF", "Normal", "SAA-10k", "SAA-100k"]:
        r = q.loc[meth]
        lead = f"P{int(round(100*a))}" if first else ""
        first = False
        acts = ", ".join(x[1:] for x in r.actions.split()) if r.actions else "---"
        gap = "---" if meth == "No response" else ("0" if r.gap == 0 else thou(r.gap))
        ci = "" if meth == "No response" or r.gap == 0 else f"[{thou(r.gap_lo)}; {thou(r.gap_hi)}]"
        gap = f"{gap} & {ci}"
        rows7.append(f"{lead} & {mlab[meth]} & {acts} & {thou(r.cost)} & {thou(r.J_sim)} & {gap} & {int(r['rank'])} \\\\")
    if a != 0.99:
        rows7.append("\\midrule")
(GEN / "tab_case.tex").write_text("\n".join(rows7) + "\n")
q = cp[cp["map"] == "main"]
qa = cp[cp["map"] == "alt"]
mac("caseBudget", thou(225000))
mac("caseNsets", thou(int(cs.n_sets.iloc[0])))
best = q[(q.method == "CF") & np.isclose(q.alpha, .9)].iloc[0]
mac("caseBestActions", best.actions.replace(" ", ", "))
mac("caseBestCost", thou(best.cost))
mac("caseBestGtwo", f"{best.g2:.2f}".replace("-", "\\ensuremath{-}"))
mac("caseBestShare", f"{best.share:.2f}")
for a, at in lvl.items():
    qq = q[np.isclose(q.alpha, a)].set_index("method")
    mac(f"caseNone{at}", thou(qq.loc["No response"].J_sim))
    mac(f"caseBest{at}", thou(qq.loc["CF"].J_sim))
nm = q[(q.method == "Normal") & np.isclose(q.alpha, .9)].iloc[0]
mac("caseNormalActions", nm.actions.replace(" ", ", "))
mac("caseNormalGap", thou(nm.gap))
mac("caseNormalGapLo", thou(nm.gap_lo))
mac("caseNormalGapHi", thou(nm.gap_hi))
mac("caseNormalGapPct", pct(nm.gap / best.J_sim, 1))
mac("caseNormalRank", str(int(nm["rank"])))
# skewness and mean of the CF and normal P90 plans (closed form, deterministic)
import opt_case as _oc
from cfmodel import aggregate
_rk, _opts = _oc.options(_oc.MAPS["main"])
def _plan_stats(acts):
    c = [next((j for j, x in enumerate(o) if x[0] in acts), 0) for o in _opts]
    P, M, S, C = _oc.params(_opts, np.array([c]))
    return aggregate(P[0], M[0], S[0], np.ones(len(_opts)))
for tag, row in [("CF", best), ("Normal", nm)]:
    mean_, sd_, g1_, g2_ = _plan_stats(row.actions.split())
    mac(f"casePlanMean{tag}", thou(mean_))
    mac(f"casePlanSd{tag}", thou(sd_))
    mac(f"casePlanGone{tag}", f"{float(g1_):.2f}")
sa = q[(q.method == "SAA-10k") & np.isclose(q.alpha, .99)].iloc[0]
mac("caseSAAtenGap", thou(sa.gap))
mac("caseSAAtenRank", str(int(sa["rank"])))
mac("caseCFallBest", "yes" if (cp[cp.method == "CF"]["rank"] == 1).all() else "no")
mac("caseNormalMissMain", str(int((q[q.method == "Normal"]["rank"] > 1).sum())))
mac("caseNormalMissAlt", str(int((qa[qa.method == "Normal"]["rank"] > 1).sum())))
mac("caseSAAhundredAllBest", "yes" if (cp[cp.method == "SAA-100k"]["rank"] == 1).all() else "no")
sm = cs[cs["map"] == "main"]
mac("caseErrCFPNinetyMax", pct(sm.err_cf_p90.max(), 1))
mac("caseErrCFMax", pct(cs.err_cf_max.max(), 1))
mac("caseErrNPNinetyMin", pct(sm.err_n_p90.min(), 1))
mac("caseErrNPNinetyMax", pct(sm.err_n_p90.max(), 1))
mac("caseGtwoMax", f"{cs.g2_max.max():.2f}")
mac("caseShareMax", f"{sm.share_max.max():.2f}")
mac("caseTimeCF", f"{3 * sm.t_cf_all.iloc[0]:.2f}")  # opt_case stores the time per level; all three levels
mac("caseTimeSAAten", f"{sm.t_saa10k.iloc[0]:.1f}")
mac("caseTimeSAAhundred", f"{sm.t_saa100k.iloc[0]:.1f}")

# share of the margin in the whole P90 reserve, reference registers
_sc = pd.read_csv(RES / "scenarios.csv")
_s9 = _sc[np.isclose(_sc.alpha, 0.90)]
_fac = _s9.r_mc / (_s9["mean"] + _s9.r_mc)
mac("marginShareMin", f"{_fac.min():.2f}")
mac("marginShareMax", f"{_fac.max():.2f}")
(GEN / "numbers.tex").write_text(
    "% Generated by analysis/make_outputs.py -- do not edit by hand\n"
    "% Sources: analysis/results/{scenarios,timing,random_registers*,checks_*,case_*}.csv\n"
    + "\n".join(macros) + "\n")
print(len(macros), "macros")
