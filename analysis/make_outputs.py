"""Builds every number, table body and figure quoted in the revised paper
from the persisted results in analysis/results/. Output: analysis/generated/
  numbers.tex   \\newcommand macros
  tab_*.tex     table bodies (rows only)
Sources: results/scenarios.csv, timing.csv, random_registers.csv,
optimization.csv, optimization_alloc.csv; sensitivity computed here from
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
    return f"{x:,.0f}"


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
        f"{thou(s90["mean"])} & {thou(s90.r_mc)} \\\\")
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
mac("shareLocalNonMonoAboveEight", f"{100*(~r1[r1.g2 > 8]['loc']).mean():.0f}")
mac("nNegKurt", str(int((r1.g2 < 0).sum())))

# ----------------------------------------------------------- optimisation
op = pd.read_csv(RES / "optimization.csv")
al = pd.read_csv(RES / "optimization_alloc.csv")
mnames = {"none": "No mitigation", "CF": "Cornish--Fisher",
          "Normal": "Normal approx.",
          "SAA-20k": "SAA, $N=20{,}000$",
          "SAA-100k": "SAA, $N=100{,}000$"}
rows4 = []
for reg, rlab in [("baseline", "Baseline"), ("highunc", "High uncertainty")]:
    rows4.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{rlab} register}}}} \\\\")
    pc = al[al.register == reg].pivot(index="risk", columns="method", values="x")
    for m in ["none", "CF", "Normal", "SAA-20k", "SAA-100k"]:
        r = op[(op.register == reg) & (op.method == m)].iloc[0]
        dist = "---" if m in ("none", "CF") else f"{100*(pc[m]-pc['CF']).abs().sum()/r.budget:.0f}"
        rt = "---" if m == "none" else f"{r.runtime_s:.2f}"
        ev = "---" if m == "none" else str(int(r.evaluations))
        rows4.append(f"\\quad {mnames[m]} & {thou(r.J_cf)} & {thou(r.J_mc)} & "
                     f"$\\pm${thou((r.J_mc_hi-r.J_mc_lo)/2)} & {dist} & {rt} & {ev} \\\\")
    rows4.append("\\midrule")
rows4 = rows4[:-1]
(GEN / "tab_opt.tex").write_text("\n".join(rows4) + "\n")

def o(reg, m):
    return op[(op.register == reg) & (op.method == m)].iloc[0]

mac("optBudget", thou(o("baseline", "CF").budget))
for reg, tag in [("baseline", "Base"), ("highunc", "Hu")]:
    mac(f"optNone{tag}", thou(o(reg, "none").J_mc))
    mac(f"optCF{tag}", thou(o(reg, "CF").J_mc))
    mac(f"optCFcf{tag}", thou(o(reg, "CF").J_cf))
    mac(f"optSAA{tag}", thou(o(reg, "SAA-100k").J_mc))
    mac(f"optGainSAA{tag}", thou(o(reg, "SAA-100k").J_mc - o(reg, "CF").J_mc))
    mac(f"optTimeCF{tag}", f"{o(reg,'CF').runtime_s:.2f}")
    mac(f"optTimeSAA{tag}", f"{o(reg,'SAA-100k').runtime_s:.1f}")
    mac(f"optReduction{tag}", thou(o(reg, "none").J_mc - o(reg, "CF").J_mc))
    mac(f"optObjErr{tag}", pct((o(reg, "CF").J_cf - o(reg, "CF").J_mc) / o(reg, "CF").J_mc, 1, True))
    pc = al[al.register == reg].pivot(index="risk", columns="method", values="x")
    mac(f"optDistN{tag}", f"{100*(pc['Normal']-pc['CF']).abs().sum()/40000:.0f}")
    mac(f"optDistSAA{tag}", f"{100*(pc['SAA-100k']-pc['CF']).abs().sum()/40000:.0f}")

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
g = complex_step_grad(lambda pp: cf_reserve(0.90, pp, mu, sg, s), p)
cr = float(cf_reserve(0.90, p, mu, sg, s))
el = g * p / cr
top = np.argsort(-np.abs(el))[:3]
mac("crBase", thou(cr))
for rank, i in enumerate(top, 1):
    w = ["One", "Two", "Three"][rank - 1]
    mac(f"sensRisk{w}", df.Name[i])
    mac(f"sensRiskId{w}", df.ID[i])
    mac(f"sensDeriv{w}", thou(g[i] / 100))          # reserve change per +0.01 in p_i
    mac(f"sensElast{w}", f"{el[i]:.3f}")
mac("sensSumElastPos", f"{el[el > 0].sum():.2f}")

# ---------------------------------------------------------- review checks
ck = pd.read_csv(RES / "checks_sens.csv")
mac("sensMCDerivOne", thou(ck.dCR_dp_mc.iloc[0] / 100))
mac("sensMaxRelDiff", pct((ck.dCR_dp_cf / ck.dCR_dp_mc - 1).abs().max(), 0))
ms = pd.read_csv(RES / "checks_multistart.csv")
mac("nStarts", str(ms.start.nunique()))
mac("multistartSpread", f"{(ms.groupby('register').J_cf.max() - ms.groupby('register').J_cf.min()).max():.2f}")
orr = pd.read_csv(RES / "checks_opt_reserve.csv")
mac("optReserveErrHu", pct(orr[orr.register == "highunc"].err.iloc[0], 0, True))
mac("optReserveErrBase", pct(orr[orr.register == "baseline"].err.iloc[0], 1, True))
lg = pd.read_csv(DATA / "risk_register_large.csv")
mac("largeRatioMin", f"{(lg.P90/lg.P10).min():.1f}")
mac("largeRatioMax", f"{(lg.P90/lg.P10).max():.1f}")

(GEN / "numbers.tex").write_text(
    "% Generated by analysis/make_outputs.py -- do not edit by hand\n"
    "% Sources: analysis/results/{scenarios,timing,random_registers,optimization,optimization_alloc}.csv\n"
    + "\n".join(macros) + "\n")
print(len(macros), "macros")
