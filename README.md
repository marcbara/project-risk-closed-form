# Closed-Form Contingency Reserves for Project Risk Registers

Code and data for the paper:

> **Closed-Form Contingency Reserves for Project Risk Registers: A Cornish–Fisher Approximation and Its Use in Mitigation Optimization**
> Marc Bara (Universitat Oberta de Catalunya). Revised version under review at *Operations Research Forum*.

The tagged release `v2.0-orf-revision` is the exact code, data and outputs behind the revised manuscript.

## What the method does

In a project risk register, each risk has an occurrence probability and an impact range, given as the P10 and P90 of the impact if the risk occurs. With independent risks and additive impacts, the aggregate impact is a sum of independent Bernoulli × log-normal terms. Its first four cumulants are exact sums over the risks. A Cornish–Fisher expansion then gives an explicit contingency reserve, `CR_alpha = q_alpha − E[X] ≈ sd(X) · z_CF(alpha, γ1, γ2)`, at any confidence level, along with exact derivatives of that approximation.

## When it is accurate

The reserve was checked against Monte Carlo simulation on 6 reference registers, 960 random registers and 240 registers from a separate hold-out design, at P80–P99, and compared with the normal, Normal Power (three-cumulant) and translated-gamma approximations (see the paper, Section 6):

- **γ2 ≤ 2** (aggregate excess kurtosis): the 90th percentile of the absolute reserve error was at most 7.0% at every level. At P99 it was much smaller than that of the normal approximation (6.0% vs 20.0%).
- **γ2 above 2**: the error grows quickly. This happens with very wide impact ranges (q90/q10 ≥ 6). Between 2 and 4, the translated gamma computed from the same cumulants is a more robust quick estimate, but check by simulation; above 4, use simulation.

γ2 is computed together with the reserve, so this check costs nothing.

The method assumes independent risks and additive impacts. Log-normal impacts do not represent power-law tails.

## Repository layout

| Path | Content |
|---|---|
| `data/` | The six reference risk registers (CSV) |
| `analysis/cfmodel.py` | Cumulants, Cornish–Fisher reserve, Monte Carlo reference, complex-step gradients |
| `analysis/validate_scenarios.py` | Reference registers: reserve error, coverage, confidence intervals, normal benchmark, timing |
| `analysis/random_registers.py` | 960 randomized registers in 24 design families, and 240 hold-out registers (`--holdout`); CF, translated gamma, NP2 and normal |
| `analysis/optimize_mitigation.py` | Mitigation-budget allocation: CF, normal and SAA, each evaluated by independent simulation |
| `analysis/checks.py` | Sensitivity check against simulation, multi-start optimization, reserve-scale error |
| `analysis/make_outputs.py` | Writes every number and table body used in the paper (`analysis/generated/`) |
| `analysis/results/` | Stored outputs of all experiments |
| `src/`, `results/`, `paper/` | First submitted version of the study, kept for provenance only. Its code used the same (correct) cumulant formulas, but its typeset formulas for the excess kurtosis and the Cornish–Fisher coefficients contain errors corrected in the revision |

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python analysis/validate_scenarios.py     # ~15 s
python analysis/random_registers.py       # ~2 min on 6 cores
python analysis/random_registers.py --holdout
python analysis/optimize_mitigation.py    # ~30 s
python analysis/checks.py                 # ~30 s (reads the optimization results)
python analysis/make_outputs.py           # numbers.tex and table bodies
```

All random numbers come from NumPy's PCG64 generator, with seeds fixed in the scripts. With the pinned versions in `requirements.txt` (Python 3.13, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2), a rerun from a fresh clone reproduces the stored CSV files and every number in `analysis/generated/` exactly, except for the run times (`timing.csv` and the timing macros). Every number and table in the paper is read from `analysis/generated/`.

Total run time is about 5 minutes on a 6-core machine.

## Minimal use

```python
import numpy as np
from analysis.cfmodel import lognormal_params, aggregate, cf_reserve

p   = np.array([0.40, 0.30, 0.20])            # occurrence probabilities
q10 = np.array([15000, 20000, 10000])         # P10 of impact, given occurrence
q90 = np.array([45000, 60000, 30000])         # P90 of impact, given occurrence
s   = np.array([1.0, 1.0, -1.0])              # +1 threat, -1 opportunity

mu, sigma = lognormal_params(q10, q90)
mean, sd, g1, g2 = aggregate(p, mu, sigma, s)
reserve = cf_reserve(0.90, p, mu, sigma, s)    # P90 reserve above E[X]
print(mean, reserve, g2)                       # check g2 <= 2 before relying on it
```

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## License

MIT (see `LICENSE`).
