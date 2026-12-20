"""
Policy-effectiveness summaries (GAUSS ``summarizePolicy``), computed from the
draws of gamma = [eda, polaid, aid2pol, eda2, gdp].

Effectiveness of aid at aid level A and policy level P:
    gamma_eda + gamma_polaid * P + 2 * gamma_aid2pol * A * P + 2 * gamma_eda2 * A
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

DEFAULT_ENDO_NAMES = ["eda", "polaid", "aid2pol", "eda2", "gdp"]
DEFAULT_Z1_NAMES = ["assas", "m21", "eth_a", "pol", "pol2", "dum4", "dum5", "dum6", "dum7"]
DEFAULT_Z2_NAMES = ["lpop", "arms1", "polarms", "polpop", "polpop2", "polgdp", "polgdp2"]


def _pct_block(x: np.ndarray, label: str) -> Dict:
    x = np.sort(x)
    n = len(x)
    q = lambda p, v=x: v[min(int(np.ceil(len(v) * p)), len(v)) - 1]
    nz = x[x != 0]
    out = {"label": label,
           "p2.5": q(0.025), "p50": q(0.5), "p97.5": q(0.975),
           "prob_zero": float(np.mean(x == 0)),
           "prob_pos": float(np.mean(x > 0)), "prob_neg": float(np.mean(x < 0))}
    if len(nz):
        out.update({"nz_p2.5": q(0.025, nz), "nz_p50": q(0.5, nz), "nz_p97.5": q(0.975, nz)})
    return out


def policy_effects(results: dict) -> Dict[str, Dict]:
    """Posterior summaries of aid effectiveness (needs ``gamma_cold`` and ``policy_stats``)."""
    gam = results.get("gamma_cold")
    ps = results.get("policy_stats")
    if gam is None or not gam.size or ps is None or gam.shape[1] < 4:
        return {}
    out = {}
    for tag in ("mean", "median"):
        A, P = ps[f"aid_{tag}"], ps[f"policy_{tag}"]
        eff = gam[:, 0] + gam[:, 1] * P + 2 * gam[:, 2] * A * P + 2 * gam[:, 3] * A
        out[f"aid_effect_at_{tag}"] = _pct_block(eff, f"effectiveness of aid at {tag}")
        imp = gam[:, 1] + 2 * gam[:, 2] * A
        out[f"policy_impact_on_aid_at_{tag}"] = _pct_block(
            imp, f"impact of policy on effectiveness of aid at {tag}")
    return out


def marginal_impacts(results: dict, at: str = "mean", chain: str = None,
                     pol_idx: int = 3, pol2_idx: int = 4) -> Dict[str, Dict]:
    """
    Marginal impacts as in León-González & Montolio (2015), Table 3, evaluated at
    the sample means (``at="mean"``) or medians of aid and policy:

    gA   = d growth / d aid           = g1 + g2*P + 2*g3*A*P + 2*g4*A
    gAP  = d2 growth / d aid d policy = g2 + 2*g3*A
    gP   = d growth / d policy        = b_pol + 2*b_pol2*P + g2*A + g3*A2
    gInitial = d growth / d initial GDP = g5

    with gamma = [eda, polaid, aid2pol, eda2, gdp] and beta the z1 coefficients
    (pol and pol2 are z1 positions 3 and 4).  Each entry holds the posterior
    median and Pr(<0), Pr(=0), Pr(>0).
    """
    if chain is None:                       # the paper reports the hot chain when available
        chain = "hot" if results.get("gamma_hot") is not None and results["gamma_hot"].size else "cold"
    gam, bet = results.get(f"gamma_{chain}"), results.get(f"beta_{chain}")
    ps = results.get("policy_stats")
    if gam is None or not gam.size or ps is None or gam.shape[1] < 5:
        return {}
    A, P = ps[f"aid_{at}"], ps[f"policy_{at}"]
    A2 = A ** 2                      # GAUSS: medias = maid | maid^2 | 1 | 2*mpolicy ...
    draws = {
        "gA": gam[:, 0] + gam[:, 1] * P + 2 * gam[:, 2] * A * P + 2 * gam[:, 3] * A,
        "gAP": gam[:, 1] + 2 * gam[:, 2] * A,
        "gInitial": gam[:, 4],
    }
    if bet is not None and bet.size and bet.shape[1] > max(pol_idx, pol2_idx):
        draws["gP"] = bet[:, pol_idx] + 2 * bet[:, pol2_idx] * P + gam[:, 1] * A + gam[:, 2] * A2
    out = {}
    for k, d in draws.items():
        out[k] = {"median": float(np.median(d)), "pr_neg": float(np.mean(d < 0)),
                  "pr_zero": float(np.mean(d == 0)), "pr_pos": float(np.mean(d > 0))}
    return out


def summarize_policy(results: dict, endo_names: Optional[List[str]] = None,
                     z1_names: Optional[List[str]] = None,
                     z2_names: Optional[List[str]] = None) -> str:
    endo_names = endo_names or DEFAULT_ENDO_NAMES
    z1_names = z1_names or DEFAULT_Z1_NAMES
    z2_names = z2_names or DEFAULT_Z2_NAMES
    L: List[str] = ["=" * 78, "BMA-IV  posterior summary  (cold chain)", "=" * 78]
    L.append(f"N = {results.get('N')}   acceptance = {results.get('acceptance_rate', float('nan')):.3f}"
             f"   g = {results.get('g', float('nan')):.0f}")

    def table(title, names, pip):
        L.append(f"\n{title}")
        L.append(f"{'variable':<14}{'PIP':>8}")
        for n, p in zip(names, pip):
            L.append(f"{n:<14}{p:8.3f}")

    if "pip_v1_cold" in results:
        table("Exogenous regressors z1 (inclusion probability)", z1_names, results["pip_v1_cold"])
        z2 = results["pip_v2_cold"]
        cfg = results.get("config")
        names_cfg = getattr(cfg, "instrument_names", None)
        if names_cfg is not None and len(names_cfg) == len(z2):
            z2n = list(names_cfg)
        else:
            z2n = z2_names + [f"lag({n})" for n in endo_names[:-1]] + ["gdp (level)"]
            z2n = (z2n + [f"inst{i}" for i in range(len(z2))])[:len(z2)]
        table("Potential instruments (probability used as instrument)", z2n, results["pip_v3_cold"])
        table("Endogenous regressors: P(coefficient != 0)", endo_names, results["pip_v4_cold"])
        table("Endogenous regressors: P(treated as endogenous)", endo_names, results["pip_exogi_cold"])

    gam = results.get("gamma_cold")
    if gam is not None and gam.size:
        L.append("\nCoefficients gamma (cold approximation; mixture of zeros and t draws)")
        L.append(f"{'variable':<10}{'mean':>10}{'sd':>10}{'P(=0)':>9}{'2.5%':>10}{'50%':>10}{'97.5%':>10}")
        for j, n in enumerate(endo_names[:gam.shape[1]]):
            d = gam[:, j]
            q = np.percentile(d, [2.5, 50, 97.5])
            L.append(f"{n:<10}{d.mean():10.4f}{d.std():10.4f}{np.mean(d == 0):9.3f}"
                     f"{q[0]:10.4f}{q[1]:10.4f}{q[2]:10.4f}")
    pe = policy_effects(results)
    if pe:
        L.append("\nPolicy effectiveness (2.5% / median / 97.5%;  P(=0) P(>0) P(<0))")
        for k, b in pe.items():
            L.append(f"  {b['label']:<52}{b['p2.5']:8.4f}{b['p50']:8.4f}{b['p97.5']:8.4f}   "
                     f"{b['prob_zero']:.3f} {b['prob_pos']:.3f} {b['prob_neg']:.3f}")
    mi = marginal_impacts(results)
    if mi:
        L.append("\nMarginal impacts at sample means (cf. paper Table 3)")
        L.append(f"{'':<10}{'median':>9}{'Pr<0':>8}{'Pr=0':>8}{'Pr>0':>8}")
        for k, b in mi.items():
            L.append(f"{k:<10}{b['median']:9.3f}{b['pr_neg']:8.3f}{b['pr_zero']:8.3f}{b['pr_pos']:8.3f}")
    L.append("=" * 78)
    return "\n".join(L)


def policy_dataframe(results: dict, endo_names: Optional[List[str]] = None):
    """Per-coefficient posterior summary as a dict of dicts (DataFrame-ready)."""
    endo_names = endo_names or DEFAULT_ENDO_NAMES
    gam = results.get("gamma_cold")
    if gam is None or not gam.size:
        return {}
    out = {}
    pip4 = results.get("pip_v4_cold")
    for j, n in enumerate(endo_names[:gam.shape[1]]):
        d = gam[:, j]
        out[n] = {"PIP": float(pip4[j]) if pip4 is not None else float(np.mean(d != 0)),
                  "mean": float(d.mean()), "std": float(d.std()),
                  "p05": float(np.percentile(d, 5)), "p50": float(np.percentile(d, 50)),
                  "p95": float(np.percentile(d, 95))}
    return out
