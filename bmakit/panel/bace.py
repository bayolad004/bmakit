"""
BACE-SDM  (Sala-i-Martin / Doppelhofer / Miller style)
=====================================================

Bayesian Averaging of Classical Estimates for panels in orthogonal
deviations.  MC3 over regressor subsets with a BIC-approximated marginal
likelihood and either a fixed or a Binomial-Beta (random theta) model prior.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from .config import BMAConfig
from .data import apply_orthogonal_deviations, prepare_data
from .results import BMAResults, finalize_results, make_names


def _bace_fit(yo, ylo, Xo, mask, n_bic=None):
    """OLS in orthogonal deviations.  Returns (beta, se, log_bic_weight).

    ``n_bic`` is the sample size in the Schwarz weight (default: rows of ``yo``)."""
    cols = ([ylo[:, None]] if ylo is not None else []) + [Xo[:, mask]]
    Zd = np.hstack(cols)
    nobs, k = Zd.shape
    if k == 0:
        return None
    XtX = Zd.T @ Zd
    try:
        XtXinv = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        return None
    beta = XtXinv @ (Zd.T @ yo)
    resid = yo - Zd @ beta
    sse = float(resid @ resid)
    if sse <= 0:
        return None
    sigma2 = sse / max(nobs - k, 1)
    se = np.sqrt(np.maximum(sigma2 * np.diag(XtXinv), 0.0))
    # log of  nobs^(-k/2) * sse^(-nobs/2)   (BIC / Schwarz weight)
    nb = float(n_bic) if n_bic is not None else float(nobs)
    log_bic = -0.5 * k * np.log(nb) - 0.5 * nb * np.log(sse)
    return beta, se, log_bic


def run_bace_sdm(cfg: BMAConfig) -> BMAResults:
    """Run BACE-SDM.  Uses ``cfg.random_theta`` for the model prior."""
    cfg.method = "bace_sdm"
    rng = np.random.default_rng(cfg.seed)

    d = prepare_data(cfg)
    n, t = d.n, d.t
    kx = d.X.shape[1]
    if kx < 1:
        raise ValueError("BACE-SDM needs at least one candidate regressor")
    has_lag = d.y_lag is not None
    off = 1 if has_lag else 0
    k = kx + off

    pm = float(cfg.prior_mean_model_size) if cfg.prior_mean_model_size is not None else kx / 2.0
    if not 0 < pm < kx:
        raise ValueError(f"prior_mean_model_size must lie in (0, {kx}), got {pm}")
    b = (kx - pm) / pm              # Beta(1, b) prior -> E[model size] = pm
    incprob = pm / kx

    yo = apply_orthogonal_deviations(d.y, n, t)
    ylo = apply_orthogonal_deviations(d.y_lag, n, t) if has_lag else None
    Xo = apply_orthogonal_deviations(d.X, n, t)
    n_bic = n * t if cfg.bic_nobs == "nt" else n * (t - 1)

    def log_prior(size: int) -> float:
        if cfg.random_theta:
            return gammaln(1 + size) + gammaln(b + kx - size)
        return size * np.log(incprob) + (kx - size) * np.log1p(-incprob)

    # ---- starting model -------------------------------------------------
    cur = np.zeros(kx, dtype=bool)
    if cfg.init_model is not None:
        cur[list(cfg.init_model)] = True
    elif not has_lag:
        cur[rng.integers(0, kx)] = True
    fit = _bace_fit(yo, ylo, Xo, cur, n_bic)
    if fit is None:
        raise RuntimeError("Starting model could not be estimated (singular design)")
    beta, se, log_bic = fit
    lp = log_prior(int(cur.sum()))

    mod_count = np.zeros(k)
    bet_sum = np.zeros(k)
    var_sum = np.zeros(k)
    size_sum = 0.0
    accepted = 0

    for it in range(1, cfg.nloop + 1):
        cand = cur.copy()
        s = rng.integers(0, kx)
        cand[s] = ~cand[s]
        if cand.sum() > 0 or has_lag:
            cfit = _bace_fit(yo, ylo, Xo, cand, n_bic)
            if cfit is not None:
                lp2 = log_prior(int(cand.sum()))
                log_bf = lp2 + cfit[2] - lp - log_bic
                if np.log(rng.random()) < log_bf:
                    cur, (beta, se, log_bic), lp = cand, cfit, lp2
                    accepted += 1

        if it > cfg.burnin:
            full_beta = np.zeros(k)
            full_se = np.zeros(k)
            pos = np.flatnonzero(cur) + off
            if has_lag:
                full_beta[0], full_se[0] = beta[0], se[0]
                full_beta[pos], full_se[pos] = beta[1:], se[1:]
            else:
                full_beta[pos], full_se[pos] = beta, se
            mty = np.zeros(k)
            if has_lag:
                mty[0] = 1.0
            mty[pos] = 1.0
            mod_count += mty
            bet_sum += full_beta
            var_sum += full_se ** 2 + full_beta ** 2
            size_sum += mty.sum()

        if cfg.verbose and it % max(cfg.nloop // 10, 1) == 0:
            print(f"[bace] {it}/{cfg.nloop}  model size {int(cur.sum())}")

    kinds = (["y_lag"] if has_lag else []) + [f"x{j + 1}" for j in range(kx)]
    return finalize_results(
        mod_count=mod_count, bet_sum=bet_sum, var_sum=var_sum, size_sum=size_sum,
        accepted=accepted, cfg=cfg, names=make_names(cfg, k, kinds),
        prior_mean_size=pm, random_theta=cfg.random_theta,
    )
