"""
BMA-FLS  (Fernandez / Ley / Steel style g-prior averaging, within estimator)
============================================================================

MC3 over regressor subsets for the within-group (fixed-effects) model with a
benchmark g-prior; fixed or Binomial-Beta (random theta) model prior.
The lagged dependent variable (if any) is always included.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from .config import BMAConfig
from .data import prepare_data, within_transform
from .results import BMAResults, finalize_results, make_names


def run_bma_fls(cfg: BMAConfig) -> BMAResults:
    cfg.method = "bma_fls"
    rng = np.random.default_rng(cfg.seed)

    d = prepare_data(cfg)
    n, t = d.n, d.t
    nobs = n * t
    has_lag = d.y_lag is not None
    off = 1 if has_lag else 0
    kx = d.X.shape[1]                       # number of candidates
    if kx < 1:
        raise ValueError("BMA-FLS needs at least one candidate regressor")
    k = kx + off

    pm = float(cfg.prior_mean_model_size) if cfg.prior_mean_model_size is not None else kx / 2.0
    if not 0 < pm < kx:
        raise ValueError(f"prior_mean_model_size must lie in (0, {kx}), got {pm}")
    b = (kx - pm) / pm
    incprob = pm / kx

    D = np.column_stack([d.y_lag, d.X]) if has_lag else d.X
    # The within transform is column-wise, so do it once for all columns.
    y_tilde, D_tilde, _, _ = within_transform(d.y, D, n, t)
    yy = float(d.y @ d.y)

    def fit(mask):
        """Return (sse, beta_full, var_full, g0, k_m) for a candidate subset."""
        cols = list(range(off)) + (np.flatnonzero(mask) + off).tolist()
        k_m = len(cols)
        beta_full = np.zeros(k)
        var_full = np.zeros(k)
        Xt = D_tilde[:, cols]
        df = nobs - k_m - n
        if df <= 0 or Xt.shape[1] == 0:
            return float(y_tilde @ y_tilde), beta_full, var_full, 1.0 / nobs, k_m
        XtX = Xt.T @ Xt
        try:
            XtXinv = np.linalg.inv(XtX)
        except np.linalg.LinAlgError:
            return float(y_tilde @ y_tilde), beta_full, var_full, 1.0 / nobs, k_m
        wg = XtXinv @ (Xt.T @ y_tilde)
        resid = y_tilde - Xt @ wg
        sse = float(resid @ resid)
        sigma2 = sse / max(df, 1)
        g0 = min(1.0 / nobs, 1.0 / (k_m + n) ** 2)
        factor = 1.0 / (g0 + 1.0 / sigma2)
        beta_full[cols] = factor * (XtXinv @ ((1.0 / sigma2) * (XtX @ wg)))
        var_full[cols] = factor * np.diag(XtXinv)
        return sse, beta_full, var_full, g0, k_m

    def log_post_part(f):
        sse, _, _, g0, k_m = f
        term = (nobs / 2.0) * np.log(sse / (g0 + 1) + g0 / (g0 + 1) * yy)
        return (k_m + 1) / 2.0 * np.log(g0 / (1 + g0)) - term

    def log_prior_odds(f_a, f_c):
        if cfg.random_theta:
            # Beta-Binomial prior; the lag counts as an included variable
            # (this reproduces Moral-Benito 2012, Table 1, FLS random-xi columns)
            ka, kc = f_a[4], f_c[4]
            return (gammaln(1 + ka) + gammaln(b + kx - ka)
                    - gammaln(1 + kc) - gammaln(b + kx - kc))
        return (f_a[4] - f_c[4]) * np.log(incprob / (1 - incprob))

    cur = np.zeros(kx, dtype=bool)
    if cfg.init_model is not None:
        cur[list(cfg.init_model)] = True
    elif not has_lag:
        cur[rng.integers(0, kx)] = True
    f_cur = fit(cur)

    mod_count = np.zeros(k)
    coeff_sum = np.zeros(k)
    var_sum = np.zeros(k)
    size_sum = 0.0
    accepted = 0

    for it in range(1, cfg.nloop + 1):
        cand = cur.copy()
        s = rng.integers(0, kx)
        cand[s] = ~cand[s]
        if cand.sum() > 0 or has_lag:
            f_can = fit(cand)
            ln_bf = log_prior_odds(f_can, f_cur) + log_post_part(f_can) - log_post_part(f_cur)
            if np.log(rng.random()) < ln_bf:
                cur, f_cur = cand, f_can
                accepted += 1

        if it > cfg.burnin:
            mty = np.concatenate([np.ones(off), cur.astype(float)])
            beta, varb = f_cur[1], f_cur[2]
            mod_count += mty
            coeff_sum += beta
            var_sum += varb + beta ** 2
            size_sum += mty.sum()

        if cfg.verbose and it % max(cfg.nloop // 10, 1) == 0:
            print(f"[fls] {it}/{cfg.nloop}  model size {int(cur.sum())}")

    kinds = (["y_lag"] if has_lag else []) + [f"x{j + 1}" for j in range(kx)]
    return finalize_results(
        mod_count=mod_count, bet_sum=coeff_sum, var_sum=var_sum, size_sum=size_sum,
        accepted=accepted, cfg=cfg, names=make_names(cfg, k, kinds),
        prior_mean_size=pm, random_theta=cfg.random_theta,
    )
