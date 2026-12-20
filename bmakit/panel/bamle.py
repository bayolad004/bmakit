"""
BAMLE  (Bayesian Averaging of Maximum Likelihood Estimates, Moral-Benito)
========================================================================

Dynamic panel with a lagged dependent variable, time-varying regressors X
(within + Mundlak/between part) and time-invariant regressors Z.  Each model
is estimated by (restricted) ML; models are averaged with MC3 under a
Binomial-Beta prior on model size and a BIC approximation to the integrated
likelihood.

Each iteration solves a non-linear ML problem, so BAMLE is much slower than
BACE-SDM / BMA-FLS.  Fitted models are cached (a model's ML fit does not
depend on the chain), which makes long chains far cheaper.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

from .config import BMAConfig
from .data import apply_orthogonal_deviations, individual_means, prepare_data
from .results import BMAResults, finalize_results, make_names

_BIG = 1e30


# ---------------------------------------------------------------------------
# Likelihood pieces
# ---------------------------------------------------------------------------

def bamle_negloglik(theta, case, yo, ylo, Xo, ym, ylm, Xm, Zm, y0, n, t):
    """
    Negative log-likelihood (Moral-Benito eq. 23): within part in orthogonal
    deviations + between part in unit means.

    theta = [sqrt(sigma_v^2), alpha, phi, sqrt(sigma_u^2), b_within_X,
             b_between_X, g_Z]   (blocks depend on ``case``: "both"|"x"|"z")
    """
    sv = theta[0] ** 2
    alpha = theta[1]
    phi = theta[2]
    su = theta[3] ** 2
    if sv < 1e-14 or su < 1e-14:
        return _BIG

    klx = Xo.shape[1]
    klz = Zm.shape[1]

    resid_w = yo - alpha * ylo
    if case in ("both", "x") and klx > 0:
        resid_w = resid_w - Xo @ theta[4:4 + klx]
    ll_w = -0.5 * (t - 1) * n * np.log(sv) - 0.5 / sv * float(resid_w @ resid_w)

    resid_b = ym - alpha * ylm - phi * y0
    if case == "both":
        b2 = theta[4 + klx:4 + 2 * klx + klz]
        if klx:
            resid_b = resid_b - Xm @ b2[:klx]
        if klz:
            resid_b = resid_b - Zm @ b2[klx:]
    elif case == "x" and klx > 0:
        resid_b = resid_b - Xm @ theta[4 + klx:4 + 2 * klx]
    elif case == "z" and klz > 0:
        resid_b = resid_b - Zm @ theta[4:4 + klz]
    ll_b = -0.5 * n * np.log(su) - 0.5 / su * float(resid_b @ resid_b)
    return -(ll_w + ll_b)


def fd_hessian(f, x, rel=1e-4):
    """Central finite-difference Hessian with a relative step."""
    p = len(x)
    h = rel * (1.0 + np.abs(x))
    H = np.zeros((p, p))
    f0 = f(x)
    for i in range(p):
        ei = np.zeros(p)
        ei[i] = h[i]
        H[i, i] = (f(x + ei) - 2.0 * f0 + f(x - ei)) / h[i] ** 2
        for j in range(i + 1, p):
            ej = np.zeros(p)
            ej[j] = h[j]
            H[i, j] = H[j, i] = (
                f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)
            ) / (4.0 * h[i] * h[j])
    return H


def _start_values(case, yo, Xo, ym, Xm, Zm, y0, n, sv0):
    klx, klz = Xo.shape[1], Zm.shape[1]
    if case in ("both", "x"):
        wg = np.linalg.lstsq(Xo, yo, rcond=None)[0]
        eta = ym - Xm @ wg
    else:
        olsm = np.linalg.lstsq(Zm, ym, rcond=None)[0]
        eta = ym - Zm @ olsm
    denom = float(y0 @ y0)
    fi = float(y0 @ eta) / denom if denom > 0 else 0.0
    se = float(np.std(eta, ddof=1)) if n > 1 else 1.0
    head = [sv0, -0.01, fi, max(se + sv0, 0.1)]
    if case == "both":
        if klz > 0:
            xz = np.column_stack([Xm, Zm])
            olsm_z = np.linalg.lstsq(xz, ym, rcond=None)[0][klx:]
        else:
            olsm_z = np.zeros(0)
        return np.concatenate([head, wg, wg, olsm_z])
    if case == "x":
        return np.concatenate([head, wg, wg])
    return np.concatenate([head, olsm])


class _BamleLik:
    """
    Negative log-likelihood of one model with exact gradient and Hessian.

    Parameters p = [s_v, s_u, c] with c = [alpha, phi, b_within(klx),
    b_between(klx), gamma_Z(klz)] and  sigma_v^2 = s_v^2, sigma_u^2 = s_u^2:

        L = a ln s_v^2 + |u|^2 / (2 s_v^2) + (n/2) ln s_u^2 + |v|^2 / (2 s_u^2)
        u = y_o - Du c   (within / orthogonal deviations, a = n(T-1)/2)
        v = y_m - Dv c   (between / unit means)
    """

    def __init__(self, yo, ylo, Xo, ym, ylm, Xm, Zm, y0, n, t):
        klx, klz = Xo.shape[1], Zm.shape[1]
        no, nm = len(yo), len(ym)
        self.yo, self.ym, self.n = yo, ym, n
        self.a = 0.5 * (t - 1) * n
        self.Du = np.hstack([ylo[:, None], np.zeros((no, 1)), Xo,
                             np.zeros((no, klx + klz))])
        self.Dv = np.hstack([ylm[:, None], y0[:, None], np.zeros((nm, klx)), Xm, Zm])
        self.klx, self.klz = klx, klz

    def _res(self, p):
        c = p[2:]
        return self.yo - self.Du @ c, self.ym - self.Dv @ c

    def f(self, p):
        sv, su = p[0] ** 2, p[1] ** 2
        if sv < 1e-14 or su < 1e-14:
            return _BIG
        u, v = self._res(p)
        return (self.a * np.log(sv) + u @ u / (2 * sv)
                + 0.5 * self.n * np.log(su) + v @ v / (2 * su))

    def grad(self, p):
        s0, s3 = p[0], p[1]
        u, v = self._res(p)
        g = np.empty_like(p)
        g[0] = 2 * self.a / s0 - u @ u / s0 ** 3
        g[1] = self.n / s3 - v @ v / s3 ** 3
        g[2:] = -self.Du.T @ u / s0 ** 2 - self.Dv.T @ v / s3 ** 2
        return g

    def hess(self, p):
        s0, s3 = p[0], p[1]
        u, v = self._res(p)
        H = np.zeros((len(p), len(p)))
        H[0, 0] = -2 * self.a / s0 ** 2 + 3 * (u @ u) / s0 ** 4
        H[1, 1] = -self.n / s3 ** 2 + 3 * (v @ v) / s3 ** 4
        h0 = 2 * self.Du.T @ u / s0 ** 3
        h1 = 2 * self.Dv.T @ v / s3 ** 3
        H[2:, 0] = H[0, 2:] = h0
        H[2:, 1] = H[1, 2:] = h1
        H[2:, 2:] = self.Du.T @ self.Du / s0 ** 2 + self.Dv.T @ self.Dv / s3 ** 2
        return H


def bamle_estimate(case, yo, ylo, Xo, ym, ylm, Xm, Zm, y0, n, t, sv0):
    """
    Maximise the likelihood for one model.

    Returns (coeffs, ses, logf): reported coefficients [alpha, within-beta_X,
    gamma_Z] (the Mundlak between-X block is estimated but not reported),
    their standard errors from the exact Hessian, and the BIC-style log
    integrated likelihood.
    """
    klx, klz = Xo.shape[1], Zm.shape[1]
    th0 = _start_values(case, yo, Xo, ym, Xm, Zm, y0, n, sv0)   # [sv, alpha, phi, su, rest]
    p0 = np.concatenate([[th0[0], th0[3]], th0[1:3], th0[4:]])  # -> [sv, su, alpha, phi, rest]
    lik = _BamleLik(yo, ylo, Xo[:, :klx], ym, ylm, Xm[:, :klx] if klx else Xm[:, :0], Zm, y0, n, t)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = minimize(lik.f, p0, jac=lik.grad, hess=lik.hess, method="trust-exact",
                       options={"gtol": 1e-8, "maxiter": 200})
        if not np.isfinite(res.fun) or res.fun > 1e10:
            res = minimize(lik.f, p0, jac=lik.grad, method="L-BFGS-B",
                           options={"maxiter": 500, "ftol": 1e-12})
    xout = res.x
    kloop = 1 + klx + klz
    logf = -float(res.fun) - 0.5 * kloop * np.log(n * t)

    c = xout[2:]
    idx = [0] + list(range(2, 2 + klx)) + list(range(2 + 2 * klx, 2 + 2 * klx + klz))
    coeffs = c[idx]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        H = lik.hess(xout)
        try:
            cov = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            cov = np.linalg.pinv(H)
        se_full = np.sqrt(np.maximum(np.diag(cov), 0.0))
    ses = np.nan_to_num(se_full[2:][idx], nan=0.0, posinf=0.0)
    return coeffs, ses, logf


# ---------------------------------------------------------------------------
# MC3
# ---------------------------------------------------------------------------

def run_bamle(cfg: BMAConfig, cache: Optional[dict] = None) -> BMAResults:
    """
    BAMLE with MC3.  Requires a lagged dependent variable (``lag_col``).

    ``cache`` (optional dict) stores each model's ML fit; pass the same dict to a
    later call (same data and settings) to reuse them.

    A faithful reproduction of published tables needs a long chain
    (e.g. ``nloop >= 10_000``); results for short runs are only indicative.
    """
    cfg.method = "bamle"
    if cfg.lag_col is None:
        raise ValueError("BAMLE requires a lagged dependent variable (lag_col)")
    pm = float(cfg.prior_mean_model_size) if cfg.prior_mean_model_size is not None else 5.0
    rng = np.random.default_rng(cfg.seed)

    d = prepare_data(cfg)
    n, t = d.n, d.t
    kx, kz = d.X.shape[1], d.Z.shape[1]
    k = kx + kz
    if k < 1:
        raise ValueError("BAMLE needs at least one candidate regressor")
    if not 0 < pm < k:
        raise ValueError(f"prior_mean_model_size must lie in (0, {k}), got {pm}")
    kk = k + 1
    b = (k - pm) / pm

    yo = apply_orthogonal_deviations(d.y, n, t)
    ylo = apply_orthogonal_deviations(d.y_lag, n, t)
    Xo = apply_orthogonal_deviations(d.X, n, t) if kx else np.empty((n * (t - 1), 0))
    ym = individual_means(d.y, n, t)
    ylm = individual_means(d.y_lag, n, t)
    Xm = individual_means(d.X, n, t) if kx else np.empty((n, 0))
    Zm = individual_means(d.Z, n, t) if kz else np.empty((n, 0))
    sv0 = float(np.std(d.y, ddof=1))

    if cache is None:
        cache = {}          # pass your own dict to reuse model fits across runs

    def estimate(incl: np.ndarray):
        key = incl.tobytes()
        if key in cache:
            return cache[key]
        sel_x = incl[:kx].astype(bool)
        sel_z = incl[kx:].astype(bool)
        klx, klz = int(sel_x.sum()), int(sel_z.sum())
        case = "both" if (klx and klz) else ("x" if klx else "z")
        coeffs, ses, logf = bamle_estimate(
            case, yo, ylo, Xo[:, sel_x], ym, ylm, Xm[:, sel_x], Zm[:, sel_z],
            d.y0, n, t, sv0)
        kloop = klx + klz + 1
        log_prior = gammaln(1 + kloop) + gammaln(b + kk - kloop)
        out = (coeffs, ses, logf, log_prior)
        cache[key] = out
        return out

    cur = np.zeros(k, dtype=int)
    if cfg.init_model is not None:
        cur[list(cfg.init_model)] = 1
    if cur.sum() == 0:
        cur[rng.integers(0, k)] = 1
    coeffs, ses, logf, lprior = estimate(cur)

    mod_count = np.zeros(kk)
    bet_sum = np.zeros(kk)
    var_sum = np.zeros(kk)
    size_sum = 0.0
    accepted = 0

    for it in range(1, cfg.nloop + 1):
        while True:
            s = int(rng.integers(0, k))
            cand = cur.copy()
            cand[s] = 1 - cand[s]
            if cand.sum() > 0:
                break
        c_coef, c_se, c_logf, c_lprior = estimate(cand)
        if (c_lprior + c_logf) - (lprior + logf) > np.log(rng.random() + 1e-300):
            cur, coeffs, ses, logf, lprior = cand, c_coef, c_se, c_logf, c_lprior
            accepted += 1

        if it > cfg.burnin:
            mty = np.concatenate([[1.0], cur.astype(float)])
            full_beta = np.zeros(kk)
            full_se = np.zeros(kk)
            pos = np.concatenate([[0], np.flatnonzero(cur) + 1])
            full_beta[pos] = coeffs
            full_se[pos] = ses
            mod_count += mty
            bet_sum += full_beta
            var_sum += full_se ** 2 + full_beta ** 2
            size_sum += mty.sum()

        if cfg.verbose and it % max(cfg.nloop // 10, 1) == 0:
            print(f"[bamle] {it}/{cfg.nloop}  model size {int(cur.sum())}  "
                  f"cached models {len(cache)}")

    kinds = (["y_lag"] + [f"x{j + 1}" for j in range(kx)]
             + [f"z{j + 1}" for j in range(kz)])
    return finalize_results(
        mod_count=mod_count, bet_sum=bet_sum, var_sum=var_sum, size_sum=size_sum,
        accepted=accepted, cfg=cfg, names=make_names(cfg, kk, kinds),
        prior_mean_size=pm, random_theta=True,
    )
