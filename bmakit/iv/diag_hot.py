"""
Hot-chain convergence diagnostics (GAUSS ``Converg_Hot`` and ``Total_Prob_Hot``).

The "analytical" marginal likelihood of a hot-visited model is the cold ``evaluate`` with
the analytic pi00-posterior term replaced by a Rao-Blackwellised Gibbs estimate of the
posterior ordinate at the ML estimate (Chib 1995), ``NITforGibbs = 5000`` iterations by
default.  As in the GAUSS programs, g and g_e are fixed at their posterior medians when they
are random, the model prior is flat, and the Gibbs conditional of (gamma, pi00 | Sigma) is the
simplified one of the diagnostic files (no g_e terms).

STATUS: EXPERIMENTAL.  The Chib estimate is self-consistent (it does not depend on the point
at which the ordinate is evaluated, and is stable across seeds) and agrees with the analytic
cold value for well-specified models (|difference| < 1 log-unit in the tests), but for models
that restrict a coefficient with a real effect (gamma_j = 0) it disagrees strongly with the
cold analytic value, with BIC reasoning and with the hot chain's own visit frequencies, so
``convergence_hot`` did NOT reproduce the paper's reported correlation (> 0.86) on the BD data
(about 0 with 25,000 iterations).  It is not yet known whether this is a defect of this port or a
property of the GAUSS routine.  Do not use it to claim convergence; compare several chains
instead (see the README).

Cost: every model needs its own Gibbs run (about 1-3 seconds for 5000 iterations); use
``max_models`` / ``n_top`` / ``n_gibbs`` to trade accuracy for time.
"""

from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np
from scipy.special import logsumexp

from .diagnostics import _analytic_lml, neighbourhood
from .hot import calc_some_qu, draw_parameters, draw_pi00, efmain
from .likelihood import Context, bayes_calcu, bayes_full, johan3, todas_exo
from .model import ModelState, adapt_data


def chib_log_post_pi(st: ModelState, ad, Q: Dict, pi_star: np.ndarray, ctx: Context, rng,
                     n_gibbs: int = 5000, discard: int = 99) -> float:
    """Chib estimate of ln p(pi00* | y, model) (GAUSS ``Getpost1``)."""
    ccv4 = st.v4[ad.losdos]
    pi00 = pi_star.copy()
    ords = np.empty(n_gibbs)
    for i in range(n_gibbs):
        E = efmain(Q, pi00, ccv4, ctx)
        _, sigma, _, _ = draw_parameters(Q, E, ccv4, pi00, ctx, rng, need_pix=False)
        _, pi00, ords[i] = draw_pi00(Q, ccv4, sigma, ctx, rng, pi_star=pi_star, ge_terms=False)
    ords = ords[discard:]
    return float(logsumexp(ords) - np.log(len(ords)))


def evaluate_chib(st: ModelState, sampler, ctx: Context, rng, n_gibbs: int = 5000) -> float:
    """Log marginal likelihood of a model with the Chib estimate of the pi00 term."""
    ad = adapt_data(sampler.mom, sampler.k1, sampler.K, sampler.m, st)
    n_exo = int((1 - st.exogi).sum())
    if st.exogi.sum() == 0:
        marg = todas_exo(st.v1, ad.v2, ad.v3, ad, ctx)
    else:
        m = ad.m
        n_inst = int((ad.v2 * ad.v3).sum())
        la, redusig, _ = johan3(st.v1, ad.v2, ad.v3, ad, ctx, m, ctx.N + m + 1 + n_inst + m)
        pi_star = la[-n_inst:, 1:m].T
        Q = calc_some_qu(st, ad, ctx)
        post1 = chib_log_post_pi(st, ad, Q, pi_star, ctx, rng, n_gibbs)
        marg = bayes_calcu(st.v1, ad.v2, ad.v3, st.v4[ad.losdos], pi_star,
                           redusig[1:, 1:] * ctx.N, m, ad, ctx, post_pi=post1)
    if n_exo > 0:
        marg += bayes_full(st.v1, st.v2, ad.losunos, ctx)
    return float(marg)


def _fixed_ctx(results: dict) -> Context:
    """Context with g, g_e at their posterior medians (random-g runs) -- GAUSS readme."""
    sampler = results["sampler"]
    ctx = sampler.ctx
    if sampler.random_g:
        gd = results["g_draws"]
        return Context(ctx.mom, ctx.k1, ctx.K, ctx.m, float(np.median(gd[:, 0])),
                       float(np.median(gd[:, 1])), ctx.grodney, steel=ctx.steel)
    return ctx


def _hot_models(results: dict, burn_hot: int = 0):
    arr = np.hstack([results[f"{k}_hot"] for k in ("v1", "v2", "v3", "v4", "exogi")]).astype(np.int8)
    arr = arr[burn_hot:]
    if not len(arr):
        raise ValueError("No hot-chain draws: run with chain='hotcold' and a long enough chain")
    uniq, counts = np.unique(arr, axis=0, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    return uniq[order], counts[order] / counts.sum()


def convergence_hot(results: dict, n_gibbs: int = 5000, max_models: Optional[int] = None,
                    burn_hot: int = 0, seed: int = 0, verbose: bool = False) -> Dict:
    """
    Correlation between the MCMC visit frequencies of the hot-visited models and their
    analytical probabilities (``Converg_Hot``).  ``max_models`` keeps only the most visited
    models (the GAUSS program uses all of them).
    """
    sampler = results["sampler"]
    ctx = _fixed_ctx(results)
    models, freq = _hot_models(results, burn_hot)
    if max_models is not None:
        models, freq = models[:max_models], freq[:max_models]
        freq = freq / freq.sum() if False else freq          # keep absolute frequencies
    rng = np.random.default_rng(seed)
    k1, K, m1 = sampler.k1, sampler.K, sampler.m - 1
    bayes = np.empty(len(models))
    t0 = time.time()
    for i, row in enumerate(models):
        bayes[i] = evaluate_chib(ModelState.from_vector(row.astype(int), k1, K, m1), sampler,
                                 ctx, rng, n_gibbs)
        if verbose and (i + 1) % max(len(models) // 10, 1) == 0:
            print(f"[converg_hot] {i + 1}/{len(models)} models  ({time.time() - t0:.0f}s)")
    probs = np.exp(bayes - logsumexp(bayes))
    corr = float(np.corrcoef(freq, probs)[0, 1]) if len(models) > 2 else np.nan
    return {"correlation": corr, "n_models_visited": len(models), "mcmc_prob": freq,
            "analytic_prob": probs, "models": models}


def total_visited_probability_hot(results: dict, n_gibbs: int = 5000, n_top: int = 1000,
                                  max_changes: int = 3, maxnum: int = 20_000,
                                  burn_hot: int = 0, seed: int = 0, verbose: bool = False) -> Dict:
    """
    Pr(B)/Pr(A) for the hot chain (``Total_Prob_Hot``): B = hot-visited models; A = B plus
    the ``n_top`` best (by the cold analytic probability) models of the neighbourhood of the
    best cold model.
    """
    sampler = results["sampler"]
    ctx = _fixed_ctx(results)
    k1, K, m1 = sampler.k1, sampler.K, sampler.m - 1
    # cold part: neighbourhood of the best cold model + cold-visited models, top n_top
    cold_f = _analytic_lml(results)
    best = np.frombuffer(max(results["visits"], key=results["visits"].get), dtype=np.int8).astype(int)
    cand = neighbourhood(sampler, best, max_changes, maxnum, seed)
    for k in results["visits"]:
        cand.setdefault(k, ModelState.from_vector(np.frombuffer(k, dtype=np.int8).astype(int), k1, K, m1))
    scored = sorted(((cold_f(st), k) for k, st in cand.items()), key=lambda t: -t[0])[:n_top]
    A = {k: cand[k] for _, k in scored}
    models, _ = _hot_models(results, burn_hot)
    B_keys = set()
    for row in models:
        st = ModelState.from_vector(row.astype(int), k1, K, m1)
        A.setdefault(st.key(), st)
        B_keys.add(st.key())
    rng = np.random.default_rng(seed)
    keys = list(A)
    bayes = np.empty(len(keys))
    t0 = time.time()
    for i, k in enumerate(keys):
        st = A[k]
        ok = (st.v2 * st.v3).sum() >= sampler.m - 1 and (st.v3 * (1 - st.v2)).sum() == 0
        bayes[i] = evaluate_chib(st, sampler, ctx, rng, n_gibbs) if ok else -1_000_000.0
        if verbose and (i + 1) % max(len(keys) // 10, 1) == 0:
            print(f"[total_prob_hot] {i + 1}/{len(keys)} models  ({time.time() - t0:.0f}s)")
    probs = np.exp(bayes - bayes.max() + 200)
    probs /= probs.sum()
    in_B = np.array([k in B_keys for k in keys])
    return {"pr_B_over_pr_A": float(probs[in_B].sum() / probs.sum()), "n_models_A": len(keys),
            "n_models_B": int(in_B.sum())}
