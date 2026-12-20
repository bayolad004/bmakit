"""
Convergence diagnostics for the cold chain (GAUSS ``Converg_Cold`` and
``Total_Prob_Cold``).

* :func:`convergence_cold` -- correlation between the MCMC visit frequencies of
  the visited models and their "analytical" probabilities (the marginal
  likelihoods renormalised over the visited set).  High (close to 1) = good.
* :func:`total_visited_probability` -- estimate of Pr(B)/Pr(A), where B is the
  set of visited models and A = B + the neighbourhood of the best model
  (models obtained by changing 1, 2 or 3 elements of it).  Close to 1 = good.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from .model import ModelState


def _logsumexp(x):
    x = np.asarray(x)
    mx = x.max()
    return mx + np.log(np.exp(x - mx).sum())


def _analytic_lml(results: dict):
    """
    Function state -> log marginal likelihood used for the "analytical"
    probabilities.  Fixed-g runs: the sampler's own (cached) value.  Random-g
    runs: g and g_e fixed at their posterior medians and a flat model prior,
    as in the GAUSS convergence programs (readme, section 3.1).
    """
    sampler = results["sampler"]
    if not sampler.random_g:
        return sampler.lml
    gd = results["g_draws"]
    g_med, ge_med = float(np.median(gd[:, 0])), float(np.median(gd[:, 1]))
    memo = {}

    def f(st):
        k = st.key()
        if k not in memo:
            memo[k] = sampler.lml(st, g_med, ge_med)
        return memo[k]
    return f


def convergence_cold(results: dict) -> Dict:
    visits = results["visits"]
    f = _analytic_lml(results)
    keys = list(visits)
    sampler = results["sampler"]
    cache = {k: f(ModelState.from_vector(np.frombuffer(k, dtype=np.int8).astype(int),
                                         sampler.k1, sampler.K, sampler.m - 1)) for k in keys}
    freq = np.array([visits[k] for k in keys], dtype=float)
    freq /= freq.sum()
    lml = np.array([cache[k] for k in keys])
    probs = np.exp(lml - _logsumexp(lml))
    order = np.argsort(-freq)
    corr = float(np.corrcoef(freq, probs)[0, 1]) if len(keys) > 2 else np.nan
    return {"correlation": corr, "n_models_visited": len(keys),
            "keys_sorted": [keys[i] for i in order],
            "mcmc_prob": freq[order], "analytic_prob": probs[order]}


def neighbourhood(sampler, best: np.ndarray, max_changes: int = 3, maxnum: int = 20_000,
                  seed: int = 0) -> Dict[bytes, ModelState]:
    """Valid models obtained by changing 1..max_changes elements of ``best`` (a random
    sample of ``maxnum`` of them when the neighbourhood is larger)."""
    from itertools import combinations
    from math import comb
    k1, K, m1 = sampler.k1, sampler.K, sampler.m - 1
    vec_len = len(best)
    rng = np.random.default_rng(seed)
    n_space = sum(comb(vec_len, c) for c in range(1, max_changes + 1))
    if n_space <= maxnum:
        subsets = (idx for c in range(1, max_changes + 1)
                   for idx in combinations(range(vec_len), c))
    else:
        def _sample():
            for _ in range(maxnum):
                c = rng.integers(1, max_changes + 1)
                yield tuple(rng.choice(vec_len, size=c, replace=False))
        subsets = _sample()
    cand: Dict[bytes, ModelState] = {}
    for idx in subsets:
        vec = best.copy()
        vec[list(idx)] = 1 - vec[list(idx)]
        st = ModelState.from_vector(vec, k1, K, m1)
        if sampler.valid(st):
            cand[st.key()] = st
    return cand


def total_visited_probability(sampler, results: dict, maxnum: int = 20_000,
                              max_changes: int = 3, seed: int = 0) -> Dict:
    """Pr(B)/Pr(A) with A = B U S, S = neighbourhood of the best visited model."""
    visits = results["visits"]
    best_key = max(visits, key=visits.get)
    k1, K, m1 = sampler.k1, sampler.K, sampler.m - 1
    best = np.frombuffer(best_key, dtype=np.int8).astype(int)
    cand = neighbourhood(sampler, best, max_changes, maxnum, seed)
    f = _analytic_lml(results)
    lml_B = {k: f(ModelState.from_vector(np.frombuffer(k, dtype=np.int8).astype(int), k1, K, m1))
             for k in visits}
    lml_S = {}
    for k, st in cand.items():
        if k not in lml_B:
            lml_S[k] = f(st)
    allv = np.array(list(lml_B.values()) + list(lml_S.values()))
    allv = allv[np.isfinite(allv)]
    log_A = _logsumexp(allv)
    log_B = _logsumexp(np.array(list(lml_B.values())))
    return {"pr_B_over_pr_A": float(np.exp(log_B - log_A)),
            "n_valid_neighbours": len(cand), "n_models_A": len(allv)}
