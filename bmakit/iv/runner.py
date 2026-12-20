"""
High-level API for BMA-IV.
"""

from __future__ import annotations

import numpy as np

from .config import BMAIVConfig
from .data import _read_raw, load_and_transform
from .diagnostics import convergence_cold, total_visited_probability
from .policy import summarize_policy
from .sampler import ColdSampler
from .hotcold import HotColdSampler


def _policy_stats(cfg: BMAIVConfig) -> dict:
    """Means / medians of aid and policy in the raw data (for the policy summary)."""
    raw = _read_raw(cfg)[:, 1:]
    aid = raw[:, cfg.y_cols[1]]
    pol = raw[:, cfg.z1_cols[3]] if len(cfg.z1_cols) > 3 else np.zeros(len(aid))
    aid2 = raw[:, cfg.y_cols[4]] if len(cfg.y_cols) > 4 else aid ** 2
    return {"aid_mean": float(aid.mean()), "policy_mean": float(pol.mean()),
            "aid_median": float(np.median(aid)), "policy_median": float(np.median(pol)),
            "aid2_mean": float(aid2.mean())}


def run_bma_iv(cfg: BMAIVConfig, diagnostics: bool = False) -> dict:
    """
    Run the cold-chain BMA-IV sampler.

    Returns a dict with ``pip_{v1,v2,v3,v4,exogi}_cold`` (inclusion
    probabilities), ``gamma_cold`` (coefficient draws), ``visits`` / ``cache``
    (visited models and their log marginal likelihoods), ``policy_stats`` and
    ``sampler``.  With ``diagnostics=True`` the Converg_Cold / Total_Prob_Cold
    checks are added under ``diagnostics``.
    """
    if cfg.verbose:
        print("=" * 60)
        print(f"BMA-IV  ({'hot + cold chain' if cfg.chain == 'hotcold' else 'cold chain'}, León-González & Montolio 2015)")
        print("=" * 60)
        print(f"data   : {cfg.data_path if cfg.data is None else '<in-memory array>'}")
        print(f"m / k1 / k2 = {cfg.m} / {cfg.k1} / {cfg.k2}   mode: {cfg.instrument_mode}")
        print(f"n_iter : {cfg.n_iter}   burn : {cfg.burn}   potencia : {cfg.potencia}")
    y, z1, z2, meta = load_and_transform(cfg)
    sampler = (HotColdSampler if cfg.chain == "hotcold" else ColdSampler)(cfg, y, z1, z2)
    results = sampler.run()
    results["meta"] = meta
    results["config"] = cfg
    results["sampler"] = sampler
    results["policy_stats"] = _policy_stats(cfg)
    if diagnostics and cfg.chain == "hotcold":
        # hot-chain diagnostics (Chib's method in GAUSS) are not implemented; report the cold ones
        pass
    if diagnostics:
        cc = convergence_cold(results)
        tp = total_visited_probability(sampler, results)
        results["diagnostics"] = {**{k: v for k, v in cc.items()
                                     if k in ("correlation", "n_models_visited")}, **tp}
        if cfg.verbose:
            d = results["diagnostics"]
            print(f"\n[converg] correlation MCMC vs analytic probabilities: {d['correlation']:.4f}"
                  f"  ({d['n_models_visited']} visited models)")
            print(f"[converg] estimated total visited probability Pr(B)/Pr(A): "
                  f"{d['pr_B_over_pr_A']:.4f}")
    if cfg.verbose:
        print(summarize_policy(results))
    return results


def print_summary(results: dict, **kw):
    print(summarize_policy(results, **kw))


def evaluate_model(cfg: BMAIVConfig, model=None) -> float:
    """
    Log marginal likelihood (cold model) of one specific model -- the quantity
    returned by the GAUSS procedure ``evaluate``.  Use it to compare against a
    GAUSS run for the same data and model.

    ``model`` is a dict with 0/1 vectors ``v1`` (k1), ``v2``, ``v3`` (k2),
    ``v4`` and ``exogi`` (m-1); missing entries default to "everything in,
    everything endogenous".
    """
    from .model import ModelState
    y, z1, z2, _ = load_and_transform(cfg)
    sampler = ColdSampler(cfg, y, z1, z2)
    model = model or {}
    st = ModelState(
        np.asarray(model.get("v1", np.ones(cfg.k1)), float),
        np.asarray(model.get("v2", np.ones(cfg.k2)), float),
        np.asarray(model.get("v3", np.ones(cfg.k2)), float),
        np.asarray(model.get("v4", np.ones(cfg.m - 1)), float),
        np.asarray(model.get("exogi", np.ones(cfg.m - 1)), float))
    return sampler.lml(st)
