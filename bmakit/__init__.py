"""
bmakit -- Bayesian model averaging toolkit for panel data
=========================================================

Two families of methods in one package:

``bmakit.panel``   BACE-SDM, BMA-FLS and BAMLE for (dynamic) growth-type panels
``bmakit.iv``      BMA with instrumental variables (cold-chain MC3, orthogonal deviations)

Quick start
-----------
>>> from bmakit import BMAConfig, run_bace_sdm, simulate_growth_panel
>>> sim = simulate_growth_panel(n=60, t=8, kx=6, seed=1)
>>> cfg = BMAConfig(data=sim.data, t=sim.t, lag_col=1,
...                 regressor_cols=sim.x_cols, nloop=4000, burnin=1000, seed=1)
>>> print(run_bace_sdm(cfg).summary())          # doctest: +SKIP

or through the dispatcher  ``bmakit.run("bace" | "fls" | "bamle", cfg)``.
"""

from .panel import (
    BMAConfig, BMAResults, run_bace_sdm, run_bma_fls, run_bamle, prepare_data,
)
from .iv import (  # noqa
    BMAIVConfig, load_and_transform, run_bma_iv, print_summary,
    summarize_policy, policy_dataframe, evaluate_model,
    convergence_cold, total_visited_probability, convergence_hot,
    total_visited_probability_hot, evaluate_chib, gmm_style_data, gmm_style_instruments, bd_gmm_style_array,
)
from .api import (IVSpec, PanelSpec, bma_iv_panel, bma_panel, fit, fit_iv, fit_panel,
                  prepare_iv_long, prepare_long_panel)
from .simulate import (
    simulate_growth_panel, simulate_iv_panel, SimulatedPanel, SimulatedIVPanel,
)

__version__ = "0.7.1"

_PANEL_METHODS = {
    "bace": run_bace_sdm, "bace_sdm": run_bace_sdm,
    "fls": run_bma_fls, "bma_fls": run_bma_fls,
    "bamle": run_bamle,
}


def run(method: str, cfg):
    """
    Single entry point.

    method : "bace" | "fls" | "bamle" -> ``cfg`` is a :class:`BMAConfig`
             "iv"                      -> ``cfg`` is a :class:`BMAIVConfig`
    """
    m = method.lower()
    if m == "iv":
        return run_bma_iv(cfg)
    if m not in _PANEL_METHODS:
        raise ValueError(f"Unknown method {method!r}; use one of "
                         f"{sorted(set(_PANEL_METHODS) | {'iv'})}")
    return _PANEL_METHODS[m](cfg)


__all__ = [
    "PanelSpec", "bma_panel", "fit_panel", "prepare_long_panel", "IVSpec", "bma_iv_panel",
    "fit_iv", "fit", "prepare_iv_long",
    "BMAConfig", "BMAResults", "run_bace_sdm", "run_bma_fls", "run_bamle",
    "prepare_data", "BMAIVConfig", "load_and_transform", "run_bma_iv",
    "print_summary", "summarize_policy", "policy_dataframe", "evaluate_model",
    "convergence_cold", "total_visited_probability", "convergence_hot",
    "total_visited_probability_hot", "evaluate_chib", "gmm_style_data",
    "gmm_style_instruments", "bd_gmm_style_array",
    "simulate_growth_panel", "simulate_iv_panel", "SimulatedPanel",
    "SimulatedIVPanel", "run", "__version__",
]
