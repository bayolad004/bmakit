"""
bmakit.iv -- Bayesian model averaging with instrumental variables for dynamic
panels (forward orthogonal deviations, lagged instruments, cold-chain MC3).

Port of the GAUSS programs of León-González & Montolio (2015), which build on
Koop, León-González & Strachan (2012).
"""

from .config import BMAIVConfig
from .data import load_and_transform, orth_trans
from .diag_hot import convergence_hot, evaluate_chib, total_visited_probability_hot
from .diagnostics import convergence_cold, total_visited_probability
from .gmm import BD_Z2_NAMES, bd_gmm_style_array, gmm_style_data, gmm_style_instruments
from .policy import marginal_impacts, policy_dataframe, policy_effects, summarize_policy
from .runner import evaluate_model, print_summary, run_bma_iv

__all__ = [
    "BMAIVConfig", "load_and_transform", "orth_trans", "run_bma_iv", "print_summary",
    "gmm_style_data", "gmm_style_instruments", "bd_gmm_style_array", "summarize_policy", "policy_dataframe", "policy_effects", "marginal_impacts",
    "convergence_cold", "total_visited_probability", "convergence_hot",
    "total_visited_probability_hot", "evaluate_chib", "evaluate_model",
]
