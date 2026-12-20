"""
Results container shared by all panel BMA methods.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class BMAResults:
    post_prob: np.ndarray
    post_mean_cond: np.ndarray
    post_std_cond: np.ndarray
    tstat_cond: np.ndarray
    post_mean_uncond: np.ndarray
    post_std_uncond: np.ndarray
    tstat_uncond: np.ndarray
    prior_mean_size: float
    post_mean_size: float
    var_names: List[str]
    n_iterations: int
    burnin: int
    method: str
    random_theta: bool
    acceptance_rate: Optional[float] = None
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    def summary(self, conditional: bool = True) -> str:
        lines = []
        if self.meta:
            m = self.meta
            lines += [f"Units / periods : {m.get('n_units')} / {m.get('t')}  "
                      f"(N*T = {m.get('n_obs')} observations)"]
            if m.get("rows_dropped_missing"):
                lines += [f"Dropped rows    : {m['rows_dropped_missing']} (missing values, incl. the first period lost to the lag)"]
            if m.get("units_dropped"):
                lines += [f"Dropped units   : {len(m['units_dropped'])} (unbalanced)"]
        lines += [
            f"Method          : {self.method.upper()}",
            f"Theta prior     : {'random (Beta)' if self.random_theta else 'fixed'}",
            f"Iterations      : {self.n_iterations}  (burn-in {self.burnin})",
            f"Prior mean size : {self.prior_mean_size:.2f}",
            f"Post. mean size : {self.post_mean_size:.2f}",
        ]
        if self.acceptance_rate is not None:
            lines.append(f"Acceptance rate : {self.acceptance_rate:.3f}")
        lines.append("")
        header = (f"{'varname':<18} {'postprob':>9} {'postmean':>11} "
                  f"{'poststd':>11} {'tstat':>9}")
        lines.append(header)
        lines.append("-" * len(header))
        mean = self.post_mean_cond if conditional else self.post_mean_uncond
        std = self.post_std_cond if conditional else self.post_std_uncond
        tstat = self.tstat_cond if conditional else self.tstat_uncond
        for i, name in enumerate(self.var_names):
            lines.append(
                f"{name:<18} {self.post_prob[i]:9.3f} "
                f"{mean[i]:11.4f} {std[i]:11.4f} {tstat[i]:9.3f}"
            )
        return "\n".join(lines)

    __str__ = summary

    def to_dataframe(self):
        import pandas as pd
        return pd.DataFrame({
            "varname": self.var_names,
            "post_prob": self.post_prob,
            "mean_cond": self.post_mean_cond,
            "std_cond": self.post_std_cond,
            "tstat_cond": self.tstat_cond,
            "mean_uncond": self.post_mean_uncond,
            "std_uncond": self.post_std_uncond,
            "tstat_uncond": self.tstat_uncond,
        }).set_index("varname")

    def top(self, n: int = 5):
        """The ``n`` variables with the highest posterior inclusion probability."""
        df = self.to_dataframe().sort_values("post_prob", ascending=False)
        return df.head(n)

    def plot_pip(self, ax=None, threshold: Optional[float] = 0.5, title: Optional[str] = None):
        """Horizontal bar chart of posterior inclusion probabilities."""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 0.35 * len(self.var_names) + 1))
        order = np.argsort(self.post_prob)
        ax.barh(np.array(self.var_names)[order], self.post_prob[order], color="#3b6ea5")
        if threshold is not None:
            ax.axvline(threshold, color="crimson", ls="--", lw=1)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Posterior inclusion probability")
        ax.set_title(title or f"{self.method.upper()} ({'random' if self.random_theta else 'fixed'} theta)")
        return ax


def finalize_results(
    *, mod_count, bet_sum, var_sum, size_sum, accepted, cfg, names,
    prior_mean_size, random_theta,
) -> BMAResults:
    """Turn the MC3 accumulators (post burn-in) into a :class:`BMAResults`."""
    n_eff = max(cfg.nloop - cfg.burnin, 1)
    post_prob = mod_count / n_eff
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_c = np.where(mod_count > 0, bet_sum / mod_count, 0.0)
        var_c = np.where(mod_count > 0, var_sum / mod_count - mean_c ** 2, 0.0)
        std_c = np.sqrt(np.maximum(var_c, 0.0))
        t_c = np.where(std_c > 0, mean_c / std_c, 0.0)
        mean_u = bet_sum / n_eff
        var_u = var_sum / n_eff - mean_u ** 2
        std_u = np.sqrt(np.maximum(var_u, 0.0))
        t_u = np.where(std_u > 0, mean_u / std_u, 0.0)
    return BMAResults(
        post_prob=post_prob,
        post_mean_cond=mean_c, post_std_cond=std_c, tstat_cond=t_c,
        post_mean_uncond=mean_u, post_std_uncond=std_u, tstat_uncond=t_u,
        prior_mean_size=float(prior_mean_size),
        post_mean_size=float(size_sum / n_eff),
        var_names=list(names),
        n_iterations=cfg.nloop, burnin=cfg.burnin,
        method=cfg.method, random_theta=bool(random_theta),
        acceptance_rate=accepted / max(cfg.nloop, 1),
    )


def make_names(cfg, k: int, kinds: List[str]) -> List[str]:
    """
    Variable labels.  ``kinds`` is a list of generic prefixes describing each
    of the ``k`` columns (e.g. ``["y_lag", "x1", "x2", ..., "z1", ...]``).
    """
    if cfg.var_names is not None and len(cfg.var_names) == k:
        return list(cfg.var_names)
    if cfg.var_names is not None:
        import warnings
        warnings.warn(
            f"var_names has {len(cfg.var_names)} entries but {k} are needed; "
            "using generic names instead.", stacklevel=3)
    return list(kinds)
