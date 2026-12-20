"""
Configuration for the panel BMA methods (BACE-SDM, BMA-FLS, BAMLE).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence, Union

import numpy as np

ArrayLike = Union[np.ndarray, "pandas.DataFrame"]  # noqa: F821


@dataclass
class BMAConfig:
    """
    User-facing configuration for a BACE-SDM / BMA-FLS / BAMLE run.

    Data layout
    -----------
    The panel must be stacked *unit-major* with a constant ``t`` rows per unit
    (all rows of unit 1, then unit 2, ...).  Supply either ``data_path`` (a
    numeric CSV/whitespace file without header) or ``data`` (a 2-D array or
    DataFrame).

    Parameters
    ----------
    t : int
        Time periods per unit (rows per unit).
    y_col, lag_col : int
        Column of the dependent variable and of its lag.  ``lag_col=None``
        means "no lagged dependent variable" (BACE-SDM and BMA-FLS only;
        BAMLE needs the lag).
    regressor_cols : sequence of int
        Time-varying candidate regressors X.
    z_cols : sequence of int
        Time-invariant candidate regressors Z (used by BAMLE only).
    var_names : sequence of str, optional
        Labels for [lag] + X (+ Z for BAMLE).  Length must match; otherwise
        generic names are used.
    scale_factors : dict {column: divisor}, optional
        Column rescaling applied after cross-sectional demeaning (helps the
        numerical optimiser in BAMLE when columns have very different units).
        ``None`` = no rescaling.  See ``bmakit.panel.presets.SH_SCALE_FACTORS``
        for the scaling the original GAUSS/SH code hard-wired.
    nloop, burnin : int
        MC3 iterations (including burn-in) and burn-in length.
    prior_mean_model_size : float, optional
        Prior expected number of included candidate regressors.
        ``None`` -> half the candidates (BACE/FLS) or 5 (BAMLE).
    random_theta : bool
        ``True`` -> Binomial-Beta prior on the inclusion probability.
        (BAMLE always uses the random-theta prior, as in the paper.)
    bic_nobs : {"nt", "od"}
        Sample size used in the BACE-SDM Schwarz weight  NT^(-k/2) * SSE^(-NT/2).
        ``"nt"`` (default) = N*T, as in Moral-Benito (2012), eq. (11);
        ``"od"`` = N*(T-1), the rows left after orthogonal deviations (what the
        earlier GAUSS-derived code used; it gives systematically lower PIPs for
        mid-probability variables than the published tables).
    init_model : sequence of int, optional
        Indices (within the candidate list) of the variables in the starting
        model.  ``None`` -> empty model (BACE/FLS with lag) or one random
        variable.
    """

    data_path: Optional[Union[str, Path]] = None
    t: Optional[int] = None
    data: Optional[ArrayLike] = None
    skiprows: int = 0

    y_col: int = 0
    lag_col: Optional[int] = 1
    regressor_cols: Sequence[int] = field(default_factory=lambda: [])
    z_cols: Sequence[int] = field(default_factory=lambda: [])
    var_names: Optional[Sequence[str]] = None
    scale_factors: Optional[Dict[int, float]] = None

    nloop: int = 10_000
    burnin: int = 3_000
    prior_mean_model_size: Optional[float] = None
    random_theta: bool = False
    init_model: Optional[Sequence[int]] = None
    bic_nobs: str = "nt"
    seed: Optional[int] = None
    verbose: bool = False

    method: str = "bace_sdm"   # set by the run_* functions

    def __post_init__(self):
        if self.t is None or int(self.t) < 2:
            raise ValueError("`t` (periods per unit) is required and must be >= 2")
        self.t = int(self.t)
        if self.data is None and self.data_path is None:
            raise ValueError("Provide either `data_path` or `data`")
        if self.data_path is not None:
            self.data_path = Path(self.data_path)
        if self.nloop <= self.burnin:
            raise ValueError("nloop must be larger than burnin")
        if self.prior_mean_model_size is not None and self.prior_mean_model_size <= 0:
            raise ValueError("prior_mean_model_size must be positive")
        if self.bic_nobs not in ("nt", "od"):
            raise ValueError("bic_nobs must be 'nt' or 'od'")
        self.regressor_cols = list(self.regressor_cols)
        self.z_cols = list(self.z_cols)
