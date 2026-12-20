"""
Configuration for the BMA-IV sampler (León-González & Montolio 2015 /
Koop, León-González & Strachan 2012).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np


@dataclass
class BMAIVConfig:
    """
    Data (GAUSS layout)
    -------------------
    Column 0 is the country id; afterwards [y1, y2 (endogenous; the last one is
    initial log GDP), z1 (exogenous, never instruments), z2 (potential
    instruments)].  Pass ``data_path`` (whitespace/CSV, no header) or ``data``.

    ``instrument_mode``
        ``"one_lag"``  one lag of each y2 (and initial GDP in levels) is added
                       to the instruments, as in the ``one_Lag_as_Instrument``
                       programs (countries need T >= 3).
        ``"provided"`` use only the instruments in the file (GMM-style programs,
                       countries need T >= 2).
    """

    data_path: Optional[str] = None
    data: Optional[np.ndarray] = None
    n_obs_raw: Optional[int] = None            # sanity check only

    n_cols_raw: int = 23
    m: int = 6                  # endogenous system incl. y1 and initial GDP
    k1: int = 9                 # |z1|
    k2_base: int = 7            # |z2| in the file (before lags are added)

    y_cols: Sequence[int] = field(default_factory=lambda: [0, 1, 2, 3, 4, 5])
    z1_cols: Sequence[int] = field(default_factory=lambda: [6, 7, 8, 9, 10, 11, 12, 13, 14])
    z2_cols: Sequence[int] = field(default_factory=lambda: [15, 16, 17, 18, 19, 20, 21])
    time_dummies: Sequence[int] = field(default_factory=lambda: [5, 6, 7, 8])  # positions in z1
    instrument_mode: str = "one_lag"
    instrument_names: Optional[Sequence[str]] = None   # labels for all k2 instruments (optional)

    # restrictions R1-R3 of the paper
    force_gdp_endogenous: bool = True       # R1
    force_gdp_included: bool = True         # R2
    force_time_dummies: bool = True         # R3

    # sampler
    n_iter: int = 50_000
    burn: int = 5_000
    potencia: float = 1.0       # g = g_e = N ** potencia (starting value if g is random)
    model_prior: str = "flat"   # "flat" (returns3_5_Rodney_new) | "beta_binomial" (returns_Steel)
    g_prior: str = "fixed"      # "fixed" (Rodney) | "beta" (Steel: Beta(c*N, c) prior on g/(1+g))
    super_c: float = 0.01       # c of the beta prior on g
    super_c_ex: float = 0.01    # c of the beta prior on g_e
    thin_coefficients: int = 1  # draw gamma/beta every k-th stored iteration
    chain: str = "cold"         # "cold" (analytic chain only) | "hotcold" (full sampler of the paper)
    delta_star: float = 0.30    # prob. of a hot<->cold switch attempt (GAUSS deltastar)
    gamma_star: float = 0.50    # cumulative prob. of a model move in the hot state (gamastar)
    prior_hot1: Optional[float] = None   # log prior odds of the hot state (None: GAUSS default)
    prior_cold: Optional[float] = None
    seed: Optional[int] = 42
    verbose: bool = True
    store_gamma: bool = True    # draw gamma (structural coefficients) each iteration

    # kept for backward compatibility with the earlier Python port; unused
    # (the hot chain is not part of this release)
    save_draws: bool = False
    results_dir: str = "bma_iv_results"

    def __post_init__(self):
        if self.data is None and self.data_path is None:
            raise ValueError("Provide either `data_path` or `data`")
        if self.data is not None:
            if hasattr(self.data, "to_numpy"):
                self.data = self.data.to_numpy()
            self.data = np.asarray(self.data, dtype=float)
        if self.model_prior not in ("flat", "beta_binomial"):
            raise ValueError("model_prior must be 'flat' or 'beta_binomial'")
        if self.chain not in ("cold", "hotcold"):
            raise ValueError("chain must be 'cold' or 'hotcold'")
        if self.g_prior not in ("fixed", "beta"):
            raise ValueError("g_prior must be 'fixed' or 'beta'")
        if self.instrument_mode not in ("one_lag", "provided"):
            raise ValueError("instrument_mode must be 'one_lag' or 'provided'")
        if self.n_iter <= self.burn:
            raise ValueError("n_iter must be larger than burn")
        self.y_cols = list(self.y_cols)
        self.z1_cols = list(self.z1_cols)
        self.z2_cols = list(self.z2_cols)
        self.time_dummies = list(self.time_dummies)
        if len(self.y_cols) != self.m or len(self.z1_cols) != self.k1 \
                or len(self.z2_cols) != self.k2_base:
            raise ValueError("y_cols/z1_cols/z2_cols lengths must match m, k1, k2_base")
        # number of potential instruments after the lags are created
        self.k2 = self.k2_base + (self.m - 1 if self.instrument_mode == "one_lag" else 0)
