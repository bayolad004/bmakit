"""
Simulated data for demos and tests.

Two generators are provided:

* :func:`simulate_growth_panel` -- dynamic panel with a lagged dependent
  variable, time-varying regressors X and time-invariant regressors Z.
  Layout is unit-major (all T rows of unit 1, then unit 2, ...), exactly the
  layout expected by :mod:`bmakit.panel`:

      column 0            y
      column 1            lagged y
      columns 2..2+kx-1   X  (time-varying candidates)
      next kz columns     Z  (time-invariant candidates)

* :func:`simulate_iv_panel` -- an aid-effectiveness style panel in the exact
  23-column layout used by :mod:`bmakit.iv` (CountryID + 22 variables), with
  endogenous aid variables driven by valid instruments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Growth-type panel (BACE-SDM / BMA-FLS / BAMLE)
# ---------------------------------------------------------------------------

@dataclass
class SimulatedPanel:
    """Container returned by :func:`simulate_growth_panel`."""

    data: np.ndarray                    # (n*t, 2 + kx + kz)
    n: int
    t: int
    kx: int
    kz: int
    var_names: List[str]                # lag + X + Z (length 1 + kx + kz)
    true_coefs: Dict[str, float]        # non-zero true coefficients
    y_col: int = 0
    lag_col: int = 1
    x_cols: List[int] = field(default_factory=list)
    z_cols: List[int] = field(default_factory=list)

    def to_csv(self, path: str) -> None:
        np.savetxt(path, self.data, delimiter=",")


def simulate_growth_panel(
    n: int = 60,
    t: int = 8,
    kx: int = 8,
    kz: int = 4,
    alpha: float = 0.5,
    beta: Optional[Dict[int, float]] = None,
    gamma: Optional[Dict[int, float]] = None,
    sigma_e: float = 1.0,
    sigma_eta: float = 0.5,
    mundlak: float = 0.3,
    seed: Optional[int] = 123,
) -> SimulatedPanel:
    """
    Simulate  y_it = alpha*y_i,t-1 + x_it'beta + z_i'gamma + eta_i + e_it.

    Parameters
    ----------
    beta, gamma : dict {index: value}
        Non-zero coefficients (0-based index within X, respectively Z).
        Defaults: X0=0.8, X2=-0.6, X5=0.4 and Z1=0.7 (when available).
    mundlak : float
        Strength of the correlation between the unit effect eta_i and the unit
        mean of the first regressor (fixed effects are *not* ignorable).
    """
    rng = np.random.default_rng(seed)
    if beta is None:
        beta = {i: v for i, v in {0: 0.8, 2: -0.6, 5: 0.4}.items() if i < kx}
    if gamma is None:
        gamma = {i: v for i, v in {1: 0.7}.items() if i < kz}

    # regressors (AR(1) within unit so they are persistent, like real data)
    X = np.zeros((n, t, kx))
    X[:, 0, :] = rng.normal(size=(n, kx))
    for s in range(1, t):
        X[:, s, :] = 0.6 * X[:, s - 1, :] + rng.normal(scale=0.8, size=(n, kx))
    Z = rng.normal(size=(n, kz))

    bvec = np.zeros(kx)
    for j, v in beta.items():
        bvec[j] = v
    gvec = np.zeros(kz)
    for j, v in gamma.items():
        gvec[j] = v

    eta = mundlak * X[:, :, 0].mean(axis=1) + rng.normal(scale=sigma_eta, size=n)

    # y_0 drawn from a rough stationary distribution
    y = np.zeros((n, t + 1))
    y[:, 0] = rng.normal(scale=1.0, size=n) + eta / max(1 - alpha, 0.2)
    for s in range(1, t + 1):
        y[:, s] = (alpha * y[:, s - 1] + X[:, s - 1, :] @ bvec + Z @ gvec
                   + eta + rng.normal(scale=sigma_e, size=n))

    rows = []
    for i in range(n):
        for s in range(t):
            rows.append(np.concatenate([[y[i, s + 1], y[i, s]], X[i, s, :], Z[i, :]]))
    data = np.asarray(rows)

    x_names = [f"x{j + 1}" for j in range(kx)]
    z_names = [f"z{j + 1}" for j in range(kz)]
    names = ["y_lag"] + x_names + z_names
    true = {"y_lag": alpha}
    true.update({x_names[j]: v for j, v in beta.items()})
    true.update({z_names[j]: v for j, v in gamma.items()})

    return SimulatedPanel(
        data=data, n=n, t=t, kx=kx, kz=kz, var_names=names, true_coefs=true,
        x_cols=list(range(2, 2 + kx)),
        z_cols=list(range(2 + kx, 2 + kx + kz)),
    )


# ---------------------------------------------------------------------------
# Aid-effectiveness style panel (BMA-IV)
# ---------------------------------------------------------------------------

IV_COLUMN_NAMES = [
    "CountryID",
    "gdpg", "eda", "polaid", "aid2pol", "eda2", "gdp",          # y block (6)
    "assas", "m21", "eth_a", "pol", "pol2",                     # z1 (9) ...
    "dum4", "dum5", "dum6", "dum7",
    "lpop", "arms1", "polarms", "polpop", "polpop2",            # z2 (7)
    "polgdp", "polgdp2",
]


@dataclass
class SimulatedIVPanel:
    data: np.ndarray                  # (n*t, 23) with CountryID in column 0
    n: int
    t: int
    column_names: List[str]
    true_coefs: Dict[str, float]
    relevant_instruments: List[str]

    def to_txt(self, path: str) -> None:
        """Whitespace-separated text file as used by the original GAUSS code."""
        np.savetxt(path, self.data, fmt="%.8g")


def simulate_iv_panel(
    n: int = 60,
    t: int = 7,
    seed: Optional[int] = 7,
    aid_effect: float = 0.35,
    polaid_effect: float = 0.25,
    aid2pol_effect: float = 0.0,
    eda2_effect: float = 0.0,
    endogeneity: float = 1.0,
) -> SimulatedIVPanel:
    """
    Simulate a panel in the 23-column layout of the original ``BD_DH_ELR`` data
    (CountryID + 22 variables), with a *linear Gaussian* IV system.

    The four endogenous aid columns (``eda``, ``polaid``, ``aid2pol``, ``eda2``)
    are generated from their own linear reduced forms -- the economic
    interactions (``polaid = eda * pol`` ...) are deliberately **not** imposed,
    because the model's Gaussian likelihood cannot represent polynomial
    endogenous terms.  All four share a common shock with the growth equation
    (strength ``endogeneity``), so OLS is biased and instruments are needed.

    Relevant instruments (columns of z2): ``lpop``, ``arms1`` -> eda;
    ``polarms``, ``polpop`` -> polaid; ``polpop2`` -> aid2pol; ``polgdp2`` ->
    eda2.  ``polgdp`` is pure noise.  Initial GDP is persistent so its own level
    is a valid instrument.  ``dum4``-``dum7`` are period dummies (``t >= 7``).
    """
    if t < 7:
        raise ValueError("t must be >= 7 so that dum4..dum7 are non-degenerate")
    rng = np.random.default_rng(seed)

    ids = np.repeat(np.arange(1, n + 1), t)
    N = n * t
    period = np.tile(np.arange(1, t + 1), n)

    # exogenous controls (z1)
    assas = rng.normal(size=N)
    m21 = rng.normal(size=N)
    eth_a = np.repeat(rng.normal(size=n), t) * assas
    pol = rng.normal(size=N)
    pol2 = pol ** 2
    dums = np.column_stack([(period == p).astype(float) for p in (4, 5, 6, 7)])

    # instruments (z2), predetermined / exogenous
    lpop = np.repeat(rng.normal(size=n), t) + 0.3 * rng.normal(size=N)
    arms1, polarms, polpop, polpop2, polgdp, polgdp2 = rng.normal(size=(6, N))

    common = rng.normal(size=N)
    e = lambda: 0.3 * rng.normal(size=N)
    eda = 1.2 * lpop + 1.0 * arms1 + endogeneity * common + e()
    polaid = 1.2 * polarms + 1.0 * polpop + endogeneity * common + e()
    aid2pol = 1.2 * polpop2 + endogeneity * common + e()
    eda2 = 1.2 * polgdp2 + endogeneity * common + e()

    # beginning-of-period log GDP: country level + persistent (AR(1)) deviation
    dev = np.zeros((n, t))
    dev[:, 0] = rng.normal(scale=1.0, size=n)
    for s_ in range(1, t):
        dev[:, s_] = 0.7 * dev[:, s_ - 1] + rng.normal(scale=0.3, size=n)
    gdp = np.repeat(rng.normal(loc=7.0, scale=0.3, size=n), t) + dev.ravel()

    growth = (aid_effect * eda + polaid_effect * polaid + aid2pol_effect * aid2pol
              + eda2_effect * eda2 - 0.15 * (gdp - 7.0) + 0.3 * assas + 0.2 * pol
              + endogeneity * common + rng.normal(scale=0.8, size=N)
              + np.repeat(rng.normal(scale=0.3, size=n), t))

    z2 = np.column_stack([lpop, arms1, polarms, polpop, polpop2, polgdp, polgdp2])
    data = np.column_stack([
        ids, growth, eda, polaid, aid2pol, eda2, gdp,
        assas, m21, eth_a, pol, pol2, dums, z2,
    ])
    true = {"eda": aid_effect, "polaid": polaid_effect, "aid2pol": aid2pol_effect,
            "eda2": eda2_effect, "assas": 0.3, "pol": 0.2}
    return SimulatedIVPanel(
        data=data, n=n, t=t, column_names=list(IV_COLUMN_NAMES), true_coefs=true,
        relevant_instruments=["lpop", "arms1", "polarms", "polpop", "polpop2", "polgdp2"],
    )
