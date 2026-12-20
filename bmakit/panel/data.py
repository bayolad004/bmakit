"""
Data loading and panel transformations (unit-major stacked panels).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.linalg import cholesky, inv

from .config import BMAConfig


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_raw(cfg: BMAConfig) -> np.ndarray:
    """Return the raw numeric panel as a 2-D float array."""
    if cfg.data is not None:
        data = cfg.data
        if hasattr(data, "to_numpy"):          # pandas DataFrame / Series
            data = data.to_numpy()
        data = np.asarray(data, dtype=float)
    else:
        path = cfg.data_path
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")
        if path.suffix.lower() == ".csv":
            data = np.loadtxt(path, delimiter=",", skiprows=cfg.skiprows)
        else:
            data = np.loadtxt(path, skiprows=cfg.skiprows)
    if data.ndim != 2:
        raise ValueError("Data must be a 2-D array")
    if not np.isfinite(data).all():
        raise ValueError("Data contain NaN/inf: balanced, complete panels are required")
    if data.shape[0] % cfg.t != 0:
        raise ValueError(
            f"Number of rows ({data.shape[0]}) is not divisible by t={cfg.t}: "
            "the panel must be balanced and stacked unit-major.")
    return data


# ---------------------------------------------------------------------------
# Transformations
# ---------------------------------------------------------------------------

def cross_section_demean(raw: np.ndarray, n: int, t: int) -> np.ndarray:
    """
    Subtract, for every period, the cross-sectional mean over units
    (time-effects removal).  Equivalent to  (I - J_n/n (x) I_t) @ raw  but
    without building the (nt x nt) matrix.
    """
    k = raw.shape[1]
    cube = raw.reshape(n, t, k)
    return (cube - cube.mean(axis=0, keepdims=True)).reshape(n * t, k)


def orthogonal_deviation_matrix(t: int) -> np.ndarray:
    """(t-1) x t matrix A with A A' = I and A 1 = 0 (removes unit effects)."""
    D = np.zeros((t - 1, t))
    idx = np.arange(t - 1)
    D[idx, idx] = -1.0
    D[idx, idx + 1] = 1.0
    return cholesky(inv(D @ D.T), lower=False) @ D


def apply_orthogonal_deviations(v: np.ndarray, n: int, t: int) -> np.ndarray:
    """
    Apply the orthogonal-deviation transform unit by unit.
    ``v`` has shape (n*t,) or (n*t, k); output is (n*(t-1),) or (n*(t-1), k).
    """
    A = orthogonal_deviation_matrix(t)
    if v.ndim == 1:
        return (v.reshape(n, t) @ A.T).reshape(n * (t - 1))
    k = v.shape[1]
    out = np.einsum("st,ntk->nsk", A, v.reshape(n, t, k))
    return out.reshape(n * (t - 1), k)


def individual_means(v: np.ndarray, n: int, t: int) -> np.ndarray:
    """Unit means: (n,) for a vector, (n, k) for a matrix."""
    if v.ndim == 1:
        return v.reshape(n, t).mean(axis=1)
    return v.reshape(n, t, -1).mean(axis=1)


def within_transform(y: np.ndarray, X: np.ndarray, n: int, t: int):
    """Within-group (unit-demeaned) y and X."""
    y_bar = y.reshape(n, t).mean(axis=1)
    y_tilde = y - np.repeat(y_bar, t)
    X_bar = X.reshape(n, t, -1).mean(axis=1)
    X_tilde = X - np.repeat(X_bar, t, axis=0)
    return y_tilde, X_tilde, y_bar, X_bar


# ---------------------------------------------------------------------------
# Prepared data bundle
# ---------------------------------------------------------------------------

@dataclass
class PanelData:
    y: np.ndarray                 # (n*t,)
    y_lag: Optional[np.ndarray]   # (n*t,) or None
    X: np.ndarray                 # (n*t, kx)
    Z: np.ndarray                 # (n*t, kz)
    y0: np.ndarray                # (n,) initial lag observation per unit
    n: int
    t: int


def prepare_data(cfg: BMAConfig) -> PanelData:
    """Load, validate, cross-sectionally demean and (optionally) rescale."""
    raw = load_raw(cfg)
    nobs, ncol = raw.shape
    n = nobs // cfg.t
    t = cfg.t

    used = [cfg.y_col] + ([cfg.lag_col] if cfg.lag_col is not None else []) \
        + list(cfg.regressor_cols) + list(cfg.z_cols)
    bad = [c for c in used if c < 0 or c >= ncol]
    if bad:
        raise ValueError(f"Column indices {bad} are outside the data ({ncol} columns)")

    csd = cross_section_demean(raw, n, t)
    if cfg.scale_factors:
        csd = csd.copy()
        for col, factor in cfg.scale_factors.items():
            if col < ncol:
                csd[:, col] = csd[:, col] / factor

    y = csd[:, cfg.y_col]
    y_lag = csd[:, cfg.lag_col] if cfg.lag_col is not None else None
    X = csd[:, cfg.regressor_cols] if cfg.regressor_cols else np.empty((nobs, 0))
    Z = csd[:, cfg.z_cols] if cfg.z_cols else np.empty((nobs, 0))
    y0 = y_lag.reshape(n, t)[:, 0].copy() if y_lag is not None else np.zeros(n)
    return PanelData(y=y, y_lag=y_lag, X=X, Z=Z, y0=y0, n=n, t=t)
