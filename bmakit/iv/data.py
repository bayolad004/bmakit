"""
Data construction: forward orthogonal deviations + lagged instruments,
exactly as in the GAUSS programs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .config import BMAIVConfig


def orth_trans(panel: np.ndarray) -> np.ndarray:
    """
    Forward orthogonal deviations of a (T x K) block (GAUSS ``orthtrans``):
    row t = sqrt((T-t)/(T-t+1)) * (x_t - mean(x_{t+1..T})),  t = 1..T-1.
    """
    T = panel.shape[0]
    if T < 2:
        return np.empty((0, panel.shape[1]))
    # reverse cumulative sums give the mean of all future observations
    csum = np.cumsum(panel[::-1], axis=0)[::-1]
    t = np.arange(1, T)                              # 1-based time index
    n_future = (T - t)[:, None]
    future_mean = csum[1:] / n_future
    c = np.sqrt((T - t) / (T - t + 1.0))[:, None]
    return c * (panel[:-1] - future_mean)


def _read_raw(cfg: BMAIVConfig) -> np.ndarray:
    if cfg.data is not None:
        raw = cfg.data
    else:
        path = Path(cfg.data_path)
        if path.suffix.lower() == ".csv":
            raw = pd.read_csv(path, header=None).to_numpy(dtype=float)
        elif path.suffix.lower() in (".xls", ".xlsx"):
            raw = pd.read_excel(path, header=None).apply(pd.to_numeric, errors="coerce").to_numpy()
        else:
            raw = np.loadtxt(path)
    if cfg.n_obs_raw is not None and raw.shape[0] != cfg.n_obs_raw:
        print(f"[warn] expected {cfg.n_obs_raw} rows, got {raw.shape[0]}")
    if raw.shape[1] < cfg.n_cols_raw:
        raise ValueError(f"Expected at least {cfg.n_cols_raw} columns, got {raw.shape[1]}")
    raw = raw[:, :cfg.n_cols_raw]
    if not np.isfinite(raw).all():
        raise ValueError("Data contain NaN/inf")
    return raw


def load_and_transform(cfg: BMAIVConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Returns ``y (N,m)``, ``z1 (N,k1)``, ``z2 (N,k2)`` and a meta dict.

    one_lag  : per country (T >= 3) keep OD rows 2..T-1 of [y, z1] together with
               z2 in levels (rows 2..T-1), lagged y2 (rows 1..T-2, all y2 except
               initial GDP) and initial GDP in levels (rows 2..T-1).
    provided : per country (T >= 2) keep OD rows 1..T-1 and the instruments of
               rows 1..T-1 in levels.
    """
    raw = _read_raw(cfg)
    ids = raw[:, 0]
    X = raw[:, 1:]
    m = cfg.m
    Y = X[:, cfg.y_cols]
    Z1 = X[:, cfg.z1_cols]
    Z2 = X[:, cfg.z2_cols]

    ys, z1s, z2s = [], [], []
    n_used = 0
    for uid in pd.unique(ids):
        mask = ids == uid
        T = int(mask.sum())
        yz = np.hstack([Y[mask], Z1[mask]])
        if cfg.instrument_mode == "one_lag":
            if T < 3:
                continue
            od = orth_trans(yz)[1:T - 1]                # rows 2..T-1 (1-based)
            z2_i = np.hstack([
                Z2[mask][1:T - 1],                       # provided instruments, level t
                Y[mask][0:T - 2, 1:m - 1],               # y2 lagged (not initial GDP)
                Y[mask][1:T - 1, m - 1:m],               # initial GDP, level t
            ])
        else:
            if T < 2:
                continue
            od = orth_trans(yz)[0:T - 1]
            z2_i = Z2[mask][0:T - 1]
        ys.append(od[:, :m])
        z1s.append(od[:, m:])
        z2s.append(z2_i)
        n_used += 1

    y = np.vstack(ys)
    z1 = np.vstack(z1s)
    z2 = np.vstack(z2s)
    if z2.shape[1] != cfg.k2:
        raise ValueError(f"Built {z2.shape[1]} instruments but config expects {cfg.k2}")
    meta: Dict = {"N": y.shape[0], "n_countries": n_used, "m": m, "k1": cfg.k1,
                  "k2": z2.shape[1], "raw_rows": raw.shape[0]}
    if cfg.verbose:
        print(f"[data] forward orthogonal deviations: N = {y.shape[0]} "
              f"({n_used} countries), instruments: {z2.shape[1]}")
    return y, z1, z2, meta


def compute_moments(y: np.ndarray, z1: np.ndarray, z2: np.ndarray) -> dict:
    """GAUSS ``DAI*`` totals.  ``zy`` is Y'Z (not Z'Y), as in the original."""
    Z = np.hstack([z1, z2])
    return {"z2z2": z2.T @ z2, "zz": Z.T @ Z, "zy": y.T @ Z, "yy": y.T @ y,
            "N": y.shape[0]}
