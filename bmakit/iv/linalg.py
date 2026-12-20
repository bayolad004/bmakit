"""
Matrix helpers: GAUSS ``iWishConstant`` / ``MatrixTConstant`` and selections.

Both constants are written with ``scipy.special.multigammaln`` (the log of the
multivariate gamma function) rather than hand-rolled gamma sums.
"""

from __future__ import annotations

import numpy as np
from scipy.special import multigammaln


def logdet(a: np.ndarray) -> float:
    sign, val = np.linalg.slogdet(np.atleast_2d(a))
    if sign <= 0:
        raise np.linalg.LinAlgError("matrix is not positive definite")
    return float(val)


def iwish_const(mat: np.ndarray, v: float) -> float:
    """GAUSS ``iWishConstant(mat, v)`` (log normalising constant)."""
    mat = np.atleast_2d(mat)
    q = mat.shape[0]
    help2 = 0.5 * v * q * np.log(2.0) + multigammaln(0.5 * v, q) - 0.5 * v * logdet(mat)
    return -float(help2)


def matrixt_const(laP: np.ndarray, laQ: np.ndarray, v: float) -> float:
    """GAUSS ``MatrixTConstant(laP, laQ, v)`` (log normalising constant)."""
    laP = np.atleast_2d(laP)
    laQ = np.atleast_2d(laQ)
    p, q = laP.shape[0], laQ.shape[0]
    help3 = (
        0.5 * p * q * np.log(np.pi)
        + multigammaln(0.5 * v, q) - multigammaln(0.5 * (v + p), q)
        - 0.5 * v * logdet(laQ) - 0.5 * q * logdet(laP)
    )
    return -float(help3)


def sel(mat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Square sub-matrix selected by a boolean mask (GAUSS double ``selif``)."""
    return mat[np.ix_(mask, mask)]
