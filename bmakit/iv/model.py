"""
Model indicators and the GAUSS ``AdaptData`` procedure.

State vectors (all 0/1):
    v1    (k1)   z1 variables in the structural equation
    v2    (K)    potential instruments that are in the model
    v3    (K)    ... of which act as instruments (v2=1,v3=0 would be a regressor)
    v4    (m-1)  endogenous regressors with a free (non-zero) coefficient
    exogi (m-1)  1 = treated as endogenous, 0 = treated as exogenous
K = number of potential instruments (including the created lags).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class ModelState:
    v1: np.ndarray
    v2: np.ndarray
    v3: np.ndarray
    v4: np.ndarray
    exogi: np.ndarray

    def copy(self) -> "ModelState":
        return ModelState(self.v1.copy(), self.v2.copy(), self.v3.copy(),
                          self.v4.copy(), self.exogi.copy())

    def key(self) -> bytes:
        return b"".join(a.astype(np.int8).tobytes()
                        for a in (self.v1, self.v2, self.v3, self.v4, self.exogi))

    def vector(self) -> np.ndarray:
        return np.concatenate([self.v1, self.v2, self.v3, self.v4, self.exogi]).astype(int)

    @classmethod
    def from_vector(cls, vec, k1, K, m1) -> "ModelState":
        vec = np.asarray(vec)
        a = np.cumsum([0, k1, K, K, m1, m1])
        return cls(*[vec[a[i]:a[i + 1]].astype(float) for i in range(5)])


@dataclass
class Adapted:
    z2z2: np.ndarray
    zz: np.ndarray
    zy: np.ndarray
    yy: np.ndarray
    v2: np.ndarray            # length K + n_exog
    v3: np.ndarray
    m: int                    # dimension of the adapted system
    losdos: np.ndarray        # 0-based indices (into y2) of the endogenous regressors
    losunos: np.ndarray       # 0-based indices (into y2) of those treated as exogenous


def adapt_data(mom: dict, k1: int, K: int, m_full: int, st: ModelState) -> Adapted:
    """
    Variables declared exogenous are moved out of the endogenous block and
    appended to the instrument block (GAUSS ``AdaptData``).
    """
    zz, z2z2, zy, yy = mom["zz"], mom["z2z2"], mom["zy"], mom["yy"]
    exogi = st.exogi.astype(bool)
    if exogi.sum() < m_full - 1:
        E = np.flatnonzero(~exogi)               # exogenous y2 indices (0-based)
        e1 = E + 1                               # index into yy/zy (y1 is 0)
        extra_z = zy[e1, k1:]                    # Y_E' Z2
        z2z2_n = np.block([[z2z2, extra_z.T], [extra_z, yy[np.ix_(e1, e1)]]])
        extra_full = zy[e1, :]
        zz_n = np.block([[zz, extra_full.T], [extra_full, yy[np.ix_(e1, e1)]]])
        endo = np.flatnonzero(exogi)
        ld = np.concatenate([[0], endo + 1])
        zy_n = np.hstack([zy[ld, :], yy[np.ix_(ld, e1)]])
        yy_n = yy[np.ix_(ld, ld)]
        v2_n = np.concatenate([st.v2[:K], np.ones(len(E))])
        v3_n = np.concatenate([st.v3[:K], 1.0 - st.v4[E]])
        return Adapted(z2z2_n, zz_n, zy_n, yy_n, v2_n, v3_n, len(ld), endo, E)
    return Adapted(z2z2, zz, zy, yy, st.v2[:K].copy(), st.v3[:K].copy(), m_full,
                   np.arange(m_full - 1), np.array([], dtype=int))
