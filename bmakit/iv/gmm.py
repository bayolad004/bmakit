"""
GMM-style instruments (Roodman 2009; León-González & Montolio 2015, section 3).

Port of ``Create_GMM_Inst.do``.  For each year ``h`` and lag ``l``

    Zgdp(h, l) = gdp_{t-l}   if period == h, else 0     (l = 0, ..., h-2)
    Zeda(h, l) = eda_{t-l}   if period == h, else 0     (l = 1, ..., h-2)

with a lag that does not exist (gap or start of the panel) set to 0, exactly as
Stata's ``L.`` operator under ``xtset individual period`` followed by
``recode (. = 0)``.  For h = 3..7 this gives 20 + 15 = 35 instruments.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


def gmm_style_instruments(individual: Sequence, period: Sequence, gdp: Sequence,
                          eda: Sequence, years: Sequence[int] = range(3, 8)
                          ) -> Tuple[np.ndarray, List[str]]:
    """Return the (N x 35) instrument matrix (rows in the input order) and its names."""
    individual = np.asarray(individual)
    period = np.asarray(period).astype(int)
    gdp = np.asarray(gdp, dtype=float)
    eda = np.asarray(eda, dtype=float)
    lookup_gdp = {(u, p): v for u, p, v in zip(individual, period, gdp)}
    lookup_eda = {(u, p): v for u, p, v in zip(individual, period, eda)}

    specs = [("gdp", h, l) for h in years for l in range(0, h - 1)]
    specs += [("eda", h, l) for h in years for l in range(1, h - 1)]
    Z = np.zeros((len(individual), len(specs)))
    names = []
    for j, (var, h, l) in enumerate(specs):
        names.append(f"Z{var}{h},{l}")
        table = lookup_gdp if var == "gdp" else lookup_eda
        for i in np.flatnonzero(period == h):
            Z[i, j] = table.get((individual[i], h - l), 0.0)
    return Z, names


def gmm_style_data(base: np.ndarray, individual, period, gdp, eda
                   ) -> Tuple[np.ndarray, List[str]]:
    """
    Append the 35 GMM-style instruments to the 23-column BD file (``base``: id
    + 6 y + 9 z1 + 7 z2).  Returns the 58-column array of the GMM-style GAUSS
    programs and the names of the 35 added columns.
    """
    Z, names = gmm_style_instruments(individual, period, gdp, eda)
    if Z.shape[0] != base.shape[0]:
        raise ValueError("base and instruments must have the same number of rows")
    return np.hstack([base, Z]), names


BD_Z2_NAMES = ["lpop", "arms1", "polarms", "polpop", "polpop2", "polgdp", "polgdp2"]


def bd_gmm_style_array(df, dummies: Sequence[int] = range(3, 9)):
    """
    Build the full GMM-style data set of the paper directly from the Stata file
    (``BD_ELR.dta`` / ``BD_ELR_Low_Income.dta`` read with ``pandas.read_stata``):

        id | gdpg eda polaid aid2pol eda2 gdp | assas m21 eth_a pol pol2 dum3..dum8 |
        lpop arms1 polarms polpop polpop2 polgdp polgdp2 | 35 GMM-style instruments

    Returns ``(data, config_kwargs)``; ``BMAIVConfig(data=data, **config_kwargs, ...)``.
    The six time dummies of the paper's Table 5 are used by default.
    """
    dums = [f"dum{d}" for d in dummies]
    y = ["gdpg", "eda", "polaid", "aid2pol", "eda2", "gdp"]
    z1 = ["assas", "m21", "eth_a", "pol", "pol2"] + dums
    z2 = list(BD_Z2_NAMES)
    block = df[["individual"] + y + z1 + z2].to_numpy(dtype=float)
    Z, znames = gmm_style_instruments(df["individual"], df["period"], df["gdp"], df["eda"])
    data = np.hstack([block, Z])
    k1, k2b = len(z1), len(z2)
    names = z2 + znames
    cfg = dict(
        n_cols_raw=data.shape[1], m=6, k1=k1, k2_base=k2b + Z.shape[1],
        y_cols=list(range(6)), z1_cols=list(range(6, 6 + k1)),
        z2_cols=list(range(6 + k1, 6 + k1 + k2b + Z.shape[1])),
        time_dummies=list(range(5, 5 + len(dums))), instrument_mode="provided",
        instrument_names=names)
    return data, cfg
