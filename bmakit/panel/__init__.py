"""
bmakit.panel
============
Bayesian model averaging for panel data:

* :func:`run_bace_sdm` -- BACE-SDM (Sala-i-Martin / Doppelhofer / Miller)
* :func:`run_bma_fls`  -- BMA with the FLS benchmark g-prior (within estimator)
* :func:`run_bamle`    -- BAMLE (Moral-Benito) with time-invariant regressors
"""

from .config import BMAConfig
from .results import BMAResults
from .data import prepare_data
from .bace import run_bace_sdm
from .fls import run_bma_fls
from .bamle import run_bamle
from . import presets

__all__ = [
    "BMAConfig", "BMAResults", "prepare_data",
    "run_bace_sdm", "run_bma_fls", "run_bamle", "presets",
]
