"""
High-level, specification-based interface.

All choices live in ONE object (:class:`PanelSpec` for BACE-SDM / BMA-FLS / BAMLE,
:class:`IVSpec` for BMA-IV).  Data are an ordinary *long* table (one row per
unit and period) and variables are referred to by name:

>>> import bmakit as bk
>>> res = bk.bma_panel(df, y="growth", x="invest school trade", z="landlocked",
...                    id="country", time="year", method="bace",
...                    prior_mean_model_size=5, random_theta=True)
>>> print(res.summary())

or, equivalently, ``bk.fit(df, bk.PanelSpec(...))``.  A spec can be saved with
``spec.to_json("spec.json")`` and re-loaded, so an analysis is fully reproducible
(and maps one-to-one onto command options in other software).

Variable lists may be Python lists or Stata-style space-separated strings.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

VarList = Union[str, Sequence[str], None]


def _as_list(v: VarList) -> List[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return v.replace(",", " ").split()
    return [str(a) for a in v]


def _period_labels(grid) -> list:
    out = []
    for g in list(grid)[:50]:
        if isinstance(g, (int, np.integer)):
            out.append(int(g))
        elif isinstance(g, (float, np.floating)):
            out.append(int(g) if float(g).is_integer() else float(g))
        else:
            out.append(str(g))
    return out


class _SpecBase:
    """JSON round-tripping shared by the specs."""

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path: Optional[Union[str, Path]] = None, **kw) -> str:
        text = json.dumps(self.to_dict(), indent=2, default=str, **kw)
        if path is not None:
            Path(path).write_text(text)
        return text

    @classmethod
    def from_dict(cls, d: dict):
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"Unknown specification field(s): {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_json(cls, source: Union[str, Path]):
        text = str(source)
        if not text.lstrip().startswith("{"):          # a file name, not JSON text
            text = Path(text).read_text()
        return cls.from_dict(json.loads(text))


# ===========================================================================
# Panel methods: BACE-SDM, BMA-FLS, BAMLE
# ===========================================================================

@dataclass
class PanelSpec(_SpecBase):
    """
    Specification of a panel BMA run (BACE-SDM, BMA-FLS or BAMLE).

    Data
    ----
    y, id, time : column names of the dependent variable, unit id and period.
    x           : time-varying candidate regressors (names).
    z           : time-invariant candidate regressors (BAMLE only; must not vary
                  within a unit).
    lag         : ``"auto"``  create the lagged dependent variable (previous period
                  of ``y`` within unit; the first period of every unit is then used
                  only as the initial value);
                  ``None``    no lagged dependent variable;
                  a column name -- use that existing column as the lag.
    balanced    : ``"error"`` stop if the panel is unbalanced after removing missing
                  values;  ``"drop"`` keep the units that have the most common set of
                  periods and report the rest.
    scale       : optional ``{variable: divisor}`` rescaling (helps BAMLE's optimiser
                  when units differ wildly).

    Method
    ------
    method      : ``"bace"`` | ``"fls"`` | ``"bamle"``
    prior_mean_model_size, random_theta : model prior (see BMAConfig).
    bic_nobs    : ``"nt"`` (paper, default) or ``"od"`` (BACE only).
    init_model  : names of the variables in the starting model (default: empty/random).

    MCMC: ``nloop``, ``burnin``, ``seed``, ``verbose``.
    """

    y: str
    id: str
    time: str
    x: VarList
    z: VarList = ()
    lag: Optional[str] = "auto"
    balanced: str = "error"
    scale: Optional[Dict[str, float]] = None
    method: str = "bace"
    prior_mean_model_size: Optional[float] = None
    random_theta: bool = False
    bic_nobs: str = "nt"
    init_model: VarList = ()
    nloop: int = 10_000
    burnin: int = 3_000
    seed: Optional[int] = None
    verbose: bool = False

    def __post_init__(self):
        self.x = _as_list(self.x)
        self.z = _as_list(self.z)
        self.init_model = _as_list(self.init_model)
        self.method = str(self.method).lower().replace("-", "_")
        aliases = {"bace_sdm": "bace", "sdm": "bace", "bma_fls": "fls"}
        self.method = aliases.get(self.method, self.method)
        if self.method not in ("bace", "fls", "bamle"):
            raise ValueError("method must be 'bace', 'fls' or 'bamle'")
        if not self.x:
            raise ValueError("`x` (time-varying candidate regressors) cannot be empty")
        if self.balanced not in ("error", "drop"):
            raise ValueError("balanced must be 'error' or 'drop'")
        if self.method == "bamle" and self.lag is None:
            raise ValueError("BAMLE requires a lagged dependent variable (lag='auto' or a column)")
        dup = [v for v in self.x + self.z if (self.x + self.z).count(v) > 1]
        if dup:
            raise ValueError(f"Variables listed more than once: {sorted(set(dup))}")
        if self.method != "bamle" and self.z:
            warnings.warn("`z` (time-invariant regressors) is only used by BAMLE and is ignored "
                          f"for method={self.method!r}.", stacklevel=2)


@dataclass
class PreparedPanel:
    data: np.ndarray            # (n*t, 2 + kx + kz), unit-major
    n: int
    t: int
    names: List[str]            # [lag] + x (+ z)
    y_name: str
    lag_name: Optional[str]
    x: List[str]
    z: List[str]
    info: dict


def _check_columns(df: pd.DataFrame, cols: Sequence[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Column(s) not found in the data: {missing}. "
                       f"Available: {list(df.columns)[:30]}")


def _to_numeric(d: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    for c in cols:
        if not pd.api.types.is_numeric_dtype(d[c]):
            try:
                d[c] = pd.to_numeric(d[c], errors="raise")
            except (ValueError, TypeError) as e:
                raise ValueError(f"Variable {c!r} is not numeric: {e}") from None
    return d


def prepare_long_panel(df: pd.DataFrame, spec: PanelSpec) -> PreparedPanel:
    """Turn a long table into the unit-major numeric panel used by the samplers."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("`data` must be a pandas DataFrame in long format")
    explicit_lag = spec.lag not in (None, "auto")
    cols = [spec.id, spec.time, spec.y] + spec.x + spec.z + ([spec.lag] if explicit_lag else [])
    _check_columns(df, cols)
    d = df[list(dict.fromkeys(cols))].copy()
    d = _to_numeric(d, [spec.y] + spec.x + spec.z + ([spec.lag] if explicit_lag else []))
    if d[[spec.id, spec.time]].isna().any().any():
        raise ValueError("Missing values in the id or time variable")
    d = d.sort_values([spec.id, spec.time], kind="mergesort").reset_index(drop=True)
    if d.duplicated([spec.id, spec.time]).any():
        n_dup = int(d.duplicated([spec.id, spec.time]).sum())
        raise ValueError(f"{n_dup} duplicated (id, time) pairs: the panel must have one row "
                         "per unit and period")
    info: dict = {"rows_in": len(df)}

    lag_name: Optional[str] = None
    if spec.lag == "auto":
        lag_name = f"L.{spec.y}"
        grid = np.sort(d[spec.time].unique())
        d["_pos"] = np.searchsorted(grid, d[spec.time].to_numpy())
        pos = d["_pos"]
        prev_pos = d.groupby(spec.id)["_pos"].shift(1)
        prev_y = d.groupby(spec.id)[spec.y].shift(1)
        d[lag_name] = np.where(pos - prev_pos == 1, prev_y, np.nan)
        d = d.drop(columns="_pos")
        if (len(grid) > 2 and pd.api.types.is_numeric_dtype(d[spec.time])
                and not np.allclose(np.diff(grid.astype("float64")), np.diff(grid.astype("float64"))[0])):
            warnings.warn("The time grid is not equally spaced; the lag is the previous period "
                          "of the grid.", stacklevel=3)
    elif explicit_lag:
        lag_name = spec.lag

    used = [spec.y] + ([lag_name] if lag_name else []) + spec.x + spec.z
    miss = d[used].isna().any(axis=1)
    info["rows_dropped_missing"] = int(miss.sum())
    d = d.loc[~miss].reset_index(drop=True)
    if d.empty:
        raise ValueError("No complete observations remain after removing missing values")

    # ---- balance
    grid = np.sort(d[spec.time].unique())
    sets = d.groupby(spec.id)[spec.time].apply(lambda s: tuple(s.to_numpy()))
    full = tuple(grid)
    incomplete = sets[sets != full]
    info["units_dropped"] = []
    if len(incomplete):
        if spec.balanced == "error":
            raise ValueError(
                f"The panel is unbalanced after removing missing values: {len(incomplete)} of "
                f"{len(sets)} units lack some of the {len(grid)} periods "
                f"(e.g. {list(incomplete.index[:5])}). The methods need a balanced panel: fix the "
                "data or use balanced='drop' to keep the units with the most common set of periods.")
        modal = sets.value_counts().idxmax()
        keep = sets[sets == modal].index
        info["units_dropped"] = [u for u in sets.index if u not in set(keep)]
        shown = [g.item() if hasattr(g, "item") else g for g in modal]
        warnings.warn(f"balanced='drop': kept {len(keep)} units with the {len(shown)} periods "
                      f"{shown[0]} ... {shown[-1]}; dropped {len(info['units_dropped'])} units.",
                      stacklevel=3)
        d = d[d[spec.id].isin(keep)].reset_index(drop=True)
        grid = np.array(modal)
    n = d[spec.id].nunique()
    t = len(grid)
    if n < 5 or t < 2:
        raise ValueError(f"Too few units ({n}) or periods ({t}) after cleaning")
    if len(d) != n * t:
        raise RuntimeError("Internal error: panel is not rectangular after cleaning")

    # ---- time-invariance of z
    for v in spec.z:
        spread = d.groupby(spec.id)[v].agg(lambda s: np.ptp(s.to_numpy()))
        if (spread > 1e-9 * max(1.0, d[v].abs().max())).any():
            bad = list(spread[spread > 1e-9 * max(1.0, d[v].abs().max())].index[:3])
            raise ValueError(f"z-variable {v!r} varies within units (e.g. {bad}); time-invariant "
                             "regressors must be constant within each unit. Put it in `x` instead.")

    cols_out = [spec.y] + ([lag_name] if lag_name else []) + spec.x + spec.z
    data = d[cols_out].to_numpy(dtype=float)
    names = ([lag_name] if lag_name else []) + spec.x + spec.z
    info.update(n_units=n, t=t, n_obs=n * t, periods=_period_labels(grid))
    return PreparedPanel(data=data, n=n, t=t, names=names, y_name=spec.y, lag_name=lag_name,
                         x=spec.x, z=spec.z, info=info)


def fit_panel(df: pd.DataFrame, spec: PanelSpec):
    """Run BACE-SDM / BMA-FLS / BAMLE as described by ``spec``; returns BMAResults."""
    from .panel import BMAConfig, run_bace_sdm, run_bamle, run_bma_fls

    pp = prepare_long_panel(df, spec)
    has_lag = pp.lag_name is not None
    kx, kz = len(pp.x), len(pp.z)
    x_cols = list(range(2 if has_lag else 1, (2 if has_lag else 1) + kx))
    z_cols = list(range(x_cols[-1] + 1, x_cols[-1] + 1 + kz)) if spec.method == "bamle" else []
    col_of = {pp.y_name: 0}
    if has_lag:
        col_of[pp.lag_name] = 1
    col_of.update({v: c for v, c in zip(pp.x, x_cols)})
    col_of.update({v: c for v, c in zip(pp.z, range(x_cols[-1] + 1, x_cols[-1] + 1 + kz))})
    scale = None
    if spec.scale:
        bad = [k for k in spec.scale if k not in col_of]
        if bad:
            raise KeyError(f"scale refers to unknown variables: {bad}")
        scale = {col_of[k]: float(v) for k, v in spec.scale.items()}
    names = ([pp.lag_name] if has_lag else []) + pp.x + (pp.z if spec.method == "bamle" else [])
    cand = pp.x + (pp.z if spec.method == "bamle" else [])
    init = None
    if spec.init_model:
        bad = [v for v in spec.init_model if v not in cand]
        if bad:
            raise KeyError(f"init_model refers to variables that are not candidates: {bad}")
        init = [cand.index(v) for v in spec.init_model]

    cfg = BMAConfig(
        data=pp.data, t=pp.t, y_col=0, lag_col=1 if has_lag else None,
        regressor_cols=x_cols, z_cols=z_cols, var_names=names, scale_factors=scale,
        nloop=spec.nloop, burnin=spec.burnin,
        prior_mean_model_size=spec.prior_mean_model_size, random_theta=spec.random_theta,
        init_model=init, bic_nobs=spec.bic_nobs, seed=spec.seed, verbose=spec.verbose)
    runner = {"bace": run_bace_sdm, "fls": run_bma_fls, "bamle": run_bamle}[spec.method]
    res = runner(cfg)
    res.meta = {"spec": spec.to_dict(), **pp.info}
    return res


def bma_panel(data: pd.DataFrame, y: str, x: VarList, id: str, time: str, z: VarList = (),
              **options):
    """Convenience wrapper: ``fit_panel(data, PanelSpec(y=..., x=..., id=..., time=..., ...))``."""
    return fit_panel(data, PanelSpec(y=y, x=x, id=id, time=time, z=z, **options))


# ===========================================================================
# BMA-IV (León-González & Montolio 2015)
# ===========================================================================

@dataclass
class IVSpec(_SpecBase):
    """
    Specification of a BMA-IV run for a (possibly unbalanced) long panel.

    Variables (names)
    -----------------
    y            dependent variable.
    endog        potentially endogenous regressors y2.  The LAST one is the variable that
                 is forced to be endogenous and to enter every model (initial level of GDP
                 in the paper) -- or name it in ``forced``.
    exog         strictly exogenous regressors (never instruments).
    instruments  predetermined potential instruments, entered in levels.
    time_dummies ``"auto"`` (a dummy for every period except the first, forced into all
                 models), a list of periods, or ``None``.
    gmm          GMM-style instruments, ``{variable: minimum_lag}``, e.g.
                 ``{"gdp": 0, "eda": 1}`` as in the paper (35 instruments for 7 periods).
    lag_instruments  ``True``: the program with one lag of each y2 (and the forced
                 variable in levels) as additional instruments instead of ``gmm``.

    Sampler (defaults = the paper's configuration)
    ----------------------------------------------
    chain        ``"hotcold"`` (exact posterior, the paper's results) or ``"cold"``.
    g_prior      ``"beta"`` (hyper-prior on g and g_e) or ``"fixed"`` (g = N**potencia).
    model_prior  ``"beta_binomial"`` or ``"flat"``.
    n_iter, burn, seed, potencia, thin_coefficients, verbose.

    Optional aid-effectiveness summaries: ``aid``, ``policy``, ``policy_sq`` (names). They
    require ``endog`` = [aid, aid*policy, aid^2*policy, aid^2, initial level] in this order.
    """

    y: str
    id: str
    time: str
    endog: VarList
    exog: VarList
    instruments: VarList = ()
    forced: Optional[str] = None
    time_dummies: Union[str, Sequence, None] = "auto"
    gmm: Optional[Dict[str, int]] = None
    lag_instruments: bool = False
    chain: str = "hotcold"
    g_prior: str = "beta"
    model_prior: str = "beta_binomial"
    n_iter: int = 50_000
    burn: int = 10_000
    seed: Optional[int] = 42
    potencia: float = 1.0
    thin_coefficients: int = 1
    verbose: bool = False
    aid: Optional[str] = None
    policy: Optional[str] = None
    policy_sq: Optional[str] = None

    def __post_init__(self):
        self.endog = _as_list(self.endog)
        self.exog = _as_list(self.exog)
        self.instruments = _as_list(self.instruments)
        if len(self.endog) < 2:
            raise ValueError("`endog` needs at least two variables (the forced level variable "
                             "and one more)")
        if self.forced is not None:
            if self.forced not in self.endog:
                raise ValueError(f"forced={self.forced!r} is not in `endog`")
            self.endog = [v for v in self.endog if v != self.forced] + [self.forced]
        if self.gmm and self.lag_instruments:
            raise ValueError("Use either `gmm` or `lag_instruments`, not both")
        if isinstance(self.time_dummies, str) and self.time_dummies != "auto":
            self.time_dummies = _as_list(self.time_dummies)
        if self.chain not in ("cold", "hotcold"):
            raise ValueError("chain must be 'cold' or 'hotcold'")
        allv = self.endog + self.exog + self.instruments
        dup = sorted({v for v in allv if allv.count(v) > 1})
        if dup:
            raise ValueError(f"Variables listed in more than one role: {dup}")


@dataclass
class PreparedIV:
    data: np.ndarray
    cfg_kwargs: dict
    exog_names: List[str]
    endog_names: List[str]
    instrument_names: List[str]
    info: dict
    frame: pd.DataFrame


def _is_int_like(v) -> bool:
    return float(v) == int(float(v))


def prepare_iv_long(df: pd.DataFrame, spec: IVSpec) -> PreparedIV:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("`data` must be a pandas DataFrame in long format")
    gmm_vars = list((spec.gmm or {}).keys())
    base = [spec.y] + spec.endog + spec.exog + spec.instruments
    cols = list(dict.fromkeys([spec.id, spec.time] + base + gmm_vars))
    _check_columns(df, cols)
    d = df[cols].copy()
    d = _to_numeric(d, list(dict.fromkeys(base + gmm_vars)))
    if d[[spec.id, spec.time]].isna().any().any():
        raise ValueError("Missing values in the id or time variable")
    d = d.sort_values([spec.id, spec.time], kind="mergesort").reset_index(drop=True)
    if d.duplicated([spec.id, spec.time]).any():
        raise ValueError("Duplicated (id, time) pairs: one row per unit and period is required")
    full = d.copy()                                   # GMM instruments use all rows (missing -> 0)
    miss = d[base].isna().any(axis=1)
    info = {"rows_in": len(df), "rows_dropped_missing": int(miss.sum())}
    d = d.loc[~miss].reset_index(drop=True)
    sizes = d.groupby(spec.id)[spec.time].transform("size")
    short = sizes < (2 if (spec.gmm or not spec.lag_instruments) else 3)
    info["units_dropped_short"] = int(d.loc[short, spec.id].nunique())
    d = d.loc[~short].reset_index(drop=True)
    if d.empty:
        raise ValueError("No usable observations remain")

    grid = np.sort(full[spec.time].unique())
    pieces: Dict[str, np.ndarray] = {}
    # ---- time dummies
    dnames: List[str] = []
    if spec.time_dummies is not None:
        periods = list(grid[1:]) if spec.time_dummies == "auto" else list(spec.time_dummies)
        bad = [p for p in periods if p not in set(grid)]
        if bad:
            raise ValueError(f"time_dummies periods not in the data: {bad}")
        for p in periods:
            nm = f"{spec.time}={int(p) if _is_int_like(p) else p}"
            pieces[nm] = (d[spec.time].to_numpy() == p).astype(float)
            dnames.append(nm)
    # ---- GMM-style instruments (position-based lags on the period grid)
    gnames: List[str] = []
    if spec.gmm:
        T = len(grid)
        for var, lmin in spec.gmm.items():
            piv = full.pivot(index=spec.id, columns=spec.time, values=var)
            for j in range(1, T - 1):                       # h = every period but first and last
                h = grid[j]
                for l in range(int(lmin), j + 1):
                    nm = f"Z{var}{int(h) if _is_int_like(h) else h},{l}"
                    col = np.zeros(len(d))
                    mask = d[spec.time].to_numpy() == h
                    if mask.any():
                        vals = piv.reindex(d.loc[mask, spec.id].to_numpy())[grid[j - l]].to_numpy()
                        col[mask] = np.nan_to_num(vals, nan=0.0)
                    pieces[nm] = col
                    gnames.append(nm)
    # ---- assemble in the layout of the GAUSS programs
    ids = pd.factorize(d[spec.id])[0].astype(float) + 1.0
    blocks = [ids[:, None], d[[spec.y] + spec.endog].to_numpy(float), d[spec.exog].to_numpy(float) if spec.exog else np.empty((len(d), 0))]
    if dnames:
        blocks.append(np.column_stack([pieces[k] for k in dnames]))
    if spec.instruments:
        blocks.append(d[spec.instruments].to_numpy(float))
    if gnames:
        blocks.append(np.column_stack([pieces[k] for k in gnames]))
    data = np.hstack(blocks)

    m = 1 + len(spec.endog)
    k1 = len(spec.exog) + len(dnames)
    k2b = len(spec.instruments) + len(gnames)
    if k2b == 0 and not spec.lag_instruments:
        raise ValueError("No instruments: give `instruments`, `gmm` or lag_instruments=True")
    exog_names = spec.exog + dnames
    inst_names = spec.instruments + gnames
    kw = dict(
        n_cols_raw=data.shape[1], m=m, k1=k1, k2_base=k2b, y_cols=list(range(m)),
        z1_cols=list(range(m, m + k1)), z2_cols=list(range(m + k1, m + k1 + k2b)),
        time_dummies=list(range(len(spec.exog), len(spec.exog) + len(dnames))),
        instrument_mode="one_lag" if spec.lag_instruments else "provided")
    if spec.lag_instruments:
        inst_names = inst_names + [f"L.{v}" for v in spec.endog[:-1]] + [f"{spec.endog[-1]} (level)"]
    kw["instrument_names"] = inst_names
    info.update(n_units=int(d[spec.id].nunique()), n_rows=len(d), periods=_period_labels(grid))
    return PreparedIV(data=data, cfg_kwargs=kw, exog_names=exog_names, endog_names=spec.endog,
                      instrument_names=inst_names, info=info, frame=d)


class IVResults:
    """Results of :func:`fit_iv`: named tables plus the raw sampler output (``.raw``)."""

    def __init__(self, raw: dict, spec: IVSpec, prep: PreparedIV):
        self.raw, self.spec, self.prep = raw, spec, prep
        self.names = {"exog": prep.exog_names, "endog": prep.endog_names,
                      "instruments": prep.instrument_names}

    def __getitem__(self, k):
        return self.raw[k]

    @property
    def chain(self) -> str:
        g = self.raw.get("gamma_hot")
        return "hot" if g is not None and g.size else "cold"

    def tables(self, chain: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        c = chain or self.chain
        r = self.raw
        q = lambda a: np.percentile(a, [2.5, 50, 97.5], axis=0)
        out = {}
        b, g = r[f"beta_{c}"], r[f"gamma_{c}"]
        qb, qg = q(b), q(g)
        out["exogenous"] = pd.DataFrame({
            "pip": r[f"pip_v1_{c}"], "mean": b.mean(0), "p2.5": qb[0], "p50": qb[1], "p97.5": qb[2]},
            index=self.names["exog"])
        out["endogenous"] = pd.DataFrame({
            "pr_nonzero": r[f"pip_v4_{c}"], "pr_endogenous": r[f"pip_exogi_{c}"], "mean": g.mean(0),
            "p2.5": qg[0], "p50": qg[1], "p97.5": qg[2]}, index=self.names["endog"])
        out["instruments"] = pd.DataFrame({"prob_used": r[f"pip_v3_{c}"]}, index=self.names["instruments"])
        return out

    def summary(self, chain: Optional[str] = None) -> str:
        c = chain or self.chain
        s, r = self.spec, self.raw
        lines = [
            f"BMA-IV   chain={s.chain}  (tables from the {c} chain)   N={r['N']}  "
            f"units={self.prep.info['n_units']}",
            f"priors   g={s.g_prior}  model={s.model_prior}   iterations={s.n_iter} (burn {s.burn})  seed={s.seed}",
        ]
        if r.get("hot_share") is not None:
            lines.append(f"hot-state share={r['hot_share']:.2f}   switches={r.get('switches')}")
        ninst = (r[f"v3_{c}"] * r[f"v2_{c}"]).sum(1)
        lines.append(f"instruments per model: mean {ninst.mean():.1f}, max {int(ninst.max())}")
        pd.set_option("display.width", 200)
        for k, t in self.tables(c).items():
            lines += ["", f"[{k}]", t.round(3).to_string()]
        return "\n".join(lines)

    def marginal_impacts(self, chain: Optional[str] = None, at: str = "mean"):
        """gA, gAP, gP, gInitial (paper's Table 3); needs ``aid``, ``policy``, ``policy_sq`` in the spec."""
        from .iv.policy import marginal_impacts
        s = self.spec
        if not (s.aid and s.policy and s.policy_sq):
            raise ValueError("Set aid=, policy= and policy_sq= in the IVSpec to use marginal_impacts()")
        if len(s.endog) != 5:
            raise ValueError("marginal_impacts() needs endog = [aid, aid*policy, aid^2*policy, aid^2, initial]")
        fr = self.prep.frame
        stats = {"aid_mean": float(fr[s.aid].mean()), "policy_mean": float(fr[s.policy].mean()),
                 "aid_median": float(fr[s.aid].median()), "policy_median": float(fr[s.policy].median()),
                 "aid2_mean": float((fr[s.aid] ** 2).mean())}
        raw = dict(self.raw)
        raw["policy_stats"] = stats
        return marginal_impacts(raw, at=at, chain=chain, pol_idx=self.names["exog"].index(s.policy),
                                pol2_idx=self.names["exog"].index(s.policy_sq))


def fit_iv(df: pd.DataFrame, spec: IVSpec) -> IVResults:
    """Run BMA-IV as described by ``spec``."""
    from .iv import BMAIVConfig, run_bma_iv

    prep = prepare_iv_long(df, spec)
    cfg = BMAIVConfig(
        data=prep.data, n_iter=spec.n_iter, burn=spec.burn, seed=spec.seed, potencia=spec.potencia,
        chain=spec.chain, g_prior=spec.g_prior, model_prior=spec.model_prior,
        thin_coefficients=spec.thin_coefficients, verbose=spec.verbose, **prep.cfg_kwargs)
    raw = run_bma_iv(cfg)
    raw["spec"] = spec.to_dict()
    return IVResults(raw, spec, prep)


def bma_iv_panel(data: pd.DataFrame, y: str, endog: VarList, exog: VarList, id: str, time: str,
                 instruments: VarList = (), **options) -> IVResults:
    """Convenience wrapper: ``fit_iv(data, IVSpec(...))``."""
    return fit_iv(data, IVSpec(y=y, endog=endog, exog=exog, instruments=instruments, id=id,
                               time=time, **options))


def fit(data: pd.DataFrame, spec):
    """Dispatch on the type of specification."""
    if isinstance(spec, PanelSpec):
        return fit_panel(data, spec)
    if isinstance(spec, IVSpec):
        return fit_iv(data, spec)
    raise TypeError("spec must be a PanelSpec or an IVSpec")
