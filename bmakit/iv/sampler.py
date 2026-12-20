"""
Cold-chain MC3 (temperature T = 0) of the GAUSS programs
``returns3_5_Rodney_new`` / ``returns_Steel`` (fixed-g version).

Model moves (as in ``PanelSamplemodel`` for temp == 0), each chosen with
probability 1/3:
  * ``inoutmodel1``    -- add/drop/swap potential instruments
  * ``inoutmodelreg``  -- add/drop z1 regressors
  * ``gammaExoStar``   -- flip 1 or 2 elements of the gamma restrictions (v4)
                          and exogeneity indicators (exogi)
A move is accepted with probability min(1, exp(l_cand - l_cur)) -- proposal
asymmetries are ignored, exactly as in the original code (p1 = p2 = 1).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy.special import gammaln
from scipy.stats import multivariate_t

from .config import BMAIVConfig
from .data import compute_moments, load_and_transform
from .likelihood import Context, evaluate
from .model import ModelState


class ColdSampler:
    def __init__(self, cfg: BMAIVConfig, y, z1, z2):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.mom = compute_moments(y, z1, z2)
        N = self.mom["N"]
        g = float(N ** cfg.potencia)
        self.ctx = Context(self.mom, cfg.k1, cfg.k2, cfg.m, g, g, g, steel=(cfg.g_prior == "beta"))
        self.k1, self.K, self.m = cfg.k1, cfg.k2, cfg.m
        self.min_inst = cfg.m - 1
        self.cache: Dict[bytes, float] = {}
        self.visits: Dict[bytes, int] = {}
        self.random_g = cfg.g_prior == "beta"
        self.use_prior = cfg.model_prior == "beta_binomial"
        # beta-binomial model prior (PriorModelProb); SB4 reproduces the GAUSS line
        # SB4=(DAIM-1-SM4)/SM1 exactly as written in returns_Steel
        k1, K, m1 = self.k1, self.K, self.m - 1
        SM1, SM2, SM4, SM5 = k1 / 2, K / 2, m1 / 2, m1 / 2
        self._bb = [(1.0, (k1 - SM1) / SM1, k1), (1.0, (K - SM2) / SM2, K),
                    (1.0, (m1 - SM4) / SM1, m1), (1.0, (m1 - SM5) / SM5, m1)]
        self.state = ModelState(np.ones(self.k1), np.ones(self.K), np.ones(self.K),
                                np.ones(self.m - 1), np.ones(self.m - 1))
        self.g_draws: List[tuple] = []
        self.g_accepted = 0
        self.logml = self.lml(self.state)
        self.accepted = 0

    # ----------------------------------------------------------- evaluation
    def log_prior(self, st: ModelState) -> float:
        """Log prior of the model (0 for the flat prior)."""
        if not self.use_prior:
            return 0.0
        total = 0.0
        for (a, b, k), num in zip(self._bb, (st.v1.sum(), st.v2.sum(), st.v4.sum(), st.exogi.sum())):
            total += (gammaln(a + b) - gammaln(a) - gammaln(b) + gammaln(a + num)
                      + gammaln(b + k - num) - gammaln(a + b + k))
        return float(total)

    def lml(self, st: ModelState, g=None, gexe=None) -> float:
        """Log marginal likelihood (cached while g is fixed)."""
        use_cache = (g is None and not self.random_g)
        key = st.key()
        if use_cache:
            v = self.cache.get(key)
            if v is not None:
                return v
        ctx = self.ctx
        if g is not None:
            ctx = Context(ctx.mom, ctx.k1, ctx.K, ctx.m, g, gexe, ctx.grodney, steel=ctx.steel)
        try:
            v = evaluate(st, ctx)
        except np.linalg.LinAlgError:
            v = -np.inf
        if not np.isfinite(v):
            v = -np.inf
        if use_cache:
            self.cache[key] = v
        return v

    def valid(self, st: ModelState) -> bool:
        """Restrictions R1-R3, minimum number of instruments, no instrument regressors."""
        cfg = self.cfg
        if cfg.force_time_dummies and st.v1[cfg.time_dummies].sum() < len(cfg.time_dummies):
            return False
        if cfg.force_gdp_endogenous and st.exogi[-1] == 0:
            return False
        if cfg.force_gdp_included and st.v4[-1] == 0:
            return False
        if np.any(st.v3 > st.v2):                       # instrument must be "in"
            return False
        if np.any((st.v2 == 1) & (st.v3 == 0)):         # potential instruments never regressors
            return False
        if (st.v2 * st.v3).sum() < self.min_inst:
            return False
        return True

    def _accept(self, cand: ModelState) -> None:
        if not self.valid(cand):
            return
        l2 = self.lml(cand)
        if np.log(self.rng.random()) < (l2 + self.log_prior(cand)) - (self.logml + self.log_prior(self.state)):
            self.state, self.logml = cand, l2
            self.accepted += 1

    # ----------------------------------------------------------------- moves
    def _move_instruments(self):
        st = self.state
        cand = st.copy()
        K = self.K
        free = np.flatnonzero(st.v3 * st.v2 + (1 - st.v2) > 0)      # instruments or excluded
        if self.rng.random() < 0.65:
            u = free[self.rng.integers(0, len(free))]
            cand.v2[u] = 1 - st.v2[u]
            cand.v3[u] = 1 - st.v3[u]
        else:
            ins = np.flatnonzero(st.v2 * st.v3 == 1)
            out = np.flatnonzero(st.v2 == 0)
            if len(ins) == 0 or len(out) == 0:
                return
            for u in (ins[self.rng.integers(0, len(ins))], out[self.rng.integers(0, len(out))]):
                cand.v2[u] = 1 - st.v2[u]
                cand.v3[u] = 1 - st.v3[u]
        cand.v2 = np.maximum(cand.v2, cand.v3)
        self._accept(cand)

    def _move_regressors(self):
        st = self.state
        cand = st.copy()
        k1 = self.k1
        if self.rng.random() < 0.65:
            u = self.rng.integers(0, k1)
            cand.v1[u] = 1 - st.v1[u]
        else:
            ones = np.flatnonzero(st.v1 == 1)
            zeros = np.flatnonzero(st.v1 == 0)
            amax1 = min(2, len(ones))
            if amax1 > 0:
                h1 = int(np.ceil(self.rng.random() * amax1))
                u = self.rng.choice(ones, size=h1, replace=False)
                cand.v1[u] = 1 - st.v1[u]
            amax0 = min(2, len(zeros))
            if amax0 > 0:
                h0 = int(np.ceil(self.rng.random() * amax0))
                u = self.rng.choice(zeros, size=h0, replace=False)
                cand.v1[u] = 1 - st.v1[u]
        self._accept(cand)

    def _move_gamma_exo(self):
        st = self.state
        cand = st.copy()
        m1 = self.m - 1
        vec = np.concatenate([st.v4, st.exogi])
        if self.rng.random() < 0.5:
            idx = [self.rng.integers(0, 2 * m1)]
        else:
            idx = self.rng.choice(2 * m1, size=2, replace=False)
        vec[idx] = 1 - vec[idx]
        cand.v4, cand.exogi = vec[:m1].copy(), vec[m1:].copy()
        # converted-exogenous variables are instruments iff their coefficient is zero
        self._accept(cand)

    def _sample_g(self):
        """Random-walk MH on (ln g, ln g_e) with the Beta hyper-prior (GAUSS ``sampleG2``)."""
        st, ctx = self.state, self.ctx
        gold, geold = ctx.g, ctx.gexe
        gnew = float(np.exp(np.log(gold) + 0.1 * self.rng.standard_normal()))
        genew = float(np.exp(np.log(geold) + 0.1 * self.rng.standard_normal()))
        if st.exogi.sum() == 0:
            genew = geold                          # g_e does not enter the model
        N = self.ctx.N

        def lprior(g, ge):
            d, de = g / (1 + g), ge / (1 + ge)
            b, c = self.cfg.super_c * N, self.cfg.super_c
            be, ce = self.cfg.super_c_ex * N, self.cfg.super_c_ex
            return ((b - 1) * np.log(d) + (c - 1) * np.log1p(-d)
                    + (be - 1) * np.log(de) + (ce - 1) * np.log1p(-de)
                    + np.log(g / (1 + g) ** 2) + np.log(ge / (1 + ge) ** 2))
        l1 = self.lml(st, gold, geold) + lprior(gold, geold)
        l2 = self.lml(st, gnew, genew) + lprior(gnew, genew)
        if np.log(self.rng.random()) < l2 - l1:
            ctx.g, ctx.gexe = gnew, genew
            self.g_accepted += 1
        self.logml = self.lml(st, ctx.g, ctx.gexe)

    def step(self):
        if self.random_g:
            self._sample_g()
        u = self.rng.random()
        if u < 1 / 3:
            self._move_instruments()
        elif u < 2 / 3:
            self._move_regressors()
        else:
            self._move_gamma_exo()

    # ------------------------------------------------------------------ gamma
    def draw_coefficients(self):
        """
        Draw (gamma, beta) from the cold approximation.

        gamma (m-1)  endogenous-regressor coefficients: conditional on the ML
                     estimate of the instrument-strength matrix, multivariate-t
                     (see ``BayesCalcu``).
        beta  (k1)   z1 coefficients: given gamma, the structural equation is a
                     regression of y1 - Y2*gamma on the included z1 variables
                     (and on the exogenous y2's entering as regressors), so
                     beta | gamma is multivariate-t.  Excluded variables are 0.
        Variables declared exogenous enter as regressors (their gamma is the
        corresponding regression coefficient).
        """
        st = self.state
        m1 = self.m - 1
        gam = np.zeros(m1)
        beta = np.zeros(self.k1)
        _, info = evaluate(st, self.ctx, parts=True)
        ad = info["adapted"]
        n_v1 = int(st.v1.sum())
        v1_idx = np.flatnonzero(st.v1)
        n_extra = int((ad.v2[self.K:] * (1 - ad.v3[self.K:])).sum())
        E_reg = ad.losunos[st.v4[ad.losunos] == 1] if len(ad.losunos) else np.array([], dtype=int)

        if info["kind_exo"] == "all":
            draw = np.atleast_1d(multivariate_t.rvs(
                loc=info["bols"], shape=info["resis"] / info["df"] * np.linalg.inv(info["P"]),
                df=info["df"], random_state=self.rng))
            beta[v1_idx] = draw[:n_v1]
            if n_extra:
                gam[E_reg] = draw[-n_extra:]
            return gam, beta

        kind = info["kind"]
        free = np.zeros(len(ad.losdos))
        if kind != "none":
            loc, scale, df, idx = info["loc"], info["scale"], info["df"], info["free_idx"]
            d = multivariate_t.rvs(loc=loc, shape=0.5 * (scale + scale.T), df=df,
                                   random_state=self.rng)
            free[idx] = np.atleast_1d(d)
        gam[ad.losdos] = free

        # beta | gamma  (regression of y1 - Y2 gamma on the included z1 and exogenous-y2 regressors)
        z1ym, yy, ipost = info["z1ym"], info["yy"], info["ipost"]
        z1y = z1ym[0, :] - free @ z1ym[1:, :]
        yy11 = yy[0, 0] - 2 * free @ yy[0, 1:] + free @ yy[1:, 1:] @ free
        rss = max(float(yy11 - z1y @ ipost @ z1y), 1e-12)
        bdraw = np.atleast_1d(multivariate_t.rvs(
            loc=ipost @ z1y, shape=0.5 * (ipost + ipost.T) * rss / self.ctx.N,
            df=self.ctx.N, random_state=self.rng))
        beta[v1_idx] = bdraw[:n_v1]
        if n_extra:
            gam[E_reg] = bdraw[-n_extra:]
        return gam, beta

    def draw_gamma(self) -> np.ndarray:
        return self.draw_coefficients()[0]

    # -------------------------------------------------------------------- run
    def run(self) -> Dict:
        cfg = self.cfg
        keep = {k: [] for k in ("v1", "v2", "v3", "v4", "exogi")}
        gammas: List[np.ndarray] = []
        betas: List[np.ndarray] = []
        for it in range(1, cfg.n_iter + 1):
            self.step()
            if it > cfg.burn:
                st = self.state
                keep["v1"].append(st.v1.copy())
                keep["v2"].append(st.v2.copy())
                keep["v3"].append(st.v3.copy())
                keep["v4"].append(st.v4.copy())
                keep["exogi"].append(st.exogi.copy())
                key = st.key()
                self.visits[key] = self.visits.get(key, 0) + 1
                self.g_draws.append((self.ctx.g, self.ctx.gexe))
                if cfg.store_gamma and (it - cfg.burn) % cfg.thin_coefficients == 0:
                    g_, b_ = self.draw_coefficients()
                    gammas.append(g_)
                    betas.append(b_)
            if cfg.verbose and it % max(cfg.n_iter // 10, 1) == 0:
                st = self.state
                print(f"[mc3] {it}/{cfg.n_iter}  logml={self.logml:9.2f}  "
                      f"inst={int((st.v2 * st.v3).sum())}  "
                      f"models seen={len(self.cache)}  acc={self.accepted / it:.3f}")
        out = {f"{k}_cold": np.asarray(v) for k, v in keep.items()}
        for k in ("v1", "v2", "v3", "v4", "exogi"):
            out[f"pip_{k}_cold"] = out[f"{k}_cold"].mean(axis=0)
        out["gamma_cold"] = np.asarray(gammas) if gammas else np.empty((0, self.m - 1))
        out["beta_cold"] = np.asarray(betas) if betas else np.empty((0, self.k1))
        out["visits"] = dict(self.visits)
        out["cache"] = self.cache
        out["acceptance_rate"] = self.accepted / cfg.n_iter
        out["g_draws"] = np.asarray(self.g_draws)
        out["N"] = self.mom["N"]
        out["g"] = self.ctx.g
        return out
