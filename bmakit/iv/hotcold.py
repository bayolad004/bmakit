"""
Full sampler of León-González & Montolio (2015): a cold chain (T = 0, analytic
approximation of Koop, León-González & Strachan 2012) and a hot chain (T = 1,
exact posterior by Gibbs sampling) with Metropolis transitions between them.
The paper's results correspond to the hot chain.

Main loop (GAUSS ``returns3_5_Rodney_new`` / ``returns_Steel``)
---------------------------------------------------------------
cold state:  [Steel: resample (g, g_e)];  with prob. ``delta_star`` try to switch to
             hot, otherwise make a model move; then draw pi00 around its ML estimate.
hot state:   with prob. ``delta_star``: draw parameters, (gamma, pi00 | Sigma), Pi_X and
             try to switch to cold; with prob. ``gamma_star - delta_star``: draw
             Sigma, make a model move scored by the marginal likelihood *given Sigma*,
             redraw (gamma, pi00) and Pi_X; otherwise a Gibbs sweep of the parameters.
Hot is forced off during burn-in.  g and g_e are resampled only in the cold state
(as in the GAUSS program).  Exogeneity indicators change only in the cold state.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from .config import BMAIVConfig
from .hot import (bayes_hot_cold, calc_some_qu, draw_parameters, draw_pi00,
                  draw_pi00_cold, draw_pix, efmain, margion_sigma)
from .likelihood import bayes_full, todas_exo
from .model import ModelState, adapt_data
from .sampler import ColdSampler

from scipy.stats import multivariate_t


class HotColdSampler(ColdSampler):
    def __init__(self, cfg: BMAIVConfig, y, z1, z2):
        super().__init__(cfg, y, z1, z2)
        self.hot = 0
        self.pi00 = None
        self.gama = None
        self.pix = None
        self.sigma = None
        self.sigmared = None
        if cfg.prior_hot1 is None or cfg.prior_cold is None:
            if cfg.g_prior == "beta":                      # returns_Steel
                self.prior_hot1, self.prior_cold = -np.log(1.3) - 1.3, np.log(1.3) + 0.3
            else:                                          # returns3_5_Rodney_new
                self.prior_hot1, self.prior_cold = 0.0, np.log(1.3)
        else:
            self.prior_hot1, self.prior_cold = cfg.prior_hot1, cfg.prior_cold
        self.rec = {t: {k: [] for k in ("v1", "v2", "v3", "v4", "exogi", "gamma", "beta", "g")}
                    for t in (0, 1)}
        self.switches = 0
        self._need_refresh = False

    # --------------------------------------------------------------- helpers
    def _prep(self, st: ModelState):
        ad = adapt_data(self.mom, self.k1, self.K, self.m, st)
        Q = calc_some_qu(st, ad, self.ctx) if st.exogi.sum() > 0 else None
        return ad, Q

    def _score_hot(self, st: ModelState) -> float:
        """Log marginal likelihood given Sigma + model prior (+ exogenous block)."""
        ad = adapt_data(self.mom, self.k1, self.K, self.m, st)
        if st.exogi.sum() == 0:
            val = todas_exo(st.v1, ad.v2, ad.v3, ad, self.ctx)
        else:
            Q = calc_some_qu(st, ad, self.ctx)
            val = margion_sigma(st, ad, Q, st.v4[ad.losdos], self.sigma, self.ctx)
        if len(ad.losunos):
            val += bayes_full(st.v1, st.v2, ad.losunos, self.ctx)
        return float(val) + self.log_prior(st)

    def _accept(self, cand: ModelState) -> None:
        if self.hot == 0:
            return super()._accept(cand)
        if not self.valid(cand):
            return
        try:
            l1, l2 = self._score_hot(self.state), self._score_hot(cand)
        except np.linalg.LinAlgError:
            return
        if np.isfinite(l2) and np.log(self.rng.random()) < l2 - l1:
            self.state = cand
            self.accepted += 1

    def _move_gamma_hot(self):
        """Flip one gamma restriction (GAUSS ``gammarestric3``); exogi is not touched."""
        st = self.state
        cand = st.copy()
        j = self.rng.integers(0, self.m - 1)
        cand.v4[j] = 1 - st.v4[j]
        self._accept(cand)

    def _cold_move(self):
        u = self.rng.random()
        if u < 1 / 3:
            self._move_instruments()
        elif u < 2 / 3:
            self._move_regressors()
        else:
            self._move_gamma_exo()

    def _hot_move(self):
        u = self.rng.random()
        if u < 1 / 3:
            self._move_instruments()
        elif u < 2 / 3:
            self._move_regressors()
        else:
            self._move_gamma_hot()

    def _hotcold(self) -> int:
        st = self.state
        ad, Q = self._prep(st)
        ccv4 = st.v4[ad.losdos]
        n1, n2 = bayes_hot_cold(st, ad, Q, ccv4, self.pi00, self.ctx)
        lu = np.log(self.rng.random())
        if self.hot:
            return 0 if lu <= n1 + n2 + (self.prior_cold - self.prior_hot1) else 1
        return 1 if lu <= -n1 - n2 + (self.prior_hot1 - self.prior_cold) else 0

    def _hotcold_all_exo(self) -> int:
        bayes = (self.prior_hot1 - self.prior_cold) * (-1) ** self.hot
        return 1 - self.hot if np.log(self.rng.random()) <= bayes else self.hot

    def _draw_params(self, st, ad, Q):
        ccv4 = st.v4[ad.losdos]
        E = efmain(Q, self.pi00, ccv4, self.ctx)
        self.gama, self.sigma, self.sigmared, self.pix = draw_parameters(
            Q, E, ccv4, self.pi00, self.ctx, self.rng)

    def _draw_gamma_pi(self, st, ad, Q):
        ccv4 = st.v4[ad.losdos]
        self.gama, self.pi00 = draw_pi00(Q, ccv4, self.sigma, self.ctx, self.rng)
        self.gama = self.gama                                         # (m-1)
        self.pix = draw_pix(Q, self.pi00, self.gama, self.sigmared, self.ctx, self.rng)

    # ------------------------------------------------------------------ steps
    def step_hc(self, it: int) -> bool:
        """One iteration.  Returns True if the iteration started in the cold state."""
        cfg = self.cfg
        started_cold = self.hot == 0
        st = self.state
        ex = st.exogi.sum() > 0
        if self.hot == 0:
            if self._need_refresh:
                self.logml = (self.lml(st, self.ctx.g, self.ctx.gexe) if self.random_g
                              else self.lml(st))
                self._need_refresh = False
            if self.random_g:
                self._sample_g()
            if self.rng.random() <= cfg.delta_star:
                if ex:
                    ad, Q = self._prep(st)
                    self.pi00 = draw_pi00_cold(st, ad, Q, self.ctx, self.rng)
                    self.hot = self._hotcold()
                else:
                    self.hot = self._hotcold_all_exo()
                if self.hot == 1:
                    self.switches += 1
            else:
                self._cold_move()
                st = self.state
                if st.exogi.sum() > 0:
                    ad, Q = self._prep(st)
                    self.pi00 = draw_pi00_cold(st, ad, Q, self.ctx, self.rng)
        else:
            u = self.rng.random()
            if u <= cfg.delta_star:
                if ex:
                    ad, Q = self._prep(st)
                    self._draw_params(st, ad, Q)
                    self._draw_gamma_pi(st, ad, Q)
                    self.hot = self._hotcold()
                else:
                    self.hot = self._hotcold_all_exo()
                if self.hot == 0:
                    self.switches += 1
                    self._need_refresh = True
            elif u <= cfg.gamma_star:
                if ex:
                    ad, Q = self._prep(st)
                    self._draw_params(st, ad, Q)
                self._hot_move()
                st = self.state
                if st.exogi.sum() > 0:
                    ad, Q = self._prep(st)
                    self._draw_gamma_pi(st, ad, Q)
            else:
                if ex:
                    ad, Q = self._prep(st)
                    self._draw_params(st, ad, Q)
                    self._draw_gamma_pi(st, ad, Q)
        if it < cfg.burn:
            if self.hot == 1:
                self._need_refresh = True
            self.hot = 0
        return started_cold

    # -------------------------------------------------------------- recording
    def _coefficients(self, st, ad):
        m1 = self.m - 1
        gam = np.zeros(m1)
        beta = np.zeros(self.k1)
        if st.exogi.sum() == 0:
            from .likelihood import todas_exo as _t
            _, info = _t(st.v1, ad.v2, ad.v3, ad, self.ctx, return_parts=True)
            draw = np.atleast_1d(multivariate_t.rvs(
                loc=info["bols"], shape=info["resis"] / info["df"] * np.linalg.inv(info["P"]),
                df=info["df"], random_state=self.rng))
            n_v1 = int(st.v1.sum())
            beta[np.flatnonzero(st.v1)] = draw[:n_v1]
            n_extra = int((ad.v2[self.K:] * (1 - ad.v3[self.K:])).sum())
            if n_extra:
                gam[ad.losunos[st.v4[ad.losunos] == 1]] = draw[-n_extra:]
            return gam, beta
        bb1 = self.pix[:, 0] - self.pix[:, 1:] @ self.gama
        gam[ad.losdos] = self.gama
        n_v1 = int(st.v1.sum())
        beta[np.flatnonzero(st.v1)] = bb1[:n_v1]
        n_extra = int((ad.v2[self.K:] * (1 - ad.v3[self.K:])).sum())
        if n_extra:
            E_reg = ad.losunos[st.v4[ad.losunos] == 1]
            gam[E_reg] = bb1[len(bb1) - n_extra:]
        return gam, beta

    def record(self, started_cold: bool):
        st = self.state
        ad, Q = self._prep(st)
        if started_cold and st.exogi.sum() > 0:
            # cold-origin iterations draw fresh parameters given pi00 (GAUSS store block)
            self._draw_params(st, ad, Q)
        gam, beta = self._coefficients(st, ad)
        r = self.rec[self.hot]
        r["v1"].append(st.v1.copy())
        r["v2"].append(st.v2.copy())
        r["v3"].append(st.v3.copy())
        r["v4"].append(st.v4.copy())
        r["exogi"].append(st.exogi.copy())
        r["gamma"].append(gam)
        r["beta"].append(beta)
        r["g"].append((self.ctx.g, self.ctx.gexe))
        if self.hot == 0:
            key = st.key()
            self.visits[key] = self.visits.get(key, 0) + 1

    # -------------------------------------------------------------------- run
    def run(self) -> Dict:
        cfg = self.cfg
        n_hot = 0
        for it in range(1, cfg.n_iter + 1):
            started_cold = self.step_hc(it)
            if it > cfg.burn:
                self.record(started_cold)
                n_hot += self.hot
            if cfg.verbose and it % max(cfg.n_iter // 10, 1) == 0:
                done = max(it - cfg.burn, 1)
                print(f"[hotcold] {it}/{cfg.n_iter}  hot share={n_hot / done:.3f}  "
                      f"switches={self.switches}  acc={self.accepted / it:.3f}  "
                      f"inst={int((self.state.v2 * self.state.v3).sum())}")
        out: Dict = {"N": self.mom["N"], "g": self.ctx.g, "visits": dict(self.visits),
                     "cache": self.cache, "acceptance_rate": self.accepted / cfg.n_iter,
                     "switches": self.switches}
        for t, tag in ((0, "cold"), (1, "hot")):
            r = self.rec[t]
            for k in ("v1", "v2", "v3", "v4", "exogi"):
                arr = np.asarray(r[k])
                out[f"{k}_{tag}"] = arr
                if arr.size:
                    out[f"pip_{k}_{tag}"] = arr.mean(axis=0)
            out[f"gamma_{tag}"] = np.asarray(r["gamma"]) if r["gamma"] else np.empty((0, self.m - 1))
            out[f"beta_{tag}"] = np.asarray(r["beta"]) if r["beta"] else np.empty((0, self.k1))
            out[f"g_draws_{tag}"] = np.asarray(r["g"]) if r["g"] else np.empty((0, 2))
        out["hot_share"] = len(self.rec[1]["v1"]) / max(len(self.rec[0]["v1"]) + len(self.rec[1]["v1"]), 1)
        out["g_draws"] = out["g_draws_cold"]
        return out
